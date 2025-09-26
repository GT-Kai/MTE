import traceback
import torch
import numpy as np
import wandb
import os
import plotly.graph_objects as go
from lightning.pytorch.callbacks import Callback
from lightning.pytorch import Trainer
from lightning.pytorch.core.module import LightningModule
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


import torch.nn.functional as F

class WandbSignalPlotCallback(Callback):
    def __init__(self, inter: int = 10, dirpath: str = '', fully_eval: bool = False, 
                 dataset: str = '', enable_alignment_vis: bool = True, *args, **kwargs):
        super().__init__()
        self.inter = inter  # 每隔多少个epoch执行一次
        self.dirpath = dirpath  # 保存文件的目录路径
        self.fully_eval = fully_eval  # 是否进行完整评估
        self.dataset = dataset  # 数据集名称
        self.enable_alignment_vis = enable_alignment_vis  # 是否启用对齐可视化
        
        # 确保目录存在
        if self.dirpath and not os.path.exists(self.dirpath):
            os.makedirs(self.dirpath, exist_ok=True)

    def Norm(self, x, dim=1, keepdim=False):
        
        # mean = x.mean().detach()
        # std = x.std().detach()
        # latent_data = (x - mean) / std
        x = F.normalize(x, p=2, eps=1e-12, out=None)
        return x

    def get_svc_acc(self, gathered_val_vis, gathered_val_label, trainer, max_samples=10000):
        """
        计算线性SVC准确率，支持数据采样以提高速度
        """
        print(f"🔄 Computing Linear SVC on {len(gathered_val_vis)} samples...")
        
        # 如果数据量太大，进行采样
        if len(gathered_val_vis) > max_samples:
            print(f"📊 Sampling {max_samples} samples for faster computation...")
            indices = np.random.choice(len(gathered_val_vis), max_samples, replace=False)
            vis_sampled = gathered_val_vis[indices]
            label_sampled = gathered_val_label[indices]
        else:
            vis_sampled = gathered_val_vis
            label_sampled = gathered_val_label
        
        try:
            method = SVC(kernel='linear', max_iter=10000)  # 减少最大迭代次数
            cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=1)  # 减少折数
            n_scores = cross_val_score(
                method, 
                StandardScaler().fit_transform(vis_sampled), 
                label_sampled, 
                scoring="accuracy", 
                cv=cv, 
                n_jobs=3,  # 减少并行数
                )
            acc_mean = np.mean(n_scores)
            print(f"✅ Linear SVC completed: {acc_mean:.4f}")
            return acc_mean
        except Exception as e:
            print(f"❌ Linear SVC failed: {e}")
            return 0.0

    def get_svc_acc_rbf(self, gathered_val_vis, gathered_val_label, trainer, max_samples=10000):
        """
        计算RBF SVC准确率，支持数据采样以提高速度
        """
        print(f"🔄 Computing RBF SVC on {len(gathered_val_vis)} samples...")
        
        # 如果数据量太大，进行采样
        if len(gathered_val_vis) > max_samples:
            print(f"📊 Sampling {max_samples} samples for faster computation...")
            indices = np.random.choice(len(gathered_val_vis), max_samples, replace=False)
            vis_sampled = gathered_val_vis[indices]
            label_sampled = gathered_val_label[indices]
        else:
            vis_sampled = gathered_val_vis
            label_sampled = gathered_val_label
        
        try:
            method = SVC(kernel='rbf', max_iter=10000)  # 减少最大迭代次数
            cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=1)  # 减少折数
            n_scores = cross_val_score(
                method, 
                StandardScaler().fit_transform(vis_sampled), 
                label_sampled, 
                scoring="accuracy", 
                cv=cv, 
                n_jobs=3,  # 减少并行数
                )
            acc_mean = np.mean(n_scores)
            print(f"✅ RBF SVC completed: {acc_mean:.4f}")
            return acc_mean
        except Exception as e:
            print(f"❌ RBF SVC failed: {e}")
            return 0.0

    def compute_comprehensive_evaluation(self, vis_data, labels_data, trainer):
        """
        计算综合评估指标，只保留SVC分类评估
        """
        results = {}
        
        # 数据统计信息
        results['sample_size'] = len(vis_data)
        results['num_cell_types'] = len(np.unique(labels_data))
        results['embedding_dim'] = vis_data.shape[1]
        
        print(f"📊 Data info: {results['sample_size']} samples, {results['num_cell_types']} cell types, {results['embedding_dim']}D embedding")
        
        try:
            # 1. SVC分类准确率
            print("🔍 Computing SVC classification accuracy...")
            
            # 设置超时时间（秒）
            import signal
            import time
            
            def timeout_handler(signum, frame):
                raise TimeoutError("SVC computation timed out")
            
            # 设置60秒超时
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(60)
            
            try:
                results['svc_linear'] = self.get_svc_acc(vis_data, labels_data, trainer)
                results['svc_rbf'] = self.get_svc_acc_rbf(vis_data, labels_data, trainer)
                print(f"📈 Linear SVC: {results['svc_linear']:.4f}, RBF SVC: {results['svc_rbf']:.4f}")
            except TimeoutError:
                print("⏰ SVC computation timed out, using default values")
                results['svc_linear'] = 0.0
                results['svc_rbf'] = 0.0
            finally:
                signal.alarm(0)  # 取消超时
            
            # 2. 聚类评估（暂时注释掉）
            # if self.fully_eval:
            #     print("🔍 Computing clustering evaluation...")
            #     try:
            #         # 采样数据进行聚类评估
            #         max_cluster_samples = 5000
            #         if len(vis_data) > max_cluster_samples:
            #             indices = np.random.choice(len(vis_data), max_cluster_samples, replace=False)
            #             vis_cluster = vis_data[indices]
            #             label_cluster = labels_data[indices]
            #         else:
            #             vis_cluster = vis_data
            #             label_cluster = labels_data
            #         
            #         n_clusters = len(np.unique(label_cluster))
            #         kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
            #         cluster_labels = kmeans.fit_predict(vis_cluster)
            #         
            #         results['nmi'] = normalized_mutual_info_score(label_cluster, cluster_labels)
            #         results['ari'] = adjusted_rand_score(label_cluster, cluster_labels)
            #         results['silhouette'] = silhouette_score(vis_cluster, cluster_labels)
            #         results['kmeans_inertia'] = kmeans.inertia_
            #         
            #         print(f"📊 Clustering - NMI: {results['nmi']:.4f}, ARI: {results['ari']:.4f}, Silhouette: {results['silhouette']:.4f}")
            #     except Exception as e:
            #         print(f"❌ Clustering evaluation failed: {e}")
            #         results['nmi'] = 0.0
            #         results['ari'] = 0.0
            #         results['silhouette'] = 0.0
            #         results['kmeans_inertia'] = 0.0
            
            print("✅ SVC evaluation completed successfully!")
            
        except Exception as e:
            print(f"❌ Error in SVC evaluation: {e}")
            traceback.print_exc()
            # 确保基本结果可用
            if 'svc_linear' not in results:
                results['svc_linear'] = 0.0
            if 'svc_rbf' not in results:
                results['svc_rbf'] = 0.0
        
        return results 

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # 检查是否满足执行条件
        if trainer.current_epoch <= 0:
            return
        
        # 根据inter参数控制执行频率
        if (trainer.current_epoch + 1) % self.inter != 0:
            return

        pl_module.eval()
        all_vis, all_labels = [], []

        with torch.no_grad():
            # Get the first dataloader (in case of multiple dataloaders)
            val_loader = trainer.datamodule.val_dataloader()[0]

            for batch in val_loader:
                # batch should be a dict type containing inputs and labels
                if not isinstance(batch, dict):
                    raise TypeError(f"Expected batch to be dict, got {type(batch)}") 

                # 使用正确的键名获取数据
                data_input = batch["data_input_item"].to(pl_module.device)
                labels = batch["label"]  # 直接获取标签
                
                # 调用forward方法
                _, _, latents_2d, _ = pl_module.forward_m2(data_input, tau=10)

                all_vis.append(latents_2d)
                all_labels.append(labels)                

        # Concatenate results from all batches
        vis_data = torch.cat(all_vis, dim=0).cpu().numpy()
        labels_data = torch.cat(all_labels, dim=0).cpu().numpy()

        # ========== 数据集特定处理 ==========
        # 获取数据集的额外信息（基因信息）

        # M2模态数据
        adata = trainer.datamodule.data_train.adata_M2
        gene_list = adata.var_names.to_list()
        num_zero_value_list = []
        
        X_dense = adata.X.todense()
        
        for gene in gene_list:
            index = adata.var_names.get_loc(gene)
            num_zero_value = (np.array(X_dense[:,index])>0).sum()
            num_zero_value_list.append(num_zero_value)
            
        sort_index = np.argsort(num_zero_value_list, kind='mergesort')[::-1]
        
        # import pdb; pdb.set_trace()  # Debug use
        max_points = 20000
        if vis_data.shape[0] > max_points:
            indices = np.random.choice(vis_data.shape[0], max_points, replace=False)
            vis_data_display = vis_data[indices]
            labels_data_display = labels_data[indices]
        else:
            vis_data_display = vis_data
            labels_data_display = labels_data

        # 可视化
        fig = go.Figure()
        
        # 获取唯一的标签
        unique_labels = np.unique(labels_data_display)
        
        # 尝试获取细胞类型名称映射
        try:
            if hasattr(trainer.datamodule.data_train, 'unique_cell_types'):
                cell_type_names = trainer.datamodule.data_train.unique_cell_types
                get_cell_type_name = lambda label: cell_type_names[label] if label < len(cell_type_names) else f"Type {label}"
            else:
                get_cell_type_name = lambda label: f"Type {label}"
        except:
            get_cell_type_name = lambda label: f"Type {label}"
        
        # # 使用连续色谱
        # import plotly.express as px
        
        # 为所有点创建一个scatter plot，使用连续色谱
        # 将标签映射到0-1范围，用于颜色映射
        num_unique_labels = len(unique_labels)
        
        # 创建颜色映射字典
        label_to_color_value = {}
        for i, label in enumerate(sorted(unique_labels)):
            # 将标签均匀分布在0-1范围内
            label_to_color_value[label] = i / max(1, num_unique_labels - 1)
        
        # 为每个点分配颜色值
        color_values = [label_to_color_value[label] for label in labels_data_display]
        
        # 创建文本标签
        text_labels = [f"Cell Type: {get_cell_type_name(label)}" for label in labels_data_display]
        
        # 创建主要的散点图，使用连续色谱
        # 可选的色谱选项：
        # 'viridis' - 从深紫到黄绿，视觉上均匀，适合大量类别
        # 'plasma' - 从深紫到粉红到黄，高对比度
        # 'turbo' - 彩虹色谱，最大化颜色区分度
        # 'hsv' - HSV色谱，适合周期性数据
        # 'jet' - 传统彩虹色谱
        
        # 对于73个细胞类型，推荐使用turbo或hsv获得最大颜色区分度
        colorscale_choice = 'turbo'  # 可以改为 'viridis', 'plasma', 'hsv', 'jet' 等
        
        fig.add_trace(go.Scatter(
            x=vis_data_display[:, 0],
            y=vis_data_display[:, 1],
            mode="markers",
            marker=dict(
                color=color_values,
                colorscale=colorscale_choice,
                size=3,
                opacity=0.8,
                line=dict(width=0.1, color='white'),
                colorbar=dict(
                    title="Cell Types",
                    titleside="right",
                    tickmode="array",
                    # 在颜色条上显示一些代表性的细胞类型
                    tickvals=[label_to_color_value[label] for label in sorted(unique_labels)[::max(1, len(unique_labels)//8)]],
                    ticktext=[get_cell_type_name(label)[:15] + "..." if len(get_cell_type_name(label)) > 15 
                             else get_cell_type_name(label) for label in sorted(unique_labels)[::max(1, len(unique_labels)//8)]],
                    len=0.9,
                    thickness=15,
                    x=1.02,
                )
            ),
            text=text_labels,
            hovertemplate='<b>%{text}</b><br>' +
                         'X Coord: %{x:.3f}<br>' +
                         'Y Coord: %{y:.3f}<br>' +
                         '<extra></extra>',
            name="Single Cells",
            showlegend=False
        ))
        
        # 添加少量代表性细胞类型到图例（主要信息通过颜色条显示）
        # 对于73个细胞类型，图例只显示少数代表性类型，避免过于拥挤
        # if num_unique_labels <= 10:
        #     legend_labels = sorted(unique_labels)
        # else:
        #     # 只显示5-8个代表性类型
        #     step = max(1, len(unique_labels) // 6)
        #     legend_labels = sorted(unique_labels)[::step][:6]
        
        # 获取颜色映射函数（简化版，与主图colorscale一致）
        # def get_color_for_legend(value, colorscale='turbo'):
        #     """根据0-1的值和色谱类型返回颜色"""
        #     if colorscale == 'turbo':
        #         # 更准确的turbo色谱映射
        #         if value <= 0.25:
        #             r = int(0 + value * 4 * 100)
        #             g = int(0 + value * 4 * 150) 
        #             b = int(255 - value * 4 * 50)
        #         elif value <= 0.5:
        #             r = int(100 + (value - 0.25) * 4 * 155)
        #             g = int(150 + (value - 0.25) * 4 * 105)
        #             b = int(205 - (value - 0.25) * 4 * 205)
        #         elif value <= 0.75:
        #             r = int(255)
        #             g = int(255 - (value - 0.5) * 4 * 200)
        #             b = int(0)
        #         else:
        #             r = int(255 - (value - 0.75) * 4 * 127)
        #             g = int(55 - (value - 0.75) * 4 * 55)
        #             b = int(0)
                
        #         # 确保值在0-255范围内
        #         r = max(0, min(255, r))
        #         g = max(0, min(255, g))
        #         b = max(0, min(255, b))
        #         return f"rgb({r},{g},{b})"
        #     else:
        #         # 默认简单映射
        #         r = int(value * 255)
        #         g = int((1-value) * 255)
        #         b = int(abs(0.5-value) * 510)
        #         return f"rgb({r},{g},{b})"
        
        # for label in legend_labels:
        #     mask = labels_data_display == label
        #     if np.sum(mask) > 0:
        #         cell_type_name = get_cell_type_name(label)
        #         color_val = label_to_color_value[label]
                
        #         # 获取对应的颜色
        #         hex_color = get_color_for_legend(color_val)
                
        #         # 添加图例点（不显示在图上，只用于图例）
        #         fig.add_trace(go.Scatter(
        #             x=[None], y=[None],  # 不显示点
        #             mode="markers",
        #             marker=dict(
        #                 color=hex_color,
        #                 size=8,
        #                 opacity=0.8
        #             ),
        #             name=f"{cell_type_name} ({np.sum(mask)})",
        #             showlegend=True,
        #             legendgroup=f"group{label}"
        #         ))

        # 构建标题，包含数据集信息
        title_text = f"<b>M2 Single-cell RNA-seq Latent Space Visualization</b>"
        if self.dataset:
            title_text += f"<br><sub>Dataset: {self.dataset}"
        title_text += f" | Epoch: {trainer.current_epoch} | Sample Size: {len(vis_data_display):,} | Cell Types: {len(unique_labels)}</sub>"

        fig.update_layout(
            title=dict(
                text=title_text,
                x=0.5,
                xanchor='center',
                font=dict(size=16, family="Arial Black", color="#A23B72")
            ),
            xaxis=dict(
                title=dict(text="<b>Dimension 1</b>", font=dict(size=13)),
                showgrid=False,
                zeroline=False,
                showticklabels=True
            ),
            yaxis=dict(
                title=dict(text="<b>Dimension 2</b>", font=dict(size=13)),
                showgrid=False,
                zeroline=False,
                showticklabels=True
            ),
            height=650,
            width=1100,  # 增加宽度以容纳颜色条
            template="plotly_white",
            margin=dict(l=60, r=150, t=100, b=60),  # 增加右边距为颜色条留空间
            plot_bgcolor='rgba(248,249,250,0.8)',
            paper_bgcolor='white',
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.7,  # 降低图例位置，避免与颜色条重叠
                xanchor="left",
                x=1.05,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='gray',
                borderwidth=1,
                font=dict(size=9),
                title=dict(text="<b>Representative Types</b>", font=dict(size=10))
            )
        )

        # ========== 综合评估指标计算 ==========
        print("🔍 Computing comprehensive evaluation metrics...")
        
        # 使用新的综合评估方法
        evaluation_results = self.compute_comprehensive_evaluation(vis_data, labels_data, trainer)
        
        # 准备记录到WandB的指标
        metrics_to_log = {
            "latent_scatter/vis": wandb.Plotly(fig),
            "evaluation/svc_linear": evaluation_results['svc_linear'],
            "evaluation/svc_rbf": evaluation_results['svc_rbf'],
            "evaluation/epoch": trainer.current_epoch,
            # "evaluation/sample_size": evaluation_results['sample_size'],
            # "evaluation/num_cell_types": evaluation_results['num_cell_types'],
            # "evaluation/embedding_dim": evaluation_results['embedding_dim']
        }
        
        # # 添加聚类指标
        # if 'nmi' in evaluation_results:
        #     metrics_to_log.update({
        #         "evaluation/nmi": evaluation_results['nmi'],
        #         "evaluation/ari": evaluation_results['ari'],
        #         "evaluation/silhouette": evaluation_results['silhouette'],
        #         "evaluation/kmeans_inertia": evaluation_results['kmeans_inertia']
        #     })
        
        # # 添加其他分类器指标（如果启用了完整评估）
        # if self.fully_eval and 'rf_accuracy' in evaluation_results:
        #     metrics_to_log.update({
        #         "evaluation/rf_accuracy": evaluation_results['rf_accuracy'],
        #         "evaluation/knn_accuracy": evaluation_results['knn_accuracy']
        #     })
        
        # 上传到WandB
        try:
            print(f"📊 Uploading visualization and SVC metrics to WandB at step {trainer.global_step}")
            wandb.log(metrics_to_log, step=trainer.global_step)
            print(f"✅ Visualization and SVC metrics uploaded successfully!")
            
            # 打印总结信息
            print("=" * 60)
            print(f"📊 Epoch {trainer.current_epoch} Summary:")
            print(f"   • Sample Size: {evaluation_results['sample_size']:,}")
            print(f"   • Cell Types: {evaluation_results['num_cell_types']}")
            print(f"   • Embedding Dim: {evaluation_results['embedding_dim']}")
            print(f"   • Linear SVC: {evaluation_results['svc_linear']:.4f}")
            print(f"   • RBF SVC: {evaluation_results['svc_rbf']:.4f}")
            print("=" * 60)
            
        except Exception as e:
            print(f"❌ Failed to upload to WandB: {e}")
            traceback.print_exc()
