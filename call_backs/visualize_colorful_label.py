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
        计算线性SVC准确率,支持数据采样以提高速度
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
            method = SVC(kernel='linear', max_iter=100000)  # 减少最大迭代次数
            cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=1, random_state=1)  # 减少折数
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
            method = SVC(kernel='rbf', max_iter=100000)  # 减少最大迭代次数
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
            val_loader = trainer.datamodule.val_dataloader()

            for batch in val_loader:
                # batch should be a dict type containing inputs and labels
                if not isinstance(batch, dict):
                    raise TypeError(f"Expected batch to be dict, got {type(batch)}") 

                # 使用正确的键名获取数据
                data_input = batch["data_input_item"].to(pl_module.device)
                labels = batch["label"]  # 直接获取标签
                
                # 调用forward方法
                _, _, latents_2d, _ = pl_module.forward(data_input, tau=10)

                all_vis.append(latents_2d)
                all_labels.append(labels)                

        # Concatenate results from all batches
        vis_data = torch.cat(all_vis, dim=0).cpu().numpy()
        labels_data = torch.cat(all_labels, dim=0).cpu().numpy()

        evaluation_results = self.compute_comprehensive_evaluation(vis_data, labels_data, trainer)

        if vis_data.shape[0] > 10000:
            index_rand = np.random.choice(vis_data.shape[0], 10000, replace=False)
            vis_data = vis_data[index_rand]
            labels_data = labels_data[index_rand]
            print(f"Sampled down to {vis_data.shape[0]} samples for visualization")

        ############################################################################################
        # M2模态数据
        # adata = trainer.datamodule.data_train.adata_M2
        # gene_list = adata.var_names.to_list()
        # get cell type name mapping
        if hasattr(trainer.datamodule, 'unique_cell_types') and trainer.datamodule.unique_cell_types is not None:
            cell_type_names = trainer.datamodule.unique_cell_types
            get_cell_type_name = lambda label: cell_type_names[label] if label < len(cell_type_names) else f"Type {label}"
        else:
            get_cell_type_name = lambda label: f"Type {label}"
        # get unique labels
        unique_labels = np.unique(labels_data)
        # create text labels
        text_labels = [f"Cell Type: {get_cell_type_name(label)}" for label in labels_data]
        # map labels to 0-1 range, for color mapping
        num_unique_labels = len(unique_labels)
        # create color mapping dictionary
        label_to_color_value = {}
        for i, label in enumerate(sorted(unique_labels)):
            # map labels to 0-1 range
            label_to_color_value[label] = i / max(1, num_unique_labels - 1)
        # assign color values to each point
        color_values = [label_to_color_value[label] for label in labels_data]
        # for 73 cell types, recommend using turbo or hsv for maximum color distinction
        colorscale_choice = 'turbo'  # can be changed to 'viridis', 'plasma', 'hsv', 'jet' etc.
        ############################################################################################

        # visualization
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=vis_data[:, 0],
                y=vis_data[:, 1],
                mode='markers',
                marker=dict(
                    size=5,
                    color=color_values,  # use label data for coloring
                    colorscale=colorscale_choice,
                    showscale=True,
                    colorbar=dict(
                        title='Cell Type',
                        titleside="right",
                        tickmode="array",
                        len=0.9,
                        thickness=15,
                        x=1.02,
                    ),
                ),
                text=text_labels,
                hovertemplate='<b>%{text}</b><br>' +
                            'X Coord: %{x:.3f}<br>' +
                            'Y Coord: %{y:.3f}<br>' +
                            '<extra></extra>',
                name="Single Cells",
                showlegend=False
            )
        )

        # # ========== 综合评估指标计算 ==========
        # print("🔍 Computing comprehensive evaluation metrics...")
        
        # 使用新的综合评估方法
        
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

