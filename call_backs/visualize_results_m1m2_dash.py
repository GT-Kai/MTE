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
import uuid
import plotly.io as pio


import torch.nn.functional as F

class WandbSignalPlotCallback(Callback):
    def __init__(self, inter: int = 10, dirpath: str = '', fully_eval: bool = False, 
                 dataset: str = '', enable_alignment_vis: bool = True, sample_data_size_m1: int = 629250, top_genes_m1: int = 600, *args, **kwargs):
        super().__init__()
        self.inter = inter  # 每隔多少个epoch执行一次
        self.dirpath = dirpath  # 保存文件的目录路径
        self.fully_eval = fully_eval  # 是否进行完整评估
        self.dataset = dataset  # 数据集名称
        self.enable_alignment_vis = enable_alignment_vis  # 是否启用对齐可视化
        self.sample_data_size_m1 = sample_data_size_m1
        self.top_genes_m1 = top_genes_m1
        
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

    def get_visualization_data_m1(self, val_loader, pl_module):
        all_vis, all_labels = [], []

        with torch.no_grad():
            # Get the first dataloader (in case of multiple dataloaders)
            # val_loader = trainer.datamodule.val_dataloader()

            for batch in val_loader:
                # batch should be a dict type containing inputs and labels
                if not isinstance(batch, dict):
                    raise TypeError(f"Expected batch to be dict, got {type(batch)}") 

                data_input = batch["data_input_item"].to(pl_module.device)
                labels = batch["label"]  
                
                # 调用forward方法
                _, _, latents_2d, _ = pl_module.forward(data_input, tau=10)

                all_vis.append(latents_2d)
                all_labels.append(labels)                

        # Concatenate results from all batches
        vis_data = torch.cat(all_vis, dim=0).cpu().numpy()
        labels_data = torch.cat(all_labels, dim=0).cpu().numpy()
        
        return vis_data, labels_data



    def get_visualization_data_m2(self, val_loader, pl_module):
        all_vis, all_labels = [], []

        with torch.no_grad():
            # Get the first dataloader (in case of multiple dataloaders)
            # val_loader = trainer.datamodule.val_dataloader()

            for batch in val_loader:
                # batch should be a dict type containing inputs and labels
                if not isinstance(batch, dict):
                    raise TypeError(f"Expected batch to be dict, got {type(batch)}") 

                # data_input = batch["data_input_item"].to(pl_module.device)
                # labels = batch["label"]  
                data_input_item_m2 = batch["data_input_item_m2"].to(pl_module.device)
                labels = batch["label_m2"]
                
                # 调用forward方法
                _, _, latents_2d, _ = pl_module.forward_m2(data_input_item_m2, tau=10)

                all_vis.append(latents_2d)
                all_labels.append(labels)                

        # Concatenate results from all batches
        vis_data = torch.cat(all_vis, dim=0).cpu().numpy()
        labels_data = torch.cat(all_labels, dim=0).cpu().numpy()
        
        return vis_data, labels_data


    def plot_scatter(self, vis_data, color_values, colorscale_choice='turbo'):

        # 可视化
        fig = go.Figure()
        # import pdb; pdb.set_trace()
        fig.add_trace(
            go.Scatter(
                x=vis_data[:, 0],
                y=vis_data[:, 1],
                mode='markers',
                marker=dict(
                    size=1,
                    color=color_values,  # 使用标签数据着色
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
                text=[f"Cell {i}" for i in range(len(vis_data))],
                hovertemplate='Cell: %{text}<br>Dim1: %{x:.2f}<br>Dim2: %{y:.2f}<extra></extra>'
            )
        )

        # ========== 综合评估指标计算 ==========
        print("🔍 Computing comprehensive evaluation metrics...")
        
        # 使用新的综合评估方法
        fig_id = str(uuid.uuid4())[:8]  # 生成唯一ID
        path = f'fig_save/{fig_id}.png'
        # fig.write_image(path)  # 需要安装 kaleido 库

        pio.write_image(fig, path, format="png",width=800, height=750, scale=2)
        
        return fig, path        

    def vis_m1_m2(self, m1_vis_data, m2_vis_data):
        """
        可视化M1和M2的嵌入结果，并计算SVC分类准确率
        """
    
        fig = go.Figure()
        fig.add_trace(
                go.Scatter(
                    x=m1_vis_data[:, 0],
                    y=m1_vis_data[:, 1],
                    mode='markers',
                    marker=dict(
                        size=1,
                    ),
                )
            )
        fig.add_trace(
                go.Scatter(
                    x=m2_vis_data[:, 0],
                    y=m2_vis_data[:, 1],
                    mode='markers',
                    marker=dict(
                        size=1,
                    ),
                )
            )
        fig.update_layout(
            title="M1 and M2 Embeddings",
            xaxis_title="Dimension 1",
            yaxis_title="Dimension 2",
        )
        fig_id = str(uuid.uuid4())[:8]  # 生成唯一ID
        path = f'fig_save/{fig_id}_m1_m2.png'
        pio.write_image(fig, path, format="png",width=800, height=750, scale=2)
        print(f"✅ M1 and M2 embeddings visualized and saved to {path}")
        return fig, path
    
    
    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # 检查是否满足执行条件
        if trainer.current_epoch <= 0:
            return
        
        # 根据inter参数控制执行频率
        if (trainer.current_epoch + 1) % self.inter != 0:
            return

        # if in gpu 0 
        if trainer.local_rank != 0:
            return

        pl_module.eval()
        val_loader = trainer.datamodule.val_dataloader()
        vis_data, labels_data = self.get_visualization_data_m1(val_loader, pl_module)
        evaluation_results = self.compute_comprehensive_evaluation(vis_data, labels_data, trainer)
        
        # ========== 交互式圈选噪声点 ==========
        from dashfile.manual_select_noise import select_points_with_dash
        cache_path = f"m1_huada_{self.sample_data_size_m1}_cache_top{self.top_genes_m1}.pkl"
        original_h5ad_path = "/zangzelin/data/qced/cellbin_ed.h5ad"  # 原始h5ad文件路径

        print(f"开始交互式噪声选择，使用缓存文件: {cache_path}")
        select_points_with_dash(vis_data, labels_data, cache_path, original_h5ad_path)
        # ========== 交互式圈选噪声点 END ==========
        
        # vis_data_m2, labels_data_m2 = self.get_visualization_data_m2(val_loader, pl_module)
        # evaluation_results_m2 = self.compute_comprehensive_evaluation(vis_data_m2, labels_data_m2, trainer)

        # if vis_data.shape[0] > 200000:
        #     index_rand = np.random.choice(vis_data.shape[0], 200000, replace=False)
        #     vis_data = vis_data[index_rand]
        #     labels_data = labels_data[index_rand]
        #     print(f"🔄 Sampled down to {vis_data.shape[0]} samples for visualization")

        colorscale_choice = 'turbo'  # 可以改为 'viridis', 'plasma', 'hsv', 'jet' 等
        ############################################################################################

        color_values_m1 = np.log1p(1+labels_data.reshape(-1))  # 确保颜色值是1D数组
        fig_m1, path_m1 = self.plot_scatter(vis_data, color_values_m1, colorscale_choice)
        
        # color_values_m2 = np.log1p(1+labels_data_m2.reshape(-1))  # 确保颜色值是1D数组
        # fig_m2, path_m2 = self.plot_scatter(vis_data_m2, color_values_m2, colorscale_choice)
        
        # fig_m1_m2, path_m1_m2 = self.vis_m1_m2(vis_data, vis_data_m2)
        
        ############################################################################################

        # 准备记录到WandB的指标
        metrics_to_log = {
            "latent_scatter/vis_m1": wandb.Image(path_m1),
            # "latent_scatter/vis_m2": wandb.Image(path_m2),
            # "latent_scatter/vis_m1_m2": wandb.Image(path_m1_m2),
            "evaluation/svc_linear_m1": evaluation_results['svc_linear'],
            "evaluation/svc_rbf_m1": evaluation_results['svc_rbf'],
            # "evaluation/svc_linear_m2": evaluation_results_m2['svc_linear'],
            # "evaluation/svc_rbf_m2": evaluation_results_m2['svc_rbf'],
            "evaluation/epoch": trainer.current_epoch,
        }
        
        print(f"📊 Uploading visualization and SVC metrics to WandB at step {trainer.global_step}")
        # wandb.log(metrics_to_log, step=trainer.global_step)
        trainer.logger.log_metrics(metrics_to_log, step=trainer.global_step)
        print(f"✅ Visualization and SVC metrics uploaded successfully!")
