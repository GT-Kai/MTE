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
from sklearn.neighbors import KNeighborsClassifier
import uuid
import plotly.io as pio
import umap

import torch.nn.functional as F
import anndata as ad
import scanpy as sc


def leiden_cluster(latents, k=15, resolution=0.1):
    """
    对 latent 表示进行 Leiden 聚类

    参数:
        latents: np.ndarray, shape = (n_samples, n_features)
        k: kNN 图的邻居数
        resolution: Leiden 分辨率参数

    返回:
        cluster_labels: np.ndarray, 聚类标签
    """
    # 转为 AnnData
    adata = ad.AnnData(latents)

    # 构建 kNN 图
    sc.pp.neighbors(adata, n_neighbors=k, use_rep="X", method="umap")

    # Leiden 聚类
    sc.tl.leiden(adata, resolution=resolution)
    
    label = adata.obs["leiden"].astype(int).to_numpy()
    
    num_clusters = len(np.unique(label))
    center_cluster = np.zeros((num_clusters, latents.shape[1]))
    for i in range(num_clusters):
        index_i = np.where(label == i)[0]
        center_cluster[i] = np.mean(latents[index_i], axis=0)

    return label, center_cluster


class WandbSignalPlotCallback(Callback):
    def __init__(
        self, 
        inter: int = 10, 
        dirpath: str = '', 
        fully_eval: bool = False,
        resolution: float = 0.1,
        dataset: str = '', enable_alignment_vis: bool = True, *args, **kwargs):
        super().__init__()
        self.inter = inter  # 每隔多少个epoch执行一次
        self.dirpath = dirpath  # 保存文件的目录路径
        self.fully_eval = fully_eval  # 是否进行完整评估
        self.dataset = dataset  # 数据集名称
        self.enable_alignment_vis = enable_alignment_vis  # 是否启用对齐可视化
        self.resolution = resolution
        
        # 确保目录存在
        if self.dirpath and not os.path.exists(self.dirpath):
            os.makedirs(self.dirpath, exist_ok=True)

        self.best_color = [
            "#FFFF00","#1CE6FF","#FF34FF","#FF4A46","#008941",
            "#006FA6","#A30059","#FFE4E1","#0000A6","#63FFAC",
            "#B79762","#004D43","#8FB0FF","#997D87","#5A0007",
            "#809693","#1B4400","#4FC601","#3B5DFF","#FF2F80",
            "#BA0900","#6B7900","#00C2A0","#FFAA92","#FF90C9",
            "#B903AA","#DDEFFF","#7B4F4B","#A1C299","#0AA6D8",
            "#00A087FF","#4DBBD5FF","#E64B35FF","#3C5488FF","#F38400",
            "#A1CAF1", "#C2B280","#848482","#E68FAC", "#0067A5", 
            "#F99379", "#604E97","#F6A600", "#B3446C","#DCD300",
            "#882D17", "#8DB600","#654522", "#E25822", "#2B3D26",
            "#191970","#000080",
            "#6495ED","#1E90FF","#00BFFF","#00FFFF","#FF1493",
            "#FF00FF","#A020F0","#63B8FF","#008B8B","#54FF9F",
            "#00FF00","#76EE00","#FFF68F",
            "#FF6A6A","#FF8247","#FFA54F","#FF7F24",
            "#FF3030","#FFA500","#FF7F00","#FF7256","#FF6347",
            "#FF4500","#FF1493","#FF6EB4","#EE30A7","#8B008B"
        ]   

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

    def get_visualization_data_m1_batch(self, val_loader, pl_module):
        all_vis, all_labels = [], []

        with torch.no_grad():
            # Get the first dataloader (in case of multiple dataloaders)
            # val_loader = trainer.datamodule.val_dataloader()

            for batch in val_loader:
                # batch should be a dict type containing inputs and labels
                if not isinstance(batch, dict):
                    raise TypeError(f"Expected batch to be dict, got {type(batch)}") 

                data_input_m1 = batch["data_input_item"].to(pl_module.device)
                data_input_m2 = batch["data_input_item_m2"].to(pl_module.device)
                labels_m2 = batch["label_m2"].to(pl_module.device)
                
                _, latents_m1_2d, vis_m1, _ = pl_module.forward(data_input_m1, tau=10)
                _, latents_m2_2d, vis_m2, _ = pl_module.forward_m2(data_input_m2, tau=10)
                # print(latents_m1_2d.shape, vis_m1.shape)
                # import pdb; pdb.set_trace()


                # 用 m2 的标签为 m1 分配伪标签
                pseudo_labels = pl_module.assign_pseudo_labels_from_m2(
                    lat_vis_m1=latents_m1_2d, 
                    lat_vis_m2=latents_m2_2d,
                    labels_m2=labels_m2
                )

                all_vis.append(vis_m1)
                all_labels.append(pseudo_labels)
                


        vis_data = torch.cat(all_vis, dim=0).cpu().numpy()
        labels_data = torch.cat(all_labels, dim=0).cpu().numpy()             
        
        return vis_data, labels_data

    def get_visualization_data_m1(self, val_loader, pl_module, zscore=True, k=15, use_distance_weight=True):
        all_vis, all_labels, all_vis_m2 = [], [], []
        latents_m1_2d_list, latents_m2_2d_list = [], []
        
        gene_m1_list = []
        gene_m2_list = []

        cluster_label_m1_list = []
        cluster_label_m2_list = []

        with torch.no_grad():
            # Get the first dataloader (in case of multiple dataloaders)
            # val_loader = trainer.datamodule.val_dataloader()

            for batch in val_loader:
                # batch should be a dict type containing inputs and labels
                if not isinstance(batch, dict):
                    raise TypeError(f"Expected batch to be dict, got {type(batch)}") 

                data_input_m1 = batch["data_input_item"].to(pl_module.device)
                data_input_m2 = batch["data_input_item_m2"].to(pl_module.device)
                labels_m2 = batch["label_m1"].to(pl_module.device)

                gene_m1 = batch["gene_m1"].to(pl_module.device)
                gene_m2 = batch["gene_m2"].to(pl_module.device)
                
                cluster_label_m1 = batch['cluster_label_m1']
                cluster_label_m2 = batch['cluster_label_m2']

                _, latents_m1_2d, vis_m1, _ = pl_module.forward(data_input_m1, tau=10)
                _, latents_m2_2d, vis_m2, _ = pl_module.forward_m2(data_input_m2, tau=10)
                # print(latents_m1_2d.shape, vis_m1.shape)
                # import pdb; pdb.set_trace()

                all_vis.append(vis_m1)
                all_vis_m2.append(vis_m2)
                latents_m1_2d_list.append(latents_m1_2d)
                latents_m2_2d_list.append(latents_m2_2d)
                all_labels.append(labels_m2)
                gene_m1_list.append(gene_m1)
                gene_m2_list.append(gene_m2)

                cluster_label_m1_list.append(cluster_label_m1)
                cluster_label_m2_list.append(cluster_label_m2)
                
                if len(all_vis) >= 30:
                    break

        all_vis_m1 = torch.cat(all_vis, dim=0).cpu().numpy()
        all_vis_m2 = torch.cat(all_vis_m2, dim=0).cpu().numpy()
        latents_m1_2d_list = torch.cat(latents_m1_2d_list, dim=0).cpu().numpy()
        latents_m2_2d_list = torch.cat(latents_m2_2d_list, dim=0).cpu().numpy()
        all_labels = torch.cat(all_labels, dim=0).cpu().numpy()

        gene_m1_numpy = torch.cat(gene_m1_list, dim=0).cpu().numpy()
        gene_m2_numpy = torch.cat(gene_m2_list, dim=0).cpu().numpy()

        cluster_label_m1_list = torch.cat(cluster_label_m1_list, dim=0).cpu().numpy()
        cluster_label_m2_list = torch.cat(cluster_label_m2_list, dim=0).cpu().numpy()

        # if zscore:
        # mu = latents_m2_2d_list.mean(axis=0,keepdims=True)
        # sigma = latents_m2_2d_list.std(axis=0,keepdims=True)+ 1e-8
        # latents_m2_2d_list = (latents_m2_2d_list-mu)/sigma
        # latents_m1_2d_list = (latents_m1_2d_list-mu)/sigma
        # else:
        #     all_vis_m2, all_vis_m1 = all_vis_m2, all_vis_m1
        latents_m1_2d_list = latents_m1_2d_list.reshape(latents_m1_2d_list.shape[0], -1)
        latents_m2_2d_list = latents_m2_2d_list.reshape(latents_m2_2d_list.shape[0], -1)
        all_vis_m2 = all_vis_m2.reshape(all_vis_m2.shape[0], -1)
        all_vis_m1 = all_vis_m1.reshape(all_vis_m1.shape[0], -1)
        
        label, center_cluster = leiden_cluster(latents_m1_2d_list, resolution=self.resolution)
        
        # latents_m2_2d_list = latents_m2_2d_list[:1000]
        # all_labels = all_labels[:1000]

        # import pdb; pdb.set_trace()
        knn = KNeighborsClassifier(
            n_neighbors=5,
            weights='distance' if use_distance_weight else 'uniform',
            n_jobs=-1
        )
        knn.fit(latents_m2_2d_list, all_labels)
        pseudo_labels_cluster = knn.predict(center_cluster)
        pseudo_labels_cell = np.zeros(latents_m1_2d_list.shape[0]) -1 
        
        label_list = np.unique(pseudo_labels_cluster)

        for i in range(len(label_list)):
            mask = label == i
            pseudo_labels_cell[mask] = label_list[i]

        return all_vis_m1, all_vis_m2, pseudo_labels_cell, all_labels, gene_m1_numpy, gene_m2_numpy, cluster_label_m1_list, cluster_label_m2_list

    def apply_umap(self, val_loader, pl_module, zscore=True, k=15, use_distance_weight=True):
        """
        对数据应用UMAP降维
        """
        all_data_input_m1, all_data_input_m2, all_labels_m1, all_labels_m2 = [], [], [], []
        # latents_m1_2d_list, latents_m2_2d_list = [], []

        with torch.no_grad():
            # Get the first dataloader (in case of multiple dataloaders)
            # val_loader = trainer.datamodule.val_dataloader()

            for batch in val_loader:
                data_input_m1 = batch["data_input_item"].to(pl_module.device)
                data_input_m2 = batch["data_input_item_m2"].to(pl_module.device)
                labels_m1 = batch["label"].to(pl_module.device)  # 修复：使用正确的键名
                labels_m2 = batch["label_m2"].to(pl_module.device)

                all_data_input_m1.append(data_input_m1)
                all_data_input_m2.append(data_input_m2)
                all_labels_m1.append(labels_m1)
                all_labels_m2.append(labels_m2)

        # 拼接所有batch的数据
        all_data_input_m1 = torch.cat(all_data_input_m1, dim=0).cpu().numpy()
        all_data_input_m2 = torch.cat(all_data_input_m2, dim=0).cpu().numpy()
        all_labels_m1 = torch.cat(all_labels_m1, dim=0).cpu().numpy()
        all_labels_m2 = torch.cat(all_labels_m2, dim=0).cpu().numpy()

        # import pdb; pdb.set_trace()

        all_vis_m1 = umap.UMAP(
            n_neighbors=min(k, len(all_data_input_m1) - 1),  # 确保邻居数不超过样本数
            min_dist=0.1,
            n_components=2,
            random_state=42,
            verbose=True
        ).fit_transform(all_data_input_m1)

        all_vis_m2 = umap.UMAP(
            n_neighbors=min(k, len(all_data_input_m2) - 1),  # 确保邻居数不超过样本数
            min_dist=0.1,
            n_components=2,
            random_state=42,
            verbose=True
        ).fit_transform(all_data_input_m2)
        
        print(f"M1={all_vis_m1.shape}, M2={all_vis_m2.shape}")

        return all_vis_m1, all_vis_m2, all_labels_m1, all_labels_m2

    # def get_visualization_data_m2(self, val_loader, pl_module):
    #     all_vis, all_labels = [], []

    #     with torch.no_grad():
    #         # Get the first dataloader (in case of multiple dataloaders)
    #         # val_loader = trainer.datamodule.val_dataloader()

    #         for batch in val_loader:
    #             # batch should be a dict type containing inputs and labels
    #             if not isinstance(batch, dict):
    #                 raise TypeError(f"Expected batch to be dict, got {type(batch)}") 

    #             # data_input = batch["data_input_item"].to(pl_module.device)
    #             # labels = batch["label"]  
    #             data_input_item_m2 = batch["data_input_item_m2"].to(pl_module.device)
    #             labels = batch["label_m2"]
                
    #             # 调用forward方法
    #             # _, _, latents_2d, _ = pl_module.forward_m2(data_input_item_m2, tau=10)
    #             _, latents_2d, vis_m2, _ = pl_module.forward_m2(data_input_item_m2, tau=10)

    #             all_vis.append(vis_m2)
    #             all_labels.append(labels)                

    #     # Concatenate results from all batches
    #     vis_data = torch.cat(all_vis, dim=0).cpu().numpy()
    #     labels_data = torch.cat(all_labels, dim=0).cpu().numpy()
        
    #     return vis_data, labels_data


    # def plot_scatter(self, vis_data, color_values, colorscale_choice='turbo'):

    #     # 可视化
    #     fig = go.Figure()
    #     # import pdb; pdb.set_trace()
    #     fig.add_trace(
    #         go.Scatter(
    #             x=vis_data[:, 0],
    #             y=vis_data[:, 1],
    #             mode='markers',
    #             marker=dict(
    #                 size=1,
    #                 color=color_values,  # 使用标签数据着色
    #                 colorscale=colorscale_choice,
    #                 showscale=True,
    #                 colorbar=dict(
    #                     title='Cell Type',
    #                     titleside="right",
    #                     tickmode="array",
    #                     len=0.9,
    #                     thickness=15,
    #                     x=1.02,
    #                 ),
    #             ),
    #             text=[f"Cell {i}" for i in range(len(vis_data))],
    #             hovertemplate='Cell: %{text}<br>Dim1: %{x:.2f}<br>Dim2: %{y:.2f}<extra></extra>'
    #         )
    #     )

    #     # ========== 综合评估指标计算 ==========
    #     # print("🔍 Computing comprehensive evaluation metrics...")
        
    #     # 使用新的综合评估方法
    #     fig_id = str(uuid.uuid4())[:8]  # 生成唯一ID
    #     path = f'fig_save/{fig_id}.png'
    #     # fig.write_image(path)  # 需要安装 kaleido 库

    #     pio.write_image(fig, path, format="png",width=800, height=750, scale=2)
        
    #     return fig, path        

    # def plot_scatter(self, vis_data, label_values):
    #     # label_values 是标签的整数（0~72）
    #     def fix_color(c):
    #         # 处理 hex 8位为6位
    #         if isinstance(c, str) and c.startswith('#') and len(c) == 9:
    #             return c[:7]
    #         return c

    #     color_list = [fix_color(c) for c in self.best_color]
    #     # 生成每个点的颜色
    #     colors = [color_list[int(lab) % len(color_list)] for lab in label_values]

    #     fig = go.Figure()
    #     fig.add_trace(
    #         go.Scatter(
    #             x=vis_data[:, 0],
    #             y=vis_data[:, 1],
    #             mode='markers',
    #             marker=dict(
    #                 size=1,
    #                 color=colors,  # 直接指定颜色
    #                 showscale=False,
    #             ),
    #             text=[f"Cell {i}, Label: {label_values[i]}" for i in range(len(vis_data))],
    #             hovertemplate='Cell: %{text}<br>Dim1: %{x:.2f}<br>Dim2: %{y:.2f}<extra></extra>'
    #         )
    #     )
    #     # 设置白色背景
    #     fig.update_layout(template="plotly_white")
    #     fig_id = str(uuid.uuid4())[:8]
    #     path = f'fig_save/{fig_id}.png'
    #     pio.write_image(fig, path, format="png", width=800, height=750, scale=2)
    #     return fig, path

    def plot_scatter(self, vis_data, label_values, max_points: int = 200000):
        """
        绘制散点并保存成 PNG。
        如果数据量过大，会随机采样 ``max_points`` 个点，
        以避免在渲染和导出时出现长时间卡顿。
        """
        # ----------- 1. 自动采样 -----------
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import uuid
        import os
        
        num_points = vis_data.shape[0]
        if num_points > max_points:
            sample_idx = np.random.choice(num_points, max_points, replace=False)
            vis_data = vis_data[sample_idx]
            label_values = label_values[sample_idx]

        # ----------- 2. 颜色准备 -----------
        def fix_color(c):
            # 将 8 位 hex 转为 6 位 hex
            if isinstance(c, str) and c.startswith('#') and len(c) == 9:
                return c[:7]
            return c

        color_list = [fix_color(c) for c in self.best_color]

        # 处理 label_values 的形状和类型
        label_values = np.asarray(label_values)
        if label_values.ndim == 2:
            if label_values.shape[1] == 1:
                label_values = label_values[:, 0]
            else:
                label_values = label_values.argmax(axis=1)
        label_values = label_values.astype(int).flatten()

        # 为每个点分配颜色
        colors = [color_list[int(lab) % len(color_list)] for lab in label_values]

        # ----------- 3. 创建图形 -----------
        fig, ax = plt.subplots(figsize=(8, 7.5), dpi=100)
        
        # ----------- 4. 绘制散点图 -----------
        # 获取唯一的标签值
        unique_labels = np.unique(label_values)
        
        # 为每个类别绘制散点（这样可以创建图例）
        for label in unique_labels:
            mask = label_values == label
            color = color_list[int(label) % len(color_list)]
            
            ax.scatter(
                vis_data[mask, 0],
                vis_data[mask, 1],
                c=color,
                s=1,  # 点的大小
                alpha=0.8,  # 透明度
                edgecolors='none',  # 去除边框以提高性能
                label=f'Class {label}'  # 图例标签
            )
        
        # ----------- 5. 设置样式 -----------
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        ax.grid(True, linestyle='-', linewidth=0.5, alpha=0.2)
        
        # 移除上边和右边的边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 添加图例
        if len(unique_labels) <= 20:  # 只有类别不太多时才显示图例
            ax.legend(loc='best', frameon=True, fancybox=True, shadow=True,
                    markerscale=5, fontsize=8, ncol=1)
        
        # ----------- 6. 保存图片 -----------
        # 确保保存目录存在
        os.makedirs('fig_save', exist_ok=True)
        
        fig_id = str(uuid.uuid4())[:8]
        path = f'fig_save/{fig_id}.png'
        
        # 保存图片，bbox_inches='tight' 可以去除多余的白边
        plt.savefig(path, format='png', dpi=100, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        
        # 关闭图形以释放内存
        plt.close(fig)
        
        return fig, path

    def plot_scatter_gene_expression(self, vis_data, gene_expression, gene_name=None, max_points: int = 200000):
        """
        绘制散点并使用基因表达量染色
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import uuid
        import os
        
        
        vis_data_mean = vis_data.mean(axis=0)
        vis_data_std = vis_data.std(axis=0)
        
        vis_data = (vis_data - vis_data_mean) / (vis_data_std + 1e-8)
        
        # 采样
        gene_expression = np.asarray(gene_expression).flatten()
        if vis_data.shape[0] > max_points:
            idx = np.random.choice(vis_data.shape[0], max_points, replace=False)
            vis_data = vis_data[idx]
            gene_expression = gene_expression[idx]
        
        # 绘图
        fig, ax = plt.subplots(figsize=(8, 7.5))
        scatter = ax.scatter(
            vis_data[:, 0], 
            vis_data[:, 1], 
            c=gene_expression,
            cmap='YlGnBu',  # 或 'Reds', 'YlOrRd'
            s=0.4,
            alpha=0.6
        )
        
        # 添加colorbar
        plt.colorbar(scatter, ax=ax)
        
        # 保存
        os.makedirs('fig_save', exist_ok=True)
        fig_id = str(uuid.uuid4())[:8]
        path = f'fig_save/{fig_id}.png'
        plt.savefig(path, format='png', dpi=100)
        plt.close(fig)
        
        return fig, path


    def plot_scatter_cross_modiality(self, vis_data_m1, vis_data_m2, max_points: int = 200000):
        """
        绘制散点并保存成 PNG。
        如果数据量过大，会随机采样 ``max_points`` 个点，
        以避免在渲染和导出时出现长时间卡顿。
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import uuid
        import os

        m1_mean = vis_data_m1.mean(axis=0)
        m1_std = vis_data_m1.std(axis=0)
        m2_mean = vis_data_m2.mean(axis=0)
        m2_std = vis_data_m2.std(axis=0)

        vis_data_m1 = (vis_data_m1 - m1_mean) / (m1_std + 1e-8)
        vis_data_m2 = (vis_data_m2 - m2_mean) / (m2_std + 1e-8)

        # ----------- 1. 自动采样 -----------
        num_points_m1 = vis_data_m1.shape[0]
        num_points_m2 = vis_data_m2.shape[0]
        
        if num_points_m1 > max_points:
            sample_idx = np.random.choice(num_points_m1, max_points, replace=False)
            vis_data_m1 = vis_data_m1[sample_idx]
        
        if num_points_m2 > max_points:
            sample_idx = np.random.choice(num_points_m2, max_points, replace=False)
            vis_data_m2 = vis_data_m2[sample_idx]
        
        # ----------- 2. 创建图形 -----------
        fig, ax = plt.subplots(figsize=(8, 7.5), dpi=100)
        
        # ----------- 3. 绘制散点 -----------
        # 绘制第一个模态（灰色）
        ax.scatter(
            vis_data_m1[:, 0],
            vis_data_m1[:, 1],
            c='grey',
            s=1,
            alpha=0.8,
            edgecolors='none',
            label='Modality 1'
        )
        
        # 绘制第二个模态（红色）
        ax.scatter(
            vis_data_m2[:, 0],
            vis_data_m2[:, 1],
            c='red',
            s=1,
            alpha=0.8,
            edgecolors='none',
            label='Modality 2'
        )
        
        # ----------- 4. 设置样式 -----------
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        ax.grid(True, linestyle='-', linewidth=0.5, alpha=0.2)
        
        # 移除上边和右边的边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 添加图例
        ax.legend(loc='best', frameon=True, fancybox=True, shadow=True,
                markerscale=5, fontsize=10)
        
        # ----------- 5. 保存图片 -----------
        os.makedirs('fig_save', exist_ok=True)
        
        fig_id = str(uuid.uuid4())[:8]
        path = f'fig_save/{fig_id}.png'
        
        plt.savefig(path, format='png', dpi=100, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        
        plt.close(fig)
        
        return fig, path

    # def plot_scatter_cross_modiality(self, vis_data_m1, vis_data_m2, max_points: int = 200000):
    #     """
    #     绘制散点并保存成 PNG。
    #     如果数据量过大，会随机采样 ``max_points`` 个点，
    #     以避免 Plotly + Kaleido 在渲染和导出时出现长时间卡顿。
    #     """
    #     # ----------- 1. 自动采样 -----------


    #     # ----------- 3. 绘制 -----------
    #     fig = go.Figure()
    #     fig.add_trace(
    #         go.Scatter(
    #             x=vis_data_m1[:, 0],
    #             y=vis_data_m1[:, 1],
    #             mode='markers',
    #             marker=dict(
    #                 size=1,
    #                 color='grey',
    #                 showscale=False,
    #             ),
    #         )
    #     )
    #     fig.add_trace(
    #         go.Scatter(
    #             x=vis_data_m2[:, 0],
    #             y=vis_data_m2[:, 1],
    #             mode='markers',
    #             marker=dict(
    #                 size=1,
    #                 color='red',
    #                 showscale=False,
    #             ),
    #         )
    #     )
    #     fig.update_layout(template="plotly_white")

    #     # ----------- 4. 保存 -----------
    #     import uuid
    #     import plotly.io as pio
    #     fig_id = str(uuid.uuid4())[:8]
    #     path = f'fig_save/{fig_id}.png'

    #     # 降低 scale 以减小文件体积，加速导出
    #     pio.write_image(fig, path, format="png", width=800, height=750, scale=1)
    #     return fig, path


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
        pio.write_image(fig, path, format="png",width=600, height=600, scale=1)
        # print(f"✅ M1 and M2 embeddings visualized and saved to {path}")
        return fig, path
    
    def print_label_stats(self, labels_data, str_info='m1', types=None):
        """
        统计M1伪标签的细胞类型数量和每种类型的比例，并打印输出。
        """
        import collections
        labels_flat = labels_data.flatten()
        total = len(labels_flat)
        counter = collections.Counter(labels_flat)
        num_types = len(counter)
        print(f"\n{str_info} predicted-label cell type total: {num_types}")
        print("cell type and its ratio:")
        for label, count in counter.most_common():
            ratio = count / total
            print(f"  label {label}: cell_type {types[label]} num {count}, ratio {ratio:.4f}")
            # print(f"  label {label}: num {count}, ratio {ratio:.4f}")


    def plot_heat_map_matplotlib(self, data):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6))
        cax = ax.matshow(data, cmap='viridis')
        fig.colorbar(cax)

        ax.set_xticks(np.arange(data.shape[1]))
        ax.set_yticks(np.arange(data.shape[0]))
        ax.set_xticklabels(np.arange(1, data.shape[1] + 1))
        ax.set_yticklabels(np.arange(1, data.shape[0] + 1))

        plt.xlabel("M2 Clusters")
        plt.ylabel("M1 Clusters")
        plt.title("Cluster Mapping Heatmap")

        plt.savefig("fig_save/cluster_mapping_heatmap.png", dpi=300)
        plt.close(fig)

        return fig, "fig_save/cluster_mapping_heatmap.png"


    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:

        # only run in gpu 0
        if trainer.global_rank != 0:
            return

        pl_module.eval()

        metrics_to_log = {}
        val_loader = trainer.val_dataloaders
        gene_m1 = list(trainer.datamodule.gene_name_m1)
        gene_m2 = list(trainer.datamodule.gene_name_m2)
        # import pdb; pdb.set_trace()
        print("starting get_visualization_data_m1")
        (
            all_vis_m1, all_vis_m2,
            pseudo_labels, all_labels, 
            gene_m1_numpy, gene_m2_numpy,
            cluster_label_m1, cluster_label_m2
        ) = self.get_visualization_data_m1(val_loader, pl_module, k=100)

        # import pdb; pdb.set_trace()

        fig_cluster_m1, path_label = self.plot_scatter(all_vis_m1, all_labels)
        fig_cluster_m1, path_clu_m1 = self.plot_scatter(all_vis_m1, cluster_label_m1)
        fig_cluster_m2, path_clu_m2 = self.plot_scatter(all_vis_m2, cluster_label_m2)

        metrics_to_log['latent_scatter/cluster_m1'] = wandb.Image(path_clu_m1)
        metrics_to_log['latent_scatter/cluster_m2'] = wandb.Image(path_clu_m2)

        gene_names_m1 = trainer.datamodule.gene_name_m1
        gene_names_m2 = trainer.datamodule.gene_name_m2
        list_cross_gene_m1m2 = list(set(gene_names_m1) & set(gene_names_m2))
        print(f"共有 {len(list_cross_gene_m1m2)} 个交叉基因")


        cluster_mapping_matrix_m1_to_m2 = trainer.datamodule.cluster_mapping_matrix_m1_to_m2
        _, fig_path_heatmap_cluster_mapping_matrix_m1_to_m2 = self.plot_heat_map_matplotlib(cluster_mapping_matrix_m1_to_m2)
        metrics_to_log['latent_scatter/cluster_mapping'] = wandb.Image(fig_path_heatmap_cluster_mapping_matrix_m1_to_m2)


        matched_m1 = (cluster_mapping_matrix_m1_to_m2[cluster_label_m1].sum(axis=1)>0).astype(np.float32)
        matched_m2 = (cluster_mapping_matrix_m1_to_m2.T[cluster_label_m2].sum(axis=1)>0).astype(np.float32)
        # import pdb; pdb.set_trace()
        fig_m1, path_m1_match = self.plot_scatter_gene_expression(
                all_vis_m1, gene_expression=matched_m1)
        fig_m2, path_m2_match = self.plot_scatter_gene_expression(
                all_vis_m2, gene_expression=matched_m2)
        metrics_to_log['match/path_m1_match'] = wandb.Image(path_m1_match)
        metrics_to_log['match/path_m2_match'] = wandb.Image(path_m2_match)



        # list_cross_gene_m1m2 = ['SAT1', 'NAP1L1', 'ANKRD12', 'TNFAIP3', 'TCF7']
        # list_cross_gene_m1m2 = ['TNFAIP3']
        # list_cross_gene_m1m2 = ['SRSF11', 'SAT1']
        list_cross_gene_m1m2 = trainer.datamodule.overlapping_genes
        for gene in list_cross_gene_m1m2:
            index_in_m1 = gene_m1.index(gene)
            index_in_m2 = gene_m2.index(gene)
            # if index_in_m1.size > 0 and index_in_m2.size > 0:
            # import pdb; pdb.set_trace()
            value_m1 = gene_m1_numpy[:, index_in_m1]
            value_m2 = gene_m2_numpy[:, index_in_m2]

            ranked_value_m1 = np.argsort(np.argsort(value_m1))
            ranked_value_m2 = np.argsort(np.argsort(value_m2))

            fig_m1, path_m1 = self.plot_scatter_gene_expression(
                all_vis_m1, gene_expression=ranked_value_m1)
            fig_m2, path_m2 = self.plot_scatter_gene_expression(
                all_vis_m2, gene_expression=ranked_value_m2)
            
            metrics_to_log[gene+'/gene_expression_m1'] = wandb.Image(path_m1)
            metrics_to_log[gene+'/gene_expression_m2'] = wandb.Image(path_m2)
            print('plot gene', gene)

            # print(f"基因 {gene} 的表达值: {value}")

        print("fig_m1")
        # import pdb; pdb.set_trace()
        # fig_m1, path_m1 = self.plot_scatter(all_vis_m1, pseudo_labels)

        # # color_values_m2 = np.log1p(1+labels_data_m2.reshape(-1))  # 确保颜色值是1D数组
        # fig_m2, path_m2 = self.plot_scatter(vis_data_m2, color_values_m2, colorscale_choice)
        print("fig_m2")
        # fig_m2, path_m2 = self.plot_scatter(all_vis_m2, all_labels)
        
        print("fig_m1_m2")
        # fig_m1_m2, path_m1_m2 = self.vis_m1_m2(all_vis_m1, all_vis_m2)
        fig_m1m2, path_m1_m2 = self.plot_scatter_cross_modiality(all_vis_m1, all_vis_m2)
        
        # val_loader = trainer.val_dataloaders
        
        # all_vis_m1, all_vis_m2, all_labels_m1, all_labels_m2 = self.apply_umap(val_loader, pl_module)
        # fig_m1, path_m1 = self.plot_scatter(all_vis_m1, all_labels_m1)
        # fig_m2, path_m2 = self.plot_scatter(all_vis_m2, all_labels_m2)
        # fig_m1m2, path_m1_m2 = self.plot_scatter_cross_modiality(all_vis_m1, all_vis_m2)
        
        
        # 准备记录到WandB的指标
        print("metrics_to_log")
        metrics_to_log.update( {
            # "latent_scatter/vis_m1": wandb.Image(path_m1),
            # "latent_scatter/vis_m2": wandb.Image(path_m2),
            "latent_scatter/vis_m1_m2": wandb.Image(path_m1_m2),
            "latent_scatter/label": wandb.Image(path_label),
            # "evaluation/svc_linear_m1": evaluation_results['svc_linear'],
            # "evaluation/svc_rbf_m1": evaluation_results['svc_rbf'],
            # "evaluation/svc_linear_m2": evaluation_results_m2['svc_linear'],
            # "evaluation/svc_rbf_m2": evaluation_results_m2['svc_rbf'],
            "evaluation/epoch": trainer.current_epoch,
        })
        
        # print(f"📊 Uploading visualization and SVC metrics to WandB at step {trainer.global_step}")
        # wandb.log(metrics_to_log, step=trainer.global_step)

        trainer.logger.log_metrics(metrics_to_log, step=trainer.global_step)
        
        # save the ckpt 
        ckpt_path = 'zzl_checkpoints/'
        ckpt_path_enc = os.path.join(ckpt_path, f"model_enc_epoch_{trainer.current_epoch}.ckpt")
        torch.save(pl_module.enc, ckpt_path_enc)
        ckpt_path_vis = os.path.join(ckpt_path, f"model_vis_epoch_{trainer.current_epoch}.ckpt")
        torch.save(pl_module.vis, ckpt_path_vis)
        print(f"✅ Visualization and SVC metrics uploaded successfully!")

    # def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
    #     """
    #     训练结束时统计并输出M1伪标签细胞类型数量和比例。
    #     """
    #     pl_module.eval()
    #     # 获取label到cell type的映射
    #     label_to_cell_type_m2 = trainer.datamodule.label_to_cell_type_m2
    #     val_loader = trainer.val_dataloaders
    #     all_vis_m1, all_vis_m2, pseudo_labels = self.get_visualization_data_m1(val_loader, pl_module)
    #     # vis_data_m2, labels_data_m2 = self.get_visualization_data_m2(val_loader, pl_module)

    #     self.print_label_stats(pseudo_labels, str_info='m1', types=label_to_cell_type_m2)
    #     # self.print_label_stats(labels_data_m2, str_info='m2', types=label_to_cell_type_m2)




