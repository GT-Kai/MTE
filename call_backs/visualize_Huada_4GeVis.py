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
# import plotly.express as px
# from sklearn.cluster import KMeans  
# from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, silhouette_score
# from sklearn.ensemble import RandomForestClassifier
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

    # def extract_malat1_expression(self, data_input, val_loader, modality='m1'):
    #     """
    #     从数据中提取MALAT1基因的表达量
        
    #     参数:
    #         data_input: 输入的基因表达数据 tensor
    #         val_loader: 数据加载器，包含基因名称信息
    #         modality: 'm1' 或 'm2'，指定是哪个模态的数据
        
    #     返回:
    #         malat1_expression: MALAT1基因的表达量 tensor
    #     """
    #     # 获取数据模块
    #     datamodule = val_loader.dataset.parent if hasattr(val_loader.dataset, 'parent') else None
        
    #     # 尝试从不同的属性获取基因名称
    #     gene_names = None
    #     if hasattr(datamodule, 'highly_variable_gene_names_m2') and modality == 'm2':
    #         gene_names = datamodule.highly_variable_gene_names_m2
    #     elif hasattr(datamodule, 'highly_variable_gene_names_m1') and modality == 'm1':
    #         gene_names = datamodule.highly_variable_gene_names_m1
    #     elif hasattr(datamodule, 'highly_variable_gene_names'):
    #         gene_names = datamodule.highly_variable_gene_names
        
    #     # 查找MALAT1基因的索引
    #     malat1_indices = []
    #     for i, gene_name in enumerate(gene_names):
    #         if 'MALAT1' in str(gene_name).upper():
    #             malat1_indices.append(i)
                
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
        all_target_genes_m1, all_target_genes_m2 = [], []  # 添加所有目标基因表达量列表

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

                all_vis.append(vis_m1)
                all_vis_m2.append(vis_m2)
                latents_m1_2d_list.append(latents_m1_2d)
                latents_m2_2d_list.append(latents_m2_2d)
                all_labels.append(labels_m2)
                
                # 直接从batch中获取所有目标基因表达量（dataloader已经提供）
                target_genes_m1 = batch["target_genes_expr_m1"]
                target_genes_m2 = batch["target_genes_expr_m2"]
                
                all_target_genes_m1.append(target_genes_m1)
                all_target_genes_m2.append(target_genes_m2)

        all_vis_m1 = torch.cat(all_vis, dim=0).cpu().numpy()
        all_vis_m2 = torch.cat(all_vis_m2, dim=0).cpu().numpy()
        latents_m1_2d_list = torch.cat(latents_m1_2d_list, dim=0).cpu().numpy()
        latents_m2_2d_list = torch.cat(latents_m2_2d_list, dim=0).cpu().numpy()
        all_labels = torch.cat(all_labels, dim=0).cpu().numpy()
        
        # 重新组织目标基因数据：将字典列表转换为每个基因的数组
        print("📊 Processing all target genes expression in callback...")
        
        # 获取目标基因列表（从第一个batch中获取）
        target_gene_names = list(all_target_genes_m1[0].keys())
        print(f"🧬 Target genes: {target_gene_names}")
        
        # 为每个目标基因准备数据字典
        processed_genes_m1 = {}
        processed_genes_m2 = {}
        
        for gene_name in target_gene_names:
            # M1数据：拼接所有batch的该基因数据
            gene_data_m1_batches = [batch_data[gene_name] for batch_data in all_target_genes_m1]
            all_gene_m1_raw = torch.cat(gene_data_m1_batches, dim=0).cpu().numpy()
            
            # M2数据：拼接所有batch的该基因数据
            gene_data_m2_batches = [batch_data[gene_name] for batch_data in all_target_genes_m2]
            all_gene_m2_raw = torch.cat(gene_data_m2_batches, dim=0).cpu().numpy()
            
            # M1数据处理：log1p → z-score → clip
            all_gene_m1_log = np.log1p(all_gene_m1_raw)
            all_gene_m1_scaled = (all_gene_m1_log - all_gene_m1_log.mean()) / all_gene_m1_log.std()
            # processed_genes_m1[gene_name] = np.clip(all_gene_m1_scaled, -10, 10)
            processed_genes_m1[gene_name] = all_gene_m1_scaled
            
            # M2数据处理：log1p → z-score
            all_gene_m2_log = np.log1p(all_gene_m2_raw)
            processed_genes_m2[gene_name] = (all_gene_m2_log - all_gene_m2_log.mean()) / all_gene_m2_log.std()
            
            print(f"📈 {gene_name} M1 Raw: range[{all_gene_m1_raw.min():.4f}, {all_gene_m1_raw.max():.4f}]")
            print(f"📈 {gene_name} M1 Processed: range[{processed_genes_m1[gene_name].min():.4f}, {processed_genes_m1[gene_name].max():.4f}]")
            print(f"📈 {gene_name} M2 Raw: range[{all_gene_m2_raw.min():.4f}, {all_gene_m2_raw.max():.4f}]") 
            print(f"📈 {gene_name} M2 Processed: range[{processed_genes_m2[gene_name].min():.4f}, {processed_genes_m2[gene_name].max():.4f}]")
        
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

        return all_vis_m1, all_vis_m2, pseudo_labels_cell, all_labels, processed_genes_m1, processed_genes_m2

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
    def plot_scatter(self, vis_data, color_values, max_points: int = 200000, use_continuous_color: bool = False, color_title: str = "Value"):
        """
        绘制散点并保存成 PNG。
        如果数据量过大，会随机采样 ``max_points`` 个点，
        以避免 Plotly + Kaleido 在渲染和导出时出现长时间卡顿。
        
        参数:
            vis_data: 2D可视化数据
            color_values: 用于染色的数值（离散标签或连续数值）
            max_points: 最大采样点数
            use_continuous_color: 是否使用连续颜色映射
            color_title: 颜色条标题
        """
        # ----------- 1. 自动采样 -----------
        import numpy as np
        num_points = vis_data.shape[0]
        if num_points > max_points:
            sample_idx = np.random.choice(num_points, max_points, replace=False)
            vis_data = vis_data[sample_idx]
            color_values = color_values[sample_idx]

        # 处理 color_values 的形状和类型
        color_values = np.asarray(color_values)
        if color_values.ndim == 2:
            if color_values.shape[1] == 1:
                color_values = color_values[:, 0]
            else:
                color_values = color_values.argmax(axis=1)
        color_values = color_values.flatten()

        # ----------- 2. 颜色准备 -----------
        if use_continuous_color:
            # 使用连续颜色映射 (如turbo色谱)
            colorscale = 'turbo'
            
            # 标准化颜色值到[0,1]区间
            color_min, color_max = color_values.min(), color_values.max()
            if color_max > color_min:
                normalized_colors = (color_values - color_min) / (color_max - color_min)
            else:
                normalized_colors = np.zeros_like(color_values)
            
            marker_config = dict(
                size=1,
                color=normalized_colors,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(
                    title=color_title,
                    titleside="right",
                    len=0.9,
                    thickness=15,
                    x=1.02,
                ),
            )
        else:
            # 使用离散颜色（原有逻辑）
            def fix_color(c):
                # 将 8 位 hex 转为 6 位 hex
                if isinstance(c, str) and c.startswith('#') and len(c) == 9:
                    return c[:7]
                return c

            color_list = [fix_color(c) for c in self.best_color]
            color_values = color_values.astype(int)
            colors = [color_list[int(lab) % len(color_list)] for lab in color_values]
            
            marker_config = dict(
                size=1,
                color=colors,
                showscale=False,
            )

        # ----------- 3. 绘制 -----------
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=vis_data[:, 0],
                y=vis_data[:, 1],
                mode='markers',
                marker=marker_config,
            )
        )
        
        # 设置布局，为连续颜色条留出空间
        layout_config = dict(template="plotly_white")
        if use_continuous_color:
            layout_config.update(dict(
                width=1000,  # 增加画布宽度容纳颜色条
                margin=dict(r=120)  # 增加右边距
            ))
        
        fig.update_layout(**layout_config)

        # ----------- 4. 保存 -----------
        import uuid
        import plotly.io as pio
        fig_id = str(uuid.uuid4())[:8]
        path = f'fig_save/{fig_id}.png'

        # 降低 scale 以减小文件体积，加速导出
        pio.write_image(fig, path, format="png", width=1000 if use_continuous_color else 800, height=750, scale=1)
        return fig, path


    def plot_scatter_cross_modiality(self, vis_data_m1, vis_data_m2, max_points: int = 200000):
        """
        绘制散点并保存成 PNG。
        如果数据量过大，会随机采样 ``max_points`` 个点，
        以避免 Plotly + Kaleido 在渲染和导出时出现长时间卡顿。
        """
        # ----------- 1. 自动采样 -----------


        # ----------- 3. 绘制 -----------
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=vis_data_m1[:, 0],
                y=vis_data_m1[:, 1],
                mode='markers',
                marker=dict(
                    size=1,
                    color='grey',
                    showscale=False,
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=vis_data_m2[:, 0],
                y=vis_data_m2[:, 1],
                mode='markers',
                marker=dict(
                    size=1,
                    color='red',
                    showscale=False,
                ),
            )
        )
        fig.update_layout(template="plotly_white")

        # ----------- 4. 保存 -----------
        import uuid
        import plotly.io as pio
        fig_id = str(uuid.uuid4())[:8]
        path = f'fig_save/{fig_id}.png'

        # 降低 scale 以减小文件体积，加速导出
        pio.write_image(fig, path, format="png", width=800, height=750, scale=1)
        return fig, path

    def plot_cluster_mapping_heatmap(self, cluster_mapping_matrix, n_cluster):
        """
        生成聚类映射热力图可视化
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        import uuid
        
        plt.figure(figsize=(20, 20))
        sns.heatmap(
            cluster_mapping_matrix, 
            annot=False, 
            fmt="d", 
            cmap="YlGnBu", 
            cbar_kws={"label": "M2 Cluster Indices"}, 
            xticklabels=range(n_cluster), 
            yticklabels=range(n_cluster), 
            linewidths=0.5, 
            linecolor='black', 
            square=True, 
            cbar=False
        )
        plt.title("Top-3 M2 Cluster Indices for Each M1 Cluster")
        plt.xlabel("M1 Cluster Indices")
        plt.ylabel("M2 Cluster Indices")
        
        # 保存图片
        import os
        os.makedirs('fig_save', exist_ok=True)  # 确保目录存在
        fig_id = str(uuid.uuid4())[:8]
        path = f'fig_save/{fig_id}_cluster_mapping.png'
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形以释放内存
        
        return path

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

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:

        pl_module.eval()

        val_loader = trainer.val_dataloaders
        print("starting get_visualization_data_m1")
        all_vis_m1, all_vis_m2, pseudo_labels, all_labels, processed_genes_m1, processed_genes_m2 = self.get_visualization_data_m1(val_loader, pl_module, k=100)
        
        # 为所有目标基因生成可视化图片
        target_gene_names = list(processed_genes_m1.keys())
        gene_figures_m1 = {}
        gene_figures_m2 = {}
        
        for gene_name in target_gene_names:
            print(f"fig_m1 with {gene_name} coloring")
            # 使用该基因表达量进行M1染色
            fig_m1, path_m1 = self.plot_scatter(
                all_vis_m1, 
                processed_genes_m1[gene_name], 
                use_continuous_color=True, 
                color_title=f"{gene_name} Expression (M1)"
            )
            gene_figures_m1[gene_name] = (fig_m1, path_m1)
            
            print(f"fig_m2 with {gene_name} coloring")
            # 使用该基因表达量进行M2染色
            fig_m2, path_m2 = self.plot_scatter(
                all_vis_m2, 
                processed_genes_m2[gene_name], 
                use_continuous_color=True, 
                color_title=f"{gene_name} Expression (M2)"
            )
            gene_figures_m2[gene_name] = (fig_m2, path_m2)
        
        print("fig_m1_with_labels (traditional discrete coloring)")
        # 额外生成使用传统离散标签的图作为对比
        fig_m1_labels, path_m1_labels = self.plot_scatter(
            all_vis_m1, 
            pseudo_labels, 
            use_continuous_color=False
        )
        
        print("fig_m2_with_labels (traditional discrete coloring)")
        fig_m2_labels, path_m2_labels = self.plot_scatter(
            all_vis_m2, 
            all_labels, 
            use_continuous_color=False
        )
        
        print("fig_m1_m2")
        # 跨模态对比图
        fig_m1m2, path_m1_m2 = self.plot_scatter_cross_modiality(all_vis_m1, all_vis_m2)
        
        print("cluster_mapping_heatmap")
        # 生成聚类映射热力图
        cluster_mapping_matrix = trainer.datamodule.cluster_mapping_matrix_m1_to_m2
        n_cluster = trainer.datamodule.n_cluster
        path_cluster_mapping = self.plot_cluster_mapping_heatmap(cluster_mapping_matrix, n_cluster)
        
        # 准备记录到WandB的指标
        print("metrics_to_log")
        metrics_to_log = {
            "latent_scatter/vis_m1_labels": wandb.Image(path_m1_labels),
            "latent_scatter/vis_m2_labels": wandb.Image(path_m2_labels),
            "latent_scatter/vis_m1_m2": wandb.Image(path_m1_m2),
            "cluster_analysis/cluster_mapping_heatmap": wandb.Image(path_cluster_mapping),
            "evaluation/epoch": trainer.current_epoch,
        }
        
        # 为每个目标基因添加可视化结果到日志
        for gene_name in target_gene_names:
            _, path_m1 = gene_figures_m1[gene_name]
            _, path_m2 = gene_figures_m2[gene_name]
            metrics_to_log[f"latent_scatter/vis_m1_{gene_name}"] = wandb.Image(path_m1)
            metrics_to_log[f"latent_scatter/vis_m2_{gene_name}"] = wandb.Image(path_m2)
        
        trainer.logger.log_metrics(metrics_to_log, step=trainer.global_step)
        print(f"✅ 已生成所有目标基因（{target_gene_names}）表达量染色的可视化图和聚类映射热力图！")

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




