import lightning as pl
from torch.utils.data import DataLoader
import scanpy as sc
import joblib
import os
import torch
import numpy as np
from torch.utils import data
from sklearn.decomposition import PCA

from pynndescent import NNDescent

from sklearn.metrics import pairwise_distances
import anndata
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import tqdm

class DataSetM1M2(data.Dataset):
    def __init__(self, 
                 data_m1, label_m1, neighbors_index_m1,
                 data_m2=None, label_m2=None, neighbors_index_m2=None,
                 cluster_mapping_matrix_m1_to_m2=None,
                 cluster_pred_m1=None, cluster_pred_m2=None,
                 n_f_per_cluster=None,
                 sample_data_size_m1=None, sample_data_size_m2=None,
                 target_genes_expr_m1=None, target_genes_expr_m2=None):  # 所有目标基因表达量字典
        
        # Convert to torch tensors for faster access
        self.data_m1 = torch.from_numpy(data_m1).float()
        self.label_m1 = torch.from_numpy(label_m1).long()
        self.neighbors_index_m1 = neighbors_index_m1

        self.data_m2 = torch.from_numpy(data_m2).float() if data_m2 is not None else None
        self.label_m2 = torch.from_numpy(label_m2).long() if label_m2 is not None else None
        self.neighbors_index_m2 = neighbors_index_m2

        self.cluster_mapping_matrix_m1_to_m2 = cluster_mapping_matrix_m1_to_m2
        self.cluster_pred_m1 = cluster_pred_m1
        self.cluster_pred_m2 = cluster_pred_m2
        self.n_f_per_cluster = n_f_per_cluster
        self.sample_data_size_m1 = sample_data_size_m1
        self.sample_data_size_m2 = sample_data_size_m2
        
        # 预提取的所有目标基因表达量数据
        self.target_genes_expr_m1 = {}
        self.target_genes_expr_m2 = {}
        
        if target_genes_expr_m1 is not None:
            for gene_name, expr_data in target_genes_expr_m1.items():
                self.target_genes_expr_m1[gene_name] = torch.from_numpy(expr_data).float()
                
        if target_genes_expr_m2 is not None:
            for gene_name, expr_data in target_genes_expr_m2.items():
                self.target_genes_expr_m2[gene_name] = torch.from_numpy(expr_data).float()
        
        print("✅ DataSetM1M2 initialized, all target genes data preloaded")
        if self.target_genes_expr_m1:
            print(f"   M1 target genes: {list(self.target_genes_expr_m1.keys())}")
            for gene, data in self.target_genes_expr_m1.items():
                print(f"      {gene}: {data.shape}")
        if self.target_genes_expr_m2:
            print(f"   M2 target genes: {list(self.target_genes_expr_m2.keys())}")
            for gene, data in self.target_genes_expr_m2.items():
                print(f"      {gene}: {data.shape}")
        
        # Precompute M1→M2 index mapping for efficiency
        self.data_m1_to_m2_map = self._precompute_m1_to_m2_map()

    def __len__(self):
        return len(self.data_m1)
    
    def _find_gene_index(self, gene_names, target_gene, modality):
        """
        查找目标基因在基因列表中的索引
        
        Args:
            gene_names: 基因名称列表
            target_gene: 目标基因名称
            modality: 模态名称 (用于日志输出)
        
        Returns:
            int: 基因索引，如果未找到返回0 (使用第一个基因作为默认值)
        """        
        # 查找目标基因
        target_indices = []
        for i, gene_name in enumerate(gene_names):
            if target_gene.upper() in str(gene_name).upper():
                target_indices.append(i)
        

        gene_idx = target_indices[0]
        print(f"✅ {modality} find {target_gene} gene: index {gene_idx}, gene name: {gene_names[gene_idx]}")
        return gene_idx
        
    def _precompute_m1_to_m2_map(self):
        print("Precomputing M1 to M2 mapping...")

        # 提前建立 M2 cluster → index list 的反向索引
        from collections import defaultdict
        cluster_m2_to_indices = defaultdict(list)
        for idx, c in enumerate(self.cluster_pred_m2):
            cluster_m2_to_indices[c].append(idx)
        # 转为 numpy 数组（更快）
        for c in cluster_m2_to_indices:
            cluster_m2_to_indices[c] = np.array(cluster_m2_to_indices[c], dtype=np.int32)

        # 映射数组
        mapping_arr = []
        for idx in tqdm.tqdm(range(len(self.data_m1))):
            cluster_m1 = self.cluster_pred_m1[idx]
            bool_line = self.cluster_mapping_matrix_m1_to_m2[cluster_m1]
            if not np.any(bool_line):
                mapping_arr.append(np.array([], dtype=np.int32))
                continue
            cluster_m2 = np.where(bool_line)[0][0]
            m2_indices = cluster_m2_to_indices.get(cluster_m2, np.array([], dtype=np.int32))
            mapping_arr.append(m2_indices)

        return mapping_arr

    # def _precompute_m1_to_m2_map(self):
    #     save_path = f"huada_pbmc_bin20_m1_to_m2_mapping_{self.sample_data_size_m1}_{self.sample_data_size_m2}.pkl"
    #     if os.path.exists(save_path):
    #         print(f"Loading mapping from: {save_path}")
    #         mapping_arr = joblib.load(save_path)
    #         return mapping_arr

    #     print("Precomputing M1 to M2 mapping...")
    #     mapping_arr = []
    #     for idx in tqdm.tqdm(range(len(self.data_m1))):
    #         cluster_m1 = self.cluster_pred_m1[idx]
    #         bool_line = self.cluster_mapping_matrix_m1_to_m2[cluster_m1]
    #         if not np.any(bool_line):
    #             mapping_arr.append(np.array([], dtype=np.int32))
    #             continue
    #         cluster_m2 = np.where(bool_line)[0][0]
    #         m2_indices = np.where(self.cluster_pred_m2 == cluster_m2)[0].astype(np.int32)
    #         mapping_arr.append(m2_indices if len(m2_indices) > 0 else np.array([], dtype=np.int32))
    #     joblib.dump(mapping_arr, save_path)
    #     print(f"M1->M2 mapping saved: {save_path}")

    #     return mapping_arr


    # def _precompute_m1_to_m2_map(self):
    #     save_path = f"huada_pbmc_bin20_m1_to_m2_mapping_{self.sample_data_size_m1}_{self.sample_data_size_m2}.pkl"
    #     if os.path.exists(save_path):
    #         print(f"M1->M2 mapping already exists, loading from: {save_path}")
    #         with open(save_path, "rb") as f:
    #             print(f"Loading M1->M2 mapping from: {save_path}")
    #             mapping = pickle.load(f)
    #             print(f"M1->M2 mapping loaded: {len(mapping)}")
    #         return mapping
            
    #     print("Precomputing M1 to M2 mapping...")
    #     mapping = {}
    #     for idx in tqdm.tqdm(range(len(self.data_m1))):
    #         cluster_m1 = self.cluster_pred_m1[idx]
    #         bool_line = self.cluster_mapping_matrix_m1_to_m2[cluster_m1]
    #         if not np.any(bool_line):
    #             mapping[idx] = None
    #             continue
    #         cluster_m2 = np.where(bool_line)[0][0]
    #         m2_indices = np.where(self.cluster_pred_m2 == cluster_m2)[0]
    #         mapping[idx] = m2_indices if len(m2_indices) > 0 else None
        
    #     # save_path = "huada_pbmc_bin20_m1_to_m2_mapping.pkl"
    #     with open(save_path, "wb") as f:
    #         pickle.dump(mapping, f)
    #     print(f"M1->M2 mapping already saved to: {save_path}")

    #     return mapping

    # def precompute_m1_to_top3_m2_map(cluster_pred_m1, cluster_pred_m2, cluster_mapping_matrix_m1_to_m2):
    #     """
    #     For each data point in m1, get all m2 indices belonging to its top-3 matched clusters.

    #     Args:
    #         cluster_pred_m1: [n_m1] array of m1 cluster assignment
    #         cluster_pred_m2: [n_m2] array of m2 cluster assignment
    #         cluster_mapping_matrix_m1_to_m2: [n_cluster, n_cluster] binary (top-3 matching)

    #     Returns:
    #         mapping: list of arrays, mapping[i] is the m2 indices matching m1 data point i's top-3 clusters
    #     """
    #     n_m1 = cluster_pred_m1.shape[0]
    #     n_cluster = cluster_mapping_matrix_m1_to_m2.shape[0]

    #     # 1. 建立 m2 cluster 到其所有数据点索引的字典
    #     m2_cluster_to_indices = defaultdict(list)
    #     for i, c in enumerate(cluster_pred_m2):
    #         m2_cluster_to_indices[c].append(i)
    #     # 转为 array，便于后续连接
    #     for c in m2_cluster_to_indices:
    #         m2_cluster_to_indices[c] = np.array(m2_cluster_to_indices[c])

    #     # 2. 对于每个 m1 数据点，找到其 cluster 对应的 top-3 m2 clusters
    #     mapping = []
    #     for idx in range(n_m1):
    #         cluster_m1 = cluster_pred_m1[idx]
    #         top3_m2_clusters = np.where(cluster_mapping_matrix_m1_to_m2[cluster_m1])[0]
    #         # 合并所有这些 m2 cluster 下的数据点索引
    #         all_indices = np.concatenate([
    #             m2_cluster_to_indices[c] for c in top3_m2_clusters if c in m2_cluster_to_indices
    #         ]) if len(top3_m2_clusters) > 0 else np.array([], dtype=int)
    #         mapping.append(all_indices)
    #     return mapping


    def map_data_m1_to_m2(self, data_m1_index):
        m2_candidates = self.data_m1_to_m2_map[data_m1_index]
        if m2_candidates is None or len(m2_candidates) == 0:
            return np.random.randint(len(self.data_m2))  # fallback
        return m2_candidates[np.random.randint(len(m2_candidates))]

    def augment(self, data_input_item, index, uniform_param=1.0, augment_bool=True):
        if augment_bool:
            neighbor_index_list = self.neighbors_index_m1[index]
            if len(neighbor_index_list) > 0:
                selected_index = neighbor_index_list[np.random.randint(len(neighbor_index_list))]
                alpha = np.random.uniform(0, uniform_param)
                selected_data_input = self.data_m1[selected_index]
                data_input_aug = data_input_item * alpha + selected_data_input * (1 - alpha)
                return data_input_item, data_input_aug
        return data_input_item, data_input_item

    def augment_m2(self, data_input_item, index, uniform_param=1.0, augment_bool=True):
        if augment_bool:
            neighbor_index_list = self.neighbors_index_m2[index]
            if len(neighbor_index_list) > 0:
                selected_index = neighbor_index_list[np.random.randint(len(neighbor_index_list))]
                alpha = np.random.uniform(0, uniform_param)
                selected_data_input = self.data_m2[selected_index]
                data_input_aug = data_input_item * alpha + selected_data_input * (1 - alpha)
                return data_input_item, data_input_aug
        return data_input_item, data_input_item

    def __getitem__(self, index):
        index = index % len(self.data_m1)

        # Modality 1
        data_input_item = self.data_m1[index]
        label = self.label_m1[index]
        data_input_item, data_input_aug = self.augment(data_input_item, index)
        
        # 直接使用预提取的M1所有目标基因表达量
        target_genes_m1 = {}
        for gene_name, gene_expr in self.target_genes_expr_m1.items():
            target_genes_m1[gene_name] = gene_expr[index] if gene_expr is not None else torch.tensor(0.0)

        # Modality 2
        index_m2 = self.map_data_m1_to_m2(index)
        data_input_item_m2 = self.data_m2[index_m2]
        label_m2 = self.label_m2[index_m2]
        data_input_item_m2, data_input_aug_m2 = self.augment_m2(data_input_item_m2, index_m2)
        
        # 直接使用预提取的M2所有目标基因表达量
        target_genes_m2 = {}
        for gene_name, gene_expr in self.target_genes_expr_m2.items():
            target_genes_m2[gene_name] = gene_expr[index_m2] if gene_expr is not None else torch.tensor(0.0)

        return {
            "data_input_item": data_input_item,
            "data_input_aug": data_input_aug,
            "label": label,
            "index": index,
            "data_input_item_m2": data_input_item_m2,
            "data_input_aug_m2": data_input_aug_m2,
            "label_m2": label_m2,
            "index_m2": index_m2,
            "target_genes_expr_m1": target_genes_m1,
            "target_genes_expr_m2": target_genes_m2,
        }

class M1M2DataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_path: str = "/zangzelin/data",
        batch_size: int = 32,
        num_workers: int = 1,
        K: int = 3,
        uselabel: bool = False,
        pca_dim: int = 50,
        n_cluster: int = 100,
        n_f_per_cluster: int = 3,
        l_token: int = 10,
        seed: int = 0,
        sample_data_size_m1: int = 60000,
        sample_data_size_m2: int = 80000,
        top_genes_m1: int = 200,  # 添加M1的top_genes参数
        top_genes_m2: int = 500,  # 添加M2的top_genes参数
        rrc_rate: float = 0.8,
        trans_range: int = 6,
        num_positive_samples=1,
        top_genes: int = None,  # 添加top_genes参数
        use_cache: bool = True,  # 添加缓存控制参数
        # unique_cell_types = None,  # 添加unique_cell_types参数
        m1_gene_missing_rate_threshold: float = 0.8,
        top_k: int = 2,
        index_genes: list = None,  # 添加index_genes参数
        plot_genes: list = None,
        **kwargs,  # 添加kwargs来接收其他数据集特定参数
    ):
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.uselabel = uselabel
        self.pca_dim = pca_dim
        self.n_cluster = n_cluster
        self.n_f_per_cluster = n_f_per_cluster
        self.l_token = l_token
        self.K = K
        self.seed = seed
        self.rrc_rate = rrc_rate
        self.trans_range = trans_range
        self.num_positive_samples = num_positive_samples
        self.top_genes = top_genes  # 保存top_genes参数
        self.use_cache = use_cache  # 保存缓存控制参数
        self.dataset_kwargs = kwargs  # 保存额外的数据集参数
        self.sample_data_size_m1 = sample_data_size_m1  # 默认采样数据大小
        self.sample_data_size_m2 = sample_data_size_m2  # 默认采样数据大小
        self.top_genes_m1 = top_genes_m1
        self.top_genes_m2 = top_genes_m2  # 保存M2的top_genes参数
        self.n_cluster = n_cluster  # 保存聚类数参数
        self.m1_gene_missing_rate_threshold = m1_gene_missing_rate_threshold
        self.top_k = top_k
        # self.unique_cell_types = unique_cell_types
        
        # 定义目标基因列表
        self.plot_genes = ['MALAT1', 'TMSB4X', 'S100A8', 'HBA2']
        print(f"plot genes list: {self.plot_genes}")
        
        # 设置index_gene
        self.index_genes = index_genes
        print(f"index genes list: {self.index_genes}")
        
        super().__init__()

    def load_data_from_raw_m2(self, sample_data_size=60000, top_genes_m2=500):

        # 加载原始完整数据
        adata_original = sc.read_h5ad("/zangzelin/data/NatualCohort_All_FinalAnnotation_Counts_1000kcells_36326genes.h5ad")
        adata = adata_original.copy()  # 创建副本用于处理

        down_sample_index_var = np.random.choice(adata.shape[0], 10000, replace=False)
        adata_down = adata[down_sample_index_var, :].copy()
        sc.pp.normalize_total(adata_down, target_sum=1e4)
        sc.pp.log1p(adata_down)

        sc.pp.highly_variable_genes(
            adata_down, n_top_genes=top_genes_m2, flavor="seurat_v3"
        )
        highly_variable_gene_names = list(
            adata_down.var_names[adata_down.var.highly_variable]
        )
        
        # 在基因过滤之前，先从完整数据中找到目标基因索引
        print("find target genes index in M2 full data...")
        target_genes_info = {}  # 存储目标基因信息 {gene_name: {'idx': idx, 'var_name': var_name}}
        index_genes_info = {}   # 存储index基因信息 {gene_name: {'idx': idx, 'var_name': var_name}}
        
        for plot_gene in self.plot_genes:
            found = False
            for i, gene_name in enumerate(adata.var_names):
                if plot_gene.upper() in str(gene_name).upper():
                    target_genes_info[plot_gene] = {'idx': i, 'var_name': gene_name}
                    print(f"✅ find {plot_gene} in M2 full data: index {i}, gene name: {gene_name}")
                    found = True
                    break
            if not found:
                raise ValueError(f"❌ not find {plot_gene} in M2 full data!")
        
        # 额外：查找并记录 index_genes 在完整数据中的索引
        if self.index_genes is not None:
            print("find index genes index in M2 full data...")
            for idx_gene in self.index_genes:
                found = False
                for i, gene_name in enumerate(adata.var_names):
                    if idx_gene.upper() in str(gene_name).upper():
                        index_genes_info[idx_gene] = {'idx': i, 'var_name': gene_name}
                        print(f"✅ find {idx_gene} in M2 full data: index {i}, gene name: {gene_name}")
                        found = True
                        break
                if not found:
                    raise ValueError(f"❌ not find {idx_gene} in M2 full data!")
        
        print(f"✅ M2 data find all {len(target_genes_info)} target genes")
        
        # 强行保留所有目标基因：如果不在高变基因中，添加它们
        print("check and force to keep target genes in highly variable genes list...")
        target_genes_forced = []
        
        for plot_gene in self.plot_genes:
            target_var_name = target_genes_info[plot_gene]['var_name']
            target_in_hvg = False
            target_idx_in_down = None
            
            # 在下采样数据中查找该目标基因
            for i, gene_name in enumerate(adata_down.var_names):
                if str(gene_name) == str(target_var_name):
                    target_idx_in_down = i
                    if adata_down.var.highly_variable[i]:
                        target_in_hvg = True
                    break
            
            if target_idx_in_down is not None and not target_in_hvg:
                print(f"⚠️ {plot_gene} gene not in highly variable genes list, force to add")
                adata_down.var.highly_variable[target_idx_in_down] = True
                target_genes_forced.append(plot_gene)
        
        # 额外：强行保留所有 index_genes
        index_genes_forced = []
        if self.index_genes is not None and len(self.index_genes) > 0:
            print("check and force to keep index genes in highly variable genes list...")
            for idx_gene in self.index_genes:
                target_var_name = index_genes_info[idx_gene]['var_name']
                target_in_hvg = False
                target_idx_in_down = None
                for i, gene_name in enumerate(adata_down.var_names):
                    if str(gene_name) == str(target_var_name):
                        target_idx_in_down = i
                        if adata_down.var.highly_variable[i]:
                            target_in_hvg = True
                        break
                if target_idx_in_down is not None and not target_in_hvg:
                    print(f"⚠️ {idx_gene} gene not in highly variable genes list, force to add")
                    adata_down.var.highly_variable[target_idx_in_down] = True
                    index_genes_forced.append(idx_gene)
        
        if target_genes_forced:
            print(f"force to add target genes: {target_genes_forced}")
            print(f"updated highly variable genes number: {np.sum(adata_down.var.highly_variable):,}")
            # 更新高变基因名称列表
            highly_variable_gene_names = list(
                adata_down.var_names[adata_down.var.highly_variable]
            )
        if self.index_genes is not None and index_genes_forced:
            print(f"force to add index genes: {index_genes_forced}")
            print(f"updated highly variable genes number: {np.sum(adata_down.var.highly_variable):,}")
            highly_variable_gene_names = list(
                adata_down.var_names[adata_down.var.highly_variable]
            )
        
        # 现在进行基因过滤
        adata = adata[:, adata_down.var.highly_variable]

        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver="arpack")

        # adata_tmp_var = adata[down_sample_index_var, :].copy()
        # data_dense_var = np.asarray(adata_tmp_var.X.todense())
        # gene_vars = np.var(data_dense_var, axis=0)

        cell_types = adata.obs["final_annotation"]
        unique_cell_types = cell_types.unique()
        cell_type_to_num = {
            cell_type: i for i, cell_type in enumerate(unique_cell_types)
        }
        # Types = unique_cell_types.values  # 不再需要，使用label_to_cell_type_m2映射

        # 第二次采样：down_sample_index_data细胞作为最终训练数据
        down_sample_index_data = np.random.choice(
            adata.shape[0], sample_data_size, replace=False
        )

        # # 提取完整数据：down_sample_index_data x 36K（所有基因）
        # X_full = np.asarray(adata[down_sample_index_data, :].X.todense())

        # # 生成对应的细胞类型标签
        cell_types_sampled = adata[down_sample_index_data].obs["final_annotation"]
        LABEL = np.array(
            [cell_type_to_num[ct] for ct in cell_types_sampled], dtype=np.int32
        )

        # 保存label到cell type的映射
        self.label_to_cell_type_m2 = {i: cell_type for cell_type, i in cell_type_to_num.items()}

        # # 根据当前任务的top_genes选择基因
        # mask_gene = np.argsort(gene_vars)[-self.top_genes:]
        # X_top_genes = X_full[:, mask_gene]  # down_sample_index_data x top_genes
        # import pdb; pdb.set_trace()
        X_pca = np.asarray(adata.obsm["X_pca"])[down_sample_index_data]
        
        # 处理不同类型的矩阵格式
        X_matrix = adata[down_sample_index_data, :].X
        if hasattr(X_matrix, 'todense'):
            # 稀疏矩阵
            X_gene = X_matrix.todense()
        else:
            # 密集矩阵或ArrayView
            X_gene = np.asarray(X_matrix)

        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data

        # 验证所有目标基因确实被保留在最终基因集合中
        print("check and force to keep target genes in final gene set...")
        preserved_target_genes = {}
        
        for plot_gene in self.plot_genes:
            preserved = False
            for gene_name in adata.var_names:
                if plot_gene.upper() in str(gene_name).upper():
                    preserved = True
                    preserved_target_genes[plot_gene] = gene_name
                    print(f"✅ {plot_gene} gene keep in final M2 gene set: {gene_name}")
                    break
            if not preserved:
                raise ValueError(f"❌ {plot_gene} gene not keep in final M2 gene set!")
        
        print(f"🎉 all {len(preserved_target_genes)} target genes keep in final M2 gene set!")

        # 额外：验证所有 index_genes 确实被保留
        if self.index_genes is not None and len(self.index_genes) > 0:
            print("check and force to keep index genes in final gene set...")
            preserved_index_genes = {}
            for idx_gene in self.index_genes:
                preserved = False
                for gene_name in adata.var_names:
                    if idx_gene.upper() in str(gene_name).upper():
                        preserved = True
                        preserved_index_genes[idx_gene] = gene_name
                        print(f"✅ {idx_gene} gene keep in final M2 gene set: {gene_name}")
                        break
                if not preserved:
                    raise ValueError(f"❌ {idx_gene} gene not keep in final M2 gene set!")

        # 从原始数据中提取所有目标基因表达量并进行标准化处理
        print("extract and normalize target genes expression from M2 full data...")
        target_genes_expr_m2 = {}
        
        for plot_gene in self.plot_genes:
            target_idx = target_genes_info[plot_gene]['idx']
            # 处理不同类型的矩阵格式
            target_matrix = adata_original[down_sample_index_data, target_idx].X
            if hasattr(target_matrix, 'toarray'):
                # 稀疏矩阵
                target_expr = np.asarray(target_matrix.toarray()).flatten()
            else:
                # 密集矩阵或ArrayView
                target_expr = np.asarray(target_matrix).flatten()
            target_genes_expr_m2[plot_gene] = target_expr
            print(f"   {plot_gene} expression extract done: {target_expr.shape}")
        
        # 返回所有目标基因表达量字典
        return X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m2

    def load_data_m2(self, data_path, sample_data_size=60000, top_genes_m2=500):
        print(
            f"Loading M2 bin20 data from {data_path} with sample_data_size={sample_data_size}..."
        )
        length = len(self.index_genes)
        cache_path = f"huada_FinalAnnotation_{sample_data_size}_cache_top{top_genes_m2}_IndexGenes_len{length}.pkl"

        if os.path.exists(cache_path):
            print(f"Loading data from cache for top_genes={top_genes_m2}...")
            try:
                # 尝试加载包含目标基因的新格式缓存
                X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m2 = joblib.load(cache_path)
                print("✅ successfully load cache with target genes data")
            except (ValueError, IndexError):
                # 如果是旧格式缓存，回退到重新生成
                print("⚠️ cache format mismatch, regenerate cache with target genes data...")
                return self.load_data_from_raw_m2(sample_data_size=sample_data_size, top_genes_m2=top_genes_m2)

            # 从缓存加载时，需要重新建立label到cell type的映射
            # 这里需要重新加载原始数据来获取cell type信息
            _, _, _, _, _ = self.load_data_from_raw_m2(sample_data_size=sample_data_size, top_genes_m2=top_genes_m2)

            # debug output: confirm the dimension of data loaded from cache
            print(f"🔍 Cached data shape: {X_pca.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m2}")
            print(f"🔍 M2 target genes data: {list(target_genes_expr_m2.keys())}")

            return X_pca, np.asarray(X_gene), LABEL, highly_variable_gene_names, target_genes_expr_m2
        else:
            print(
                f"not find cache for top_genes={top_genes_m2}, load from raw data..."
            )
            X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m2 = (
                self.load_data_from_raw_m2(
                    sample_data_size=sample_data_size, top_genes_m2=top_genes_m2
                )
            )
            if self.use_cache:
                joblib.dump(
                    (X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m2), cache_path
                )
                print(f"✅ data cache to {cache_path} (with target genes data)")

            # debug output: confirm the dimension of data loaded from raw data
            print(f"🔍 loaded data shape: {X_pca.shape}")
            print(f"🔍 expected features (top_genes): {top_genes_m2}")
            print(f"🔍 M2 target genes data: {list(target_genes_expr_m2.keys())}")

            return X_pca, np.asarray(X_gene), LABEL, highly_variable_gene_names, target_genes_expr_m2

    def load_data_from_raw_m1(self, sample_data_size=60000, top_genes_m1=200, m1_gene_missing_rate_threshold=0.8):

        # adata_raw = sc.read_h5ad("/zangzelin/data/huada/Y01804C1_SquidpySpatialObj.h5ad")
        adata_raw = sc.read_h5ad("/zangzelin/data/huada/02.result/Y01804EC_QCed/Y01804EC_qced.h5ad")
        # import pdb; pdb.set_trace()
        print(f"adata_raw shape: {adata_raw.shape}")
        adata_original = anndata.AnnData(
            X=adata_raw.layers["counts"].copy(),
            # X=adata_raw.X.copy(),
            obs=adata_raw.obs.copy(),
            var=adata_raw.var.copy(),
        )
        adata = adata_original.copy()  # 创建副本用于处理
        # del adata.obsm['X_pca']
        # import pdb; pdb.set_trace()
        print(f"adata shape: {adata.shape}")

        # conts = adata.X.sum(axis=1)
        # mask_counts = (conts < 750) & (conts > 400)
        # print(f"mask_counts shape: {mask_counts.shape}")
        # adata = adata[mask_counts, :].copy()

        print(f"adata shape: {adata.shape}")

        # 检查样本大小是否超过数据集大小
        if sample_data_size > adata.shape[0]:
            sample_data_size = adata.shape[0]

        print(f"sample_data_size_out shape: {sample_data_size}")

        conts = adata.X.sum(axis=1)

        plt.figure(figsize=(10, 6))
        plt.hist(conts, bins=600, edgecolor="black")
        # 设定横坐标范围，比如 99% 分位数以内
        # plt.xlim(0, np.percentile(conts, 99))
        plt.title("conts_Y_EC")
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.savefig("conts_Y_EC.png")

        # 两步筛选：第一步选择缺失率最低的60%基因，第二步进行高变基因筛选
        print("Two-step gene selection:")
        print("   step 1: selecting genes with lowest missing rates (top 60% genes)...")
        
        # 第一步：计算每个基因的缺失率
        if hasattr(adata.X, 'toarray'):
            # 稀疏矩阵
            gene_missing_rates = 1 - np.array(adata.X.astype(bool).sum(axis=0)).flatten() / adata.shape[0]
        else:
            # 密集矩阵
            gene_missing_rates = np.sum(adata.X == 0, axis=0) / adata.shape[0]
        
        # 选择缺失率最低的60%基因  
        gene_missing_rate_percentile = self.m1_gene_missing_rate_threshold  # 现在表示保留的基因比例
        n_genes_to_keep = int(adata.shape[1] * gene_missing_rate_percentile)
        
        # 按缺失率排序，选择缺失率最低的基因
        sorted_gene_indices = np.argsort(gene_missing_rates)  # 从低到高排序
        selected_gene_indices = sorted_gene_indices[:n_genes_to_keep]  # 取前60%
        
        # 创建基因选择掩码
        valid_genes_mask = np.zeros(adata.shape[1], dtype=bool)
        valid_genes_mask[selected_gene_indices] = True
        
        print(f"   original genes: {adata.shape[1]:,}")
        print(f"   genes to keep (top {gene_missing_rate_percentile*100:.0f}%): {n_genes_to_keep:,}")
        print(f"   missing rate range of selected genes: {gene_missing_rates[selected_gene_indices].min():.3f} - {gene_missing_rates[selected_gene_indices].max():.3f}")
        
        # 在基因筛选之前，查找所有目标基因索引
        print("find target genes index in M1 full data...")
        target_genes_info_m1 = {}  # 存储目标基因信息 {gene_name: {'idx': idx, 'var_name': var_name}}
        index_genes_info_m1 = {}   # 存储 index 基因信息 {gene_name: {'idx': idx, 'var_name': var_name}}
        
        for plot_gene in self.plot_genes:
            found = False
            for i, gene_name in enumerate(adata.var_names):
                if plot_gene.upper() in str(gene_name).upper():
                    target_genes_info_m1[plot_gene] = {'idx': i, 'var_name': gene_name}
                    print(f"✅ find {plot_gene} in M1 full data: index {i}, gene name: {gene_name}")
                    found = True
                    break
            if not found:
                raise ValueError(f"❌ not find {plot_gene} in M1 full data!")
        
        print(f"✅ M1 data find all {len(target_genes_info_m1)} target genes")
        
        # 额外：查找并记录 index_genes 在完整数据中的索引（M1）
        if self.index_genes is not None:
            print("find index genes index in M1 full data...")
            for idx_gene in self.index_genes:
                found = False
                for i, gene_name in enumerate(adata.var_names):
                    if idx_gene.upper() in str(gene_name).upper():
                        index_genes_info_m1[idx_gene] = {'idx': i, 'var_name': gene_name}
                        print(f"✅ find {idx_gene} in M1 full data: index {i}, gene name: {gene_name}")
                        found = True
                        break
                if not found:
                    raise ValueError(f"❌ not find {idx_gene} in M1 full data!")
        
        # 强行保留所有目标基因：如果不在选择的基因中，添加它们
        print("check and force to keep target genes in missing rate filtering result...")
        target_genes_forced_m1 = []
        
        for plot_gene in self.plot_genes:
            target_idx = target_genes_info_m1[plot_gene]['idx']
            if not valid_genes_mask[target_idx]:
                print(f"⚠️ {plot_gene} gene not in missing rate filtering result, force to add")
                valid_genes_mask[target_idx] = True
                target_genes_forced_m1.append(plot_gene)
        
        # 额外：强行保留所有 index_genes（缺失率筛选后）
        index_genes_forced_m1 = []
        if self.index_genes is not None and len(self.index_genes) > 0:
            print("check and force to keep index genes in missing rate filtering result...")
            for idx_gene in self.index_genes:
                target_idx = index_genes_info_m1[idx_gene]['idx']
                if not valid_genes_mask[target_idx]:
                    print(f"⚠️ {idx_gene} gene not in missing rate filtering result, force to add")
                    valid_genes_mask[target_idx] = True
                    index_genes_forced_m1.append(idx_gene)
        
        if target_genes_forced_m1:
            print(f"force to add target genes: {target_genes_forced_m1}")
            print(f"updated genes to keep: {np.sum(valid_genes_mask):,}")
        if self.index_genes is not None and index_genes_forced_m1:
            print(f"force to add index genes: {index_genes_forced_m1}")
            print(f"updated genes to keep: {np.sum(valid_genes_mask):,}")
        
        # 应用基因筛选
        adata = adata[:, valid_genes_mask]
        print(f"   after missing rate filtering: {adata.shape}")
        
        # 第二步：在剩余基因中进行高变基因筛选
        # print(f"   step 2: selecting top {top_genes_m1} highly variable genes from remaining genes...")
        sc.pp.highly_variable_genes(adata, n_top_genes=min(top_genes_m1, adata.shape[1]), flavor="seurat_v3")
        
        # 强行保留所有目标基因：确保它们在高变基因筛选后也被保留
        print("check and force to keep target genes in highly variable genes list...")
        target_genes_forced_hvg = []
        
        for plot_gene in self.plot_genes:
            target_var_name = target_genes_info_m1[plot_gene]['var_name']
            target_idx_after_filter = None
            
            # 在筛选后的数据中查找该目标基因
            for i, gene_name in enumerate(adata.var_names):
                if str(gene_name) == str(target_var_name):
                    target_idx_after_filter = i
                    break
            
            if target_idx_after_filter is not None and not adata.var.highly_variable[target_idx_after_filter]:
                print(f"⚠️ {plot_gene} gene not in highly variable genes list, force to add")
                adata.var.highly_variable[target_idx_after_filter] = True
                target_genes_forced_hvg.append(plot_gene)
        
        # 额外：强行保留所有 index_genes 到高变基因列表
        index_genes_forced_hvg = []
        if self.index_genes is not None and len(self.index_genes) > 0:
            print("check and force to keep index genes in highly variable genes list...")
            for idx_gene in self.index_genes:
                target_var_name = index_genes_info_m1[idx_gene]['var_name']
                target_idx_after_filter = None
                for i, gene_name in enumerate(adata.var_names):
                    if str(gene_name) == str(target_var_name):
                        target_idx_after_filter = i
                        break
                if target_idx_after_filter is not None and not adata.var.highly_variable[target_idx_after_filter]:
                    print(f"⚠️ {idx_gene} gene not in highly variable genes list, force to add")
                    adata.var.highly_variable[target_idx_after_filter] = True
                    index_genes_forced_hvg.append(idx_gene)
        
        if target_genes_forced_hvg:
            print(f"force to add target genes to highly variable genes list: {target_genes_forced_hvg}")
            print(f"updated highly variable genes number: {np.sum(adata.var.highly_variable):,}")
        if self.index_genes is not None and index_genes_forced_hvg:
            print(f"force to add index genes to highly variable genes list: {index_genes_forced_hvg}")
            print(f"updated highly variable genes number: {np.sum(adata.var.highly_variable):,}")
        
        adata = adata[:, adata.var.highly_variable]
        # print(f"   after HVG selection: {adata.shape}")
        print(f"final selected genes: {adata.shape[1]}")
        
        # 验证所有目标基因确实被保留
        print("check and force to keep target genes in final gene set...")
        preserved_target_genes_m1 = {}
        
        for plot_gene in self.plot_genes:
            preserved = False
            for gene_name in adata.var_names:
                if plot_gene.upper() in str(gene_name).upper():
                    preserved = True
                    preserved_target_genes_m1[plot_gene] = gene_name
                    print(f"✅ {plot_gene} gene keep in final M1 gene set: {gene_name}")
                    break
            if not preserved:
                raise ValueError(f"❌ {plot_gene} gene not keep in final M1 gene set!")
        
        print(f"🎉 all {len(preserved_target_genes_m1)} target genes keep in final M1 gene set!")
        
        # 额外：验证所有 index_genes 确实被保留
        if self.index_genes is not None and len(self.index_genes) > 0:
            print("check and force to keep index genes in final gene set...")
            preserved_index_genes_m1 = {}
            for idx_gene in self.index_genes:
                preserved = False
                for gene_name in adata.var_names:
                    if idx_gene.upper() in str(gene_name).upper():
                        preserved = True
                        preserved_index_genes_m1[idx_gene] = gene_name
                        print(f"✅ {idx_gene} gene keep in final M1 gene set: {gene_name}")
                        break
                if not preserved:
                    raise ValueError(f"❌ {idx_gene} gene not keep in final M1 gene set!")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver="arpack")

        highly_variable_gene_names = adata.var_names[adata.var.highly_variable]

        # leiden
        # sc.pp.neighbors(adata, n_neighbors=10, n_pcs=10)
        # sc.tl.leiden(adata, resolution=0.5)

        # cell_types = adata.obs["leiden"]
        # unique_cell_types = sorted(cell_types.unique())
        # cell_type_to_num = {
        #     cell_type: i for i, cell_type in enumerate(unique_cell_types)
        # }

        rng = np.random.default_rng(seed=42)
        down_sample_index_data = rng.choice(
            adata.shape[0], sample_data_size, replace=False
        )
        print(f"down_sample_index_data shape: {down_sample_index_data.shape}")
        # cell_types_sampled = adata[down_sample_index_data].obs["leiden"]
        # LABEL = np.array(
        #     [cell_type_to_num[ct] for ct in cell_types_sampled], dtype=np.int32
        # )
        LABEL = conts[down_sample_index_data] # np.log1p(1+)
        # import pdb; pdb.set_trace()

        X_pca = np.asarray(adata.obsm["X_pca"])[down_sample_index_data]
        print(f"X_m1_pca_out shape: {X_pca.shape}")
        X_gene = np.asarray(adata[down_sample_index_data, :].X)
        # print(f"X_gene shape: {X_gene.shape}")
        assert X_gene.shape[1] == len(highly_variable_gene_names)

        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data

        # 从原始数据中提取所有目标基因表达量并进行与高变基因相同的预处理
        print("extract and normalize target genes expression from M1 full data...")
        target_genes_expr_m1 = {}
        
        for plot_gene in self.plot_genes:
            target_idx = target_genes_info_m1[plot_gene]['idx']
            # 处理不同类型的矩阵格式
            target_matrix = adata_original[down_sample_index_data, target_idx].X
            if hasattr(target_matrix, 'toarray'):
                # 稀疏矩阵
                target_expr = np.asarray(target_matrix.toarray()).flatten()
            else:
                # 密集矩阵或ArrayView
                target_expr = np.asarray(target_matrix).flatten()
            target_genes_expr_m1[plot_gene] = target_expr
            print(f"   {plot_gene} expression extract done: {target_expr.shape}")
        
        # 返回所有目标基因表达量字典
        return X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m1

    def load_data_m1(self, data_path, sample_data_size=60000, top_genes_m1=200):

        print(
            f"Loading M1 data from {data_path} with sample_data_size={sample_data_size}..."
        )
        length = len(self.index_genes)
        cache_path = f"m1_huada_Y_EC_{sample_data_size}_cache_top{top_genes_m1}_missing{self.m1_gene_missing_rate_threshold}_IndexGenes_len{length}.pkl"

        if os.path.exists(cache_path):
            print(f"Loading data from cache for top_genes={top_genes_m1}...")
            try:
                # 尝试加载包含目标基因的新格式缓存
                X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m1 = joblib.load(cache_path)
                print("✅ successfully load M1 cache with target genes data")
            except (ValueError, IndexError):
                # 如果是旧格式缓存，回退到重新生成
                print("⚠️ M1 cache format mismatch, regenerate cache with target genes data...")
                return self.load_data_from_raw_m1(sample_data_size=sample_data_size, top_genes_m1=top_genes_m1, m1_gene_missing_rate_threshold=self.m1_gene_missing_rate_threshold)

            # debug output: confirm the dimension of data loaded from cache
            print(f"🔍 cached M1 data shape: {X_gene.shape}")
            print(f"🔍 expected features (top_genes): {top_genes_m1}")
            print(f"🔍 M1 target genes data: {list(target_genes_expr_m1.keys())}")
            return X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m1
        else:
            print(
                f"not find cache for top_genes={top_genes_m1}, load from raw data..."
            )
            X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m1 = (
                self.load_data_from_raw_m1(
                    sample_data_size=sample_data_size, top_genes_m1=top_genes_m1, m1_gene_missing_rate_threshold=self.m1_gene_missing_rate_threshold
                )
            )
            if self.use_cache:
                joblib.dump(
                    (X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m1), cache_path
                )
                print(f"✅ M1 data cache to {cache_path} (with target genes data)")

            # debug output: confirm the dimension of data loaded from raw data
            print(f"🔍 loaded M1 data shape: {X_pca.shape}")
            print(f"🔍 expected features (top_genes): {top_genes_m1}")
            print(f"🔍 M1 target genes data: {list(target_genes_expr_m1.keys())}")

            return X_pca, X_gene, LABEL, highly_variable_gene_names, target_genes_expr_m1

    def cal_near_index(self, data_m1, label_m1=None, k=10, uselabel=False, pca_dim=100, str_info='m1'):
        length = len(self.index_genes)
        filename = "save_near_index/data_EC_name{}K{}uselabel{}pcadim{}length{}.pkl".format(
            self.__class__.__name__ + str(data_m1.shape)+str_info, k, uselabel, pca_dim, length
        )
        os.makedirs("save_near_index", exist_ok=True)

        if not os.path.exists(filename):
            print("save data to ", filename)
            X_rshaped = data_m1.reshape((data_m1.shape[0], -1))
            if pca_dim < X_rshaped.shape[1]:
                X_rshaped = PCA(n_components=pca_dim).fit_transform(X_rshaped)
            if not uselabel:
                index = NNDescent(X_rshaped, n_jobs=-1)
                neighbors_index, neighbors_dist = index.query(X_rshaped, k=k + 1)
                neighbors_index = neighbors_index[:, 1:]
            else:
                dis = pairwise_distances(X_rshaped)
                M = np.repeat(label_m1.reshape(1, -1), X_rshaped.shape[0], axis=0)
                dis[(M - M.T) != 0] = dis.max() + 1
                neighbors_index = dis.argsort(axis=1)[:, 1 : k + 1]
            joblib.dump(value=neighbors_index, filename=filename)

        else:
            print("load data from ", filename)
            neighbors_index = joblib.load(filename)
        return neighbors_index


        

    def setup(self, stage: str):

        data_m1, X_gene_m1, label_m1, gene_names_m1, target_genes_expr_m1 = self.load_data_m1(
            self.data_path,
            sample_data_size=self.sample_data_size_m1,
            top_genes_m1=self.top_genes_m1,
        )

        # # 如果实际 PCA 维度大于设定的 pca_dim，则直接截取前 pca_dim 维，保持与模型一致
        # if data_m1.shape[1] > self.pca_dim:
        #     data_m1 = data_m1[:, : self.pca_dim]

        self.data_m1 = data_m1
        self.label_m1 = label_m1

        data_m2, X_gene_m2, label_m2, gene_names_m2, target_genes_expr_m2 = self.load_data_m2(
            self.data_path,
            sample_data_size=self.sample_data_size_m2,
            top_genes_m2=self.top_genes_m2,
        )

        # # 同样保证 data_m2 维度符合 pca_dim
        # if data_m2.shape[1] > self.pca_dim:
        #     data_m2 = data_m2[:, : self.pca_dim]
        self.data_m2 = data_m2
        self.label_m2 = label_m2
        # self.Types = Types

        overlapping_genes = list(set(gene_names_m1) & set(gene_names_m2))
        # overlapping_genes_mask_m1 = np.isin(gene_names_m1, overlapping_genes)
        # overlapping_genes_mask_m2 = np.isin(gene_names_m2, overlapping_genes)

        # index_genes = ['MALAT1', 'TMSB4X', 'S100A8', 'HBA2']
        # ['MALAT1', 'TMSB4X', 'S100A8', 'HBA2']
        # ['MALAT1', 'TMSB4X', 'S100A8', 'HBA2','HBB', 'SPI1', 'IGKC', 'TRANK1', 'HSPD1']
        # ['MALAT1', 'TMSB4X', 'S100A8', 'HBA2','HBB', 'SPI1', 'IGKC', 'TRANK1', 'HSPD1','MAL', 'WDR43', 'HLA-DQA1', 'DECR1','CD28','ZNF326','TLR2','TRG-AS1','RPS26','SCARNA9','RNF20']
        overlapping_genes_zl = self.index_genes
        
        # 找到目标基因在基因名列表中的索引
        overlapping_genes_mask_zl_m1 = np.isin(gene_names_m1, overlapping_genes_zl)
        overlapping_genes_mask_zl_m2 = np.isin(gene_names_m2, overlapping_genes_zl)
        
        # 检查是否所有目标基因都存在
        # 确保gene_names是numpy数组或pandas Index，然后使用布尔索引
        if hasattr(gene_names_m1, 'values'):
            found_genes_m1 = gene_names_m1.values[overlapping_genes_mask_zl_m1]
        else:
            found_genes_m1 = np.array(gene_names_m1)[overlapping_genes_mask_zl_m1]
            
        if hasattr(gene_names_m2, 'values'):
            found_genes_m2 = gene_names_m2.values[overlapping_genes_mask_zl_m2]
        else:
            found_genes_m2 = np.array(gene_names_m2)[overlapping_genes_mask_zl_m2]
        
        print(f"Found genes in M1: {found_genes_m1}")
        print(f"Found genes in M2: {found_genes_m2}")
        
        # 使用布尔掩码进行索引
        X_gene_m1 = X_gene_m1[:, overlapping_genes_mask_zl_m1]
        X_gene_m2 = X_gene_m2[:, overlapping_genes_mask_zl_m2]

        # 在计算 cost_matrix 之前，按共同基因名取交集并对齐列顺序，防止维度不一致
        selected_names_m1 = list(found_genes_m1)
        selected_names_m2 = list(found_genes_m2)
        common_genes = sorted(list(set(selected_names_m1) & set(selected_names_m2)))
        if len(common_genes) == 0:
            raise ValueError("No common index genes found between M1 and M2 after filtering.")

        # 生成在各自矩阵中的列索引，并按照共同基因相同顺序对齐
        name_to_pos_m1 = {g: i for i, g in enumerate(selected_names_m1)}
        name_to_pos_m2 = {g: i for i, g in enumerate(selected_names_m2)}
        cols_m1 = [name_to_pos_m1[g] for g in common_genes]
        cols_m2 = [name_to_pos_m2[g] for g in common_genes]
        X_gene_m1 = X_gene_m1[:, cols_m1]
        X_gene_m2 = X_gene_m2[:, cols_m2]
        print(f"Aligned common genes ({len(common_genes)}): {common_genes}")
        print(f"Post-align shapes -> M1: {X_gene_m1.shape}, M2: {X_gene_m2.shape}")
        
        # kmeans clustering
        kmeans_m1 = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
        kmeans_m1.fit(X_gene_m1)
        kmeans_m2 = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
        kmeans_m2.fit(X_gene_m2)
        
        cluster_centers_m1 = kmeans_m1.cluster_centers_
        cluster_centers_m2 = kmeans_m2.cluster_centers_
        self.cluster_pred_m1 = kmeans_m1.labels_
        self.cluster_pred_m2 = kmeans_m2.labels_
        # import pdb; pdb.set_trace()
        cost_matrix = np.linalg.norm(cluster_centers_m1[:, np.newaxis] - cluster_centers_m2, axis=2)  # shape: [n_cluster, n_cluster]
        top3_mapping = {}
        for i in range(cost_matrix.shape[0]):
            top3_indices = np.argsort(cost_matrix[i])[:self.top_k]  # 找到 m2 中与第 i 个 m1 cluster 最相近的 top-k
            top3_mapping[i] = top3_indices.tolist()
        # matching clusters and get mapping
        # cost_matrix = np.linalg.norm(cluster_centers_m1[:, np.newaxis] - cluster_centers_m2, axis=2)
        # row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # create mapping from M1 to M2 clusters
        # cluster_mapping = {i: col_ind[i] for i in range(len(row_ind))}
        # cluster_mapping_matrix = np.zeros((self.n_cluster, self.n_cluster), dtype=int)
        # for i, j in cluster_mapping.items():
        #     cluster_mapping_matrix[i, j] = 1
        
        cluster_mapping_matrix = np.zeros((self.n_cluster, self.n_cluster), dtype=int)
        for i, top_indices in top3_mapping.items():
            for j in top_indices:
                cluster_mapping_matrix[i, j] = 1  

        # 基于 index_genes 的补充映射（与 top_k 结果 OR 合并）
        try:
            has_index_genes = hasattr(self, 'index_genes') and self.index_genes is not None and len(self.index_genes) > 0
        except Exception:
            has_index_genes = False

        if has_index_genes:
            # 这里 X_gene_m1 与 X_gene_m2 的列已按 common_genes 对齐且顺序一致
            # 因此直接在 common_genes 上与 index_genes 取交集并用整数索引切列，避免布尔掩码维度不匹配
            common_idx_genes = sorted(list(set(common_genes) & set(self.index_genes)))

            if len(common_idx_genes) > 0:
                name_to_pos_common = {g: i for i, g in enumerate(common_genes)}
                cols = [name_to_pos_common[g] for g in common_idx_genes]
                X_m1_idx = X_gene_m1[:, cols]
                X_m2_idx = X_gene_m2[:, cols]

                kmeans_m1_idx = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
                kmeans_m1_idx.fit(X_m1_idx)
                kmeans_m2_idx = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
                kmeans_m2_idx.fit(X_m2_idx)

                centers_m1_idx = kmeans_m1_idx.cluster_centers_
                centers_m2_idx = kmeans_m2_idx.cluster_centers_
                cost_idx = np.linalg.norm(centers_m1_idx[:, np.newaxis] - centers_m2_idx, axis=2)

                top_k_idx = self.top_k
                for i in range(cost_idx.shape[0]):
                    top_indices_idx = np.argsort(cost_idx[i])[:top_k_idx]
                    for j in top_indices_idx:
                        cluster_mapping_matrix[i, j] = 1
           
        self.cluster_mapping_matrix_m1_to_m2 = cluster_mapping_matrix
        print(f"Overlapping genes: {len(overlapping_genes)}")

        length = len(self.index_genes)
        neighbors_index_m1 = self.cal_near_index(
            data_m1=X_gene_m1,  
            k=self.K,
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
            str_info='m1_genes_len{}'.format(length)  # 更新文件名标识
        )
        
        neighbors_index_m2 = self.cal_near_index(
            data_m1=X_gene_m2,  
            k=self.K,
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
            str_info='m2_genes_len{}'.format(length),  # 更新文件名标识
        )

        # 保存基因名称信息和所有目标基因数据，用于可视化和分析
        self.gene_names_m1 = gene_names_m1
        self.gene_names_m2 = gene_names_m2
        self.overlapping_genes = overlapping_genes
        self.target_genes_expr_m1 = target_genes_expr_m1
        self.target_genes_expr_m2 = target_genes_expr_m2
        
        self.dataset = DataSetM1M2(
            data_m1=self.data_m1,
            label_m1=self.label_m1,
            neighbors_index_m1=neighbors_index_m1,
            data_m2=self.data_m2,
            label_m2=self.label_m2,
            neighbors_index_m2=neighbors_index_m2,
            cluster_mapping_matrix_m1_to_m2=self.cluster_mapping_matrix_m1_to_m2,
            cluster_pred_m1=self.cluster_pred_m1,
            cluster_pred_m2=self.cluster_pred_m2,
            n_f_per_cluster=self.n_f_per_cluster,
            sample_data_size_m1=self.sample_data_size_m1,
            sample_data_size_m2=self.sample_data_size_m2,
            target_genes_expr_m1=target_genes_expr_m1,  # 传递预提取的所有目标基因数据
            target_genes_expr_m2=target_genes_expr_m2,  # 传递预提取的所有目标基因数据
        )

    def train_dataloader(self):
        return DataLoader(
            self.dataset,
            drop_last=True,
            shuffle=True,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self):

        val1 = DataLoader(
            self.dataset,
            drop_last=True,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

        return val1

    def test_dataloader(self):
        return DataLoader(
            self.dataset,
            drop_last=True,
            batch_size=min(self.batch_size, self.dataset.data.shape[0]),
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )