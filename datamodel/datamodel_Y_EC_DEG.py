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
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
import tqdm
import pickle

class DataSetM1M2(data.Dataset):
    def __init__(self, 
                 data_m1, label_m1, neighbors_index_m1,
                 data_m2=None, label_m2=None, neighbors_index_m2=None,
                 cluster_mapping_matrix_m1_to_m2=None,
                 cluster_pred_m1=None, cluster_pred_m2=None,
                 n_f_per_cluster=None,
                 sample_data_size_m1=None, sample_data_size_m2=None):
        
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
        
        print("✅ DataSetM1M2初始化完成")
        
        # Precompute M1→M2 index mapping for efficiency
        self.data_m1_to_m2_map = self._precompute_m1_to_m2_map()

    def __len__(self):
        return len(self.data_m1)
    

        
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

        # Modality 2
        index_m2 = self.map_data_m1_to_m2(index)
        data_input_item_m2 = self.data_m2[index_m2]
        label_m2 = self.label_m2[index_m2]
        data_input_item_m2, data_input_aug_m2 = self.augment_m2(data_input_item_m2, index_m2)

        return {
            "data_input_item": data_input_item,
            "data_input_aug": data_input_aug,
            "label": label,
            "index": index,
            "data_input_item_m2": data_input_item_m2,
            "data_input_aug_m2": data_input_aug_m2,
            "label_m2": label_m2,
            "index_m2": index_m2,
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
        # self.unique_cell_types = unique_cell_types
        super().__init__()

    def load_data_from_raw_m2(self, sample_data_size=60000, top_genes_m2=500):

        # 加载原始完整数据
        adata_original = sc.read_h5ad("/zangzelin/data/NatualCohort_All_FinalAnnotation_Counts_1000kcells_36326genes.h5ad")
        adata = adata_original.copy()  # 创建副本用于处理



        # 数据预处理
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        
        # 检查并处理NaN值（在PCA之前）- M2数据
        print("🔍 检查M2数据中的NaN值...")
        if hasattr(adata.X, 'toarray'):
            # 稀疏矩阵
            nan_mask = np.isnan(adata.X.toarray())
        else:
            # 密集矩阵
            nan_mask = np.isnan(adata.X)
        
        if np.any(nan_mask):
            print(f"⚠️ M2数据发现 {np.sum(nan_mask)} 个NaN值")
            
            # 统计每个细胞和每个基因的NaN数量
            cell_nan_counts = np.sum(nan_mask, axis=1)
            gene_nan_counts = np.sum(nan_mask, axis=0)
            
            print(f"   M2含NaN的细胞数量: {np.sum(cell_nan_counts > 0)}/{adata.shape[0]}")
            print(f"   M2含NaN的基因数量: {np.sum(gene_nan_counts > 0)}/{adata.shape[1]}")
            
            # 策略1：删除含有过多NaN的细胞（超过10%基因为NaN）
            cell_nan_rate = cell_nan_counts / adata.shape[1]
            valid_cells = cell_nan_rate < 0.1
            if np.sum(~valid_cells) > 0:
                print(f"   删除 {np.sum(~valid_cells)} 个含过多NaN的M2细胞（NaN率>10%）")
                adata = adata[valid_cells, :]
                
                # 重新计算NaN掩码
                if hasattr(adata.X, 'toarray'):
                    nan_mask = np.isnan(adata.X.toarray())
                else:
                    nan_mask = np.isnan(adata.X)
            
            # 策略2：对剩余的NaN值用0填充
            if np.any(nan_mask):
                print(f"   用0填充M2剩余的 {np.sum(nan_mask)} 个NaN值")
                if hasattr(adata.X, 'toarray'):
                    # 稀疏矩阵转换为密集矩阵处理
                    X_dense = adata.X.toarray()
                    X_dense[nan_mask] = 0
                    adata.X = X_dense
                else:
                    # 密集矩阵直接处理
                    adata.X[nan_mask] = 0
        else:
            print("✅ M2数据中无NaN值，可以安全进行PCA")
        
        # 计算PCA用于聚类
        sc.tl.pca(adata, svd_solver="arpack", n_comps=min(50, adata.shape[1]))
        
        # 计算邻居图和聚类
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=20)
        sc.tl.leiden(adata, resolution=0.5)
        
        print(f"M2 Clustering 聚类结果: {len(adata.obs['leiden'].unique())} 个聚类")
        
        # 计算差异表达基因
        print("🔬 计算M2差异表达基因...")
        sc.tl.rank_genes_groups(adata, 'leiden', method='wilcoxon', key_added='wilcoxon')
        
        # 获取所有差异表达基因
        deg_genes = []
        for cluster in adata.obs['leiden'].unique():
            # 获取每个聚类的top差异表达基因
            cluster_degs = sc.get.rank_genes_groups_df(adata, group=cluster, key='wilcoxon')
            # 选择p值显著且log2FC > 0.5的基因
            significant_degs = cluster_degs[(cluster_degs['pvals_adj'] < 0.05) & (cluster_degs['logfoldchanges'] > 0.5)]
            deg_genes.extend(significant_degs['names'].tolist())
        
        # 去重并限制数量
        deg_genes = list(set(deg_genes))
        if len(deg_genes) > top_genes_m2:
            # 如果差异表达基因太多，选择最显著的top_genes_m2个
            all_degs_df = sc.get.rank_genes_groups_df(adata, key='wilcoxon')
            all_degs_df = all_degs_df[all_degs_df['pvals_adj'] < 0.05]
            all_degs_df = all_degs_df.sort_values('scores', ascending=False)
            deg_genes = all_degs_df['names'].head(top_genes_m2).tolist()
        
        print(f"✅ M2差异表达基因数量: {len(deg_genes)}")
        
        # 检查是否有足够的差异表达基因
        if len(deg_genes) == 0:
            print("⚠️ 未找到显著的差异表达基因，降低阈值重试...")
            # 降低阈值重试
            for cluster in adata.obs['leiden'].unique():
                cluster_degs = sc.get.rank_genes_groups_df(adata, group=cluster, key='wilcoxon')
                # 放宽条件：只要p值 < 0.1
                relaxed_degs = cluster_degs[cluster_degs['pvals_adj'] < 0.1]
                deg_genes.extend(relaxed_degs['names'].head(20).tolist())  # 每个聚类取前20个
            
            deg_genes = list(set(deg_genes))[:top_genes_m2]
            print(f"✅ 使用放宽条件后的M2差异表达基因数量: {len(deg_genes)}")
            
        # 如果仍然没有基因，使用高表达的基因作为fallback
        if len(deg_genes) == 0:
            print("⚠️ 仍未找到差异表达基因，使用高表达基因作为fallback...")
            mean_expression = np.array(adata.X.mean(axis=0)).flatten()
            top_expressed_indices = np.argsort(mean_expression)[-top_genes_m2:]
            deg_genes = adata.var_names[top_expressed_indices].tolist()
            print(f"✅ Fallback基因数量: {len(deg_genes)}")
        
        # 过滤基因
        adata = adata[:, deg_genes]
        
        # 重新标准化
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        
        # 检查并处理NaN值（在M2重新标准化后）
        print("🔍 检查M2重新标准化后的NaN值...")
        if hasattr(adata.X, 'toarray'):
            nan_mask = np.isnan(adata.X.toarray())
        else:
            nan_mask = np.isnan(adata.X)
        
        if np.any(nan_mask):
            print(f"⚠️ M2重新标准化后发现 {np.sum(nan_mask)} 个NaN值，用0填充")
            if hasattr(adata.X, 'toarray'):
                X_dense = adata.X.toarray()
                X_dense[nan_mask] = 0
                adata.X = X_dense
            else:
                adata.X[nan_mask] = 0

        cell_types = adata.obs["final_annotation"]
        unique_cell_types = cell_types.unique()
        cell_type_to_num = {
            cell_type: i for i, cell_type in enumerate(unique_cell_types)
        }

        # 第二次采样：down_sample_index_data细胞作为最终训练数据
        down_sample_index_data = np.random.choice(
            adata.shape[0], sample_data_size, replace=False
        )

        # 生成对应的细胞类型标签
        cell_types_sampled = adata[down_sample_index_data].obs["final_annotation"]
        LABEL = np.array(
            [cell_type_to_num[ct] for ct in cell_types_sampled], dtype=np.int32
        )

        # 保存label到cell type的映射
        self.label_to_cell_type_m2 = {i: cell_type for cell_type, i in cell_type_to_num.items()}

        X_pca = np.asarray(adata.obsm["X_pca"])[down_sample_index_data]
        X_gene = adata[down_sample_index_data, :].X.todense()

        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data

        return X_pca, X_gene, LABEL, deg_genes

    def load_data_m2(self, data_path, sample_data_size=60000, top_genes_m2=500):
        print(
            f"Loading M2 bin20 data from {data_path} with sample_data_size={sample_data_size}..."
        )

        cache_path = f"huada_FinalAnnotation_{sample_data_size}_cache_top{top_genes_m2}_DEG.pkl"

        if os.path.exists(cache_path):
            print(f"Loading data from cache for top_genes={top_genes_m2}...")
            try:
                # 尝试加载DEG缓存
                X_pca, X_gene, LABEL, deg_genes = joblib.load(cache_path)
                print("✅ 成功加载DEG缓存")
            except (ValueError, IndexError):
                # 如果是旧格式缓存，回退到重新生成
                print("⚠️ 缓存格式不匹配，重新生成DEG缓存...")
                return self.load_data_from_raw_m2(sample_data_size=sample_data_size, top_genes_m2=top_genes_m2)

            # 从缓存加载时，需要重新建立label到cell type的映射
            # 这里需要重新加载原始数据来获取cell type信息
            _, _, _, _ = self.load_data_from_raw_m2(sample_data_size=sample_data_size, top_genes_m2=top_genes_m2)

            # debug output: confirm the dimension of data loaded from cache
            print(f"🔍 Cached data shape: {X_pca.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m2}")

            return X_pca, np.asarray(X_gene), LABEL, deg_genes
        else:
            print(
                f"Cache not found for top_genes={top_genes_m2}, loading from raw data..."
            )
            X_pca, X_gene, LABEL, deg_genes = (
                self.load_data_from_raw_m2(
                    sample_data_size=sample_data_size, top_genes_m2=top_genes_m2
                )
            )
            if self.use_cache:
                joblib.dump(
                    (X_pca, X_gene, LABEL, deg_genes), cache_path
                )
                print(f"✅ Data cached to {cache_path} (DEG)")

            # debug output: confirm the dimension of data loaded from raw data
            print(f"🔍 Loaded data shape: {X_pca.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m2}")

            return X_pca, np.asarray(X_gene), LABEL, deg_genes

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

        # 两步筛选：第一步选择缺失率最低的基因，第二步进行差异表达基因筛选
        print("Two-step gene selection:")
        print("   step 1: selecting genes with lowest missing rates...")
        
        # 第一步：计算每个基因的缺失率
        if hasattr(adata.X, 'toarray'):
            # 稀疏矩阵
            gene_missing_rates = 1 - np.array(adata.X.astype(bool).sum(axis=0)).flatten() / adata.shape[0]
        else:
            # 密集矩阵
            gene_missing_rates = np.sum(adata.X == 0, axis=0) / adata.shape[0]
        
        # 选择缺失率最低的基因  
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
        

        
        # 应用基因筛选
        adata = adata[:, valid_genes_mask]
        print(f"   after missing rate filtering: {adata.shape}")
        
        # 第二步：数据预处理和聚类
        print("   step 2: data preprocessing and clustering for DEG analysis...")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver="arpack", n_comps=min(50, adata.shape[1]))
        
        # 计算邻居图和聚类
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=20)
        sc.tl.leiden(adata, resolution=0.5)
        
        print(f"M1聚类结果: {len(adata.obs['leiden'].unique())} 个聚类")
        
        # 计算差异表达基因
        print("🔬 计算M1差异表达基因...")
        sc.tl.rank_genes_groups(adata, 'leiden', method='wilcoxon', key_added='wilcoxon')
        
        # 获取所有差异表达基因
        deg_genes = []
        for cluster in adata.obs['leiden'].unique():
            # 获取每个聚类的top差异表达基因
            cluster_degs = sc.get.rank_genes_groups_df(adata, group=cluster, key='wilcoxon')
            # 选择p值显著且log2FC > 0.5的基因
            significant_degs = cluster_degs[(cluster_degs['pvals_adj'] < 0.05) & (cluster_degs['logfoldchanges'] > 0.5)]
            deg_genes.extend(significant_degs['names'].tolist())
        
        # 去重并限制数量
        deg_genes = list(set(deg_genes))
        if len(deg_genes) > top_genes_m1:
            # 如果差异表达基因太多，选择最显著的top_genes_m1个
            all_degs_df = sc.get.rank_genes_groups_df(adata, key='wilcoxon')
            all_degs_df = all_degs_df[all_degs_df['pvals_adj'] < 0.05]
            all_degs_df = all_degs_df.sort_values('scores', ascending=False)
            deg_genes = all_degs_df['names'].head(top_genes_m1).tolist()
        
        print(f"✅ M1差异表达基因数量: {len(deg_genes)}")
        
        # 检查是否有足够的差异表达基因
        if len(deg_genes) == 0:
            print("⚠️ 未找到显著的差异表达基因，降低阈值重试...")
            # 降低阈值重试
            for cluster in adata.obs['leiden'].unique():
                cluster_degs = sc.get.rank_genes_groups_df(adata, group=cluster, key='wilcoxon')
                # 放宽条件：只要p值 < 0.1
                relaxed_degs = cluster_degs[cluster_degs['pvals_adj'] < 0.1]
                deg_genes.extend(relaxed_degs['names'].head(20).tolist())  # 每个聚类取前20个
            
            deg_genes = list(set(deg_genes))[:top_genes_m1]
            print(f"✅ 使用放宽条件后的M1差异表达基因数量: {len(deg_genes)}")
            
        # 如果仍然没有基因，使用高表达的基因作为fallback
        if len(deg_genes) == 0:
            print("⚠️ 仍未找到差异表达基因，使用高表达基因作为fallback...")
            mean_expression = np.array(adata.X.mean(axis=0)).flatten()
            top_expressed_indices = np.argsort(mean_expression)[-top_genes_m1:]
            deg_genes = adata.var_names[top_expressed_indices].tolist()
            print(f"✅ Fallback基因数量: {len(deg_genes)}")
        
        # 过滤基因
        adata = adata[:, deg_genes]
        
        # 重新标准化
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        
        # 检查并处理NaN值（在PCA之前）
        print("🔍 检查数据中的NaN值...")
        if hasattr(adata.X, 'toarray'):
            # 稀疏矩阵
            nan_mask = np.isnan(adata.X.toarray())
        else:
            # 密集矩阵
            nan_mask = np.isnan(adata.X)
        
        if np.any(nan_mask):
            print(f"⚠️ 发现 {np.sum(nan_mask)} 个NaN值")
            
            # 统计每个细胞和每个基因的NaN数量
            cell_nan_counts = np.sum(nan_mask, axis=1)
            gene_nan_counts = np.sum(nan_mask, axis=0)
            
            print(f"   含NaN的细胞数量: {np.sum(cell_nan_counts > 0)}/{adata.shape[0]}")
            print(f"   含NaN的基因数量: {np.sum(gene_nan_counts > 0)}/{adata.shape[1]}")
            
            # 策略1：删除含有过多NaN的细胞（超过10%基因为NaN）
            cell_nan_rate = cell_nan_counts / adata.shape[1]
            valid_cells = cell_nan_rate < 0.1
            if np.sum(~valid_cells) > 0:
                print(f"   删除 {np.sum(~valid_cells)} 个含过多NaN的细胞（NaN率>10%）")
                adata = adata[valid_cells, :]
                
                # 重新计算NaN掩码
                if hasattr(adata.X, 'toarray'):
                    nan_mask = np.isnan(adata.X.toarray())
                else:
                    nan_mask = np.isnan(adata.X)
            
            # 策略2：对剩余的NaN值用0填充
            if np.any(nan_mask):
                print(f"   用0填充剩余的 {np.sum(nan_mask)} 个NaN值")
                if hasattr(adata.X, 'toarray'):
                    # 稀疏矩阵转换为密集矩阵处理
                    X_dense = adata.X.toarray()
                    X_dense[nan_mask] = 0
                    adata.X = X_dense
                else:
                    # 密集矩阵直接处理
                    adata.X[nan_mask] = 0
        else:
            print("✅ 数据中无NaN值，可以安全进行PCA")
        
        sc.tl.pca(adata, svd_solver="arpack", n_comps=min(self.pca_dim, adata.shape[1]))

        rng = np.random.default_rng(seed=42)
        down_sample_index_data = rng.choice(
            adata.shape[0], sample_data_size, replace=False
        )
        print(f"down_sample_index_data shape: {down_sample_index_data.shape}")
        
        LABEL = conts[down_sample_index_data] # np.log1p(1+)
        # import pdb; pdb.set_trace()

        X_pca = np.asarray(adata.obsm["X_pca"])[down_sample_index_data]
        print(f"X_m1_pca_out shape: {X_pca.shape}")
        X_gene = np.asarray(adata[down_sample_index_data, :].X)
        # print(f"X_gene shape: {X_gene.shape}")
        assert X_gene.shape[1] == len(deg_genes)

        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data

        return X_pca, X_gene, LABEL, deg_genes

    def load_data_m1(self, data_path, sample_data_size=60000, top_genes_m1=200):

        print(
            f"Loading M1 data from {data_path} with sample_data_size={sample_data_size}..."
        )
        cache_path = f"m1_huada_Y_EC_{sample_data_size}_cache_top{top_genes_m1}_missing{self.m1_gene_missing_rate_threshold}_DEG.pkl"

        if os.path.exists(cache_path):
            print(f"Loading data from cache for top_genes={top_genes_m1}...")
            try:
                # 尝试加载DEG缓存
                X_pca, X_gene, LABEL, deg_genes = joblib.load(cache_path)
                print("✅ 成功加载M1缓存 (DEG)")
            except (ValueError, IndexError):
                # 如果是旧格式缓存，回退到重新生成
                print("⚠️ M1缓存格式不匹配，重新生成DEG缓存...")
                return self.load_data_from_raw_m1(sample_data_size=sample_data_size, top_genes_m1=top_genes_m1, m1_gene_missing_rate_threshold=self.m1_gene_missing_rate_threshold)

            # debug output: confirm the dimension of data loaded from cache
            print(f"🔍 Cached M1 data shape: {X_gene.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m1}")
            return X_pca, X_gene, LABEL, deg_genes
        else:
            print(
                f"Cache not found for top_genes={top_genes_m1}, loading from raw data..."
            )
            X_pca, X_gene, LABEL, deg_genes = (
                self.load_data_from_raw_m1(
                    sample_data_size=sample_data_size, top_genes_m1=top_genes_m1, m1_gene_missing_rate_threshold=self.m1_gene_missing_rate_threshold
                )
            )
            if self.use_cache:
                joblib.dump(
                    (X_pca, X_gene, LABEL, deg_genes), cache_path
                )
                print(f"✅ M1数据已缓存到 {cache_path} (DEG)")

            # debug output: confirm the dimension of data loaded from raw data
            print(f"🔍 Loaded M1 data shape: {X_pca.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m1}")

            return X_pca, X_gene, LABEL, deg_genes

    def cal_near_index(self, data_m1, label_m1=None, k=10, uselabel=False, pca_dim=100, str_info='m1'):
        filename = "save_near_index/data_EC_name{}K{}uselabel{}pcadim{}.pkl".format(
            self.__class__.__name__ + str(data_m1.shape)+str_info, k, uselabel, pca_dim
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

        data_m1, X_gene_m1, label_m1, gene_names_m1 = self.load_data_m1(
            self.data_path,
            sample_data_size=self.sample_data_size_m1,
            top_genes_m1=self.top_genes_m1,
        )

        # # 如果实际 PCA 维度大于设定的 pca_dim，则直接截取前 pca_dim 维，保持与模型一致
        # if data_m1.shape[1] > self.pca_dim:
        #     data_m1 = data_m1[:, : self.pca_dim]

        self.data_m1 = data_m1
        self.label_m1 = label_m1

        data_m2, X_gene_m2, label_m2, gene_names_m2 = self.load_data_m2(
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
        overlapping_genes_mask_m1 = np.isin(gene_names_m1, overlapping_genes)
        overlapping_genes_mask_m2 = np.isin(gene_names_m2, overlapping_genes)
        
        X_gene_m1 = X_gene_m1[:, overlapping_genes_mask_m1]
        X_gene_m2 = X_gene_m2[:, overlapping_genes_mask_m2]
        
        # kmeans clustering
        kmeans_m1 = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
        kmeans_m1.fit(X_gene_m1)
        kmeans_m2 = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
        kmeans_m2.fit(X_gene_m2)
        
        cluster_centers_m1 = kmeans_m1.cluster_centers_
        cluster_centers_m2 = kmeans_m2.cluster_centers_
        self.cluster_pred_m1 = kmeans_m1.labels_
        self.cluster_pred_m2 = kmeans_m2.labels_
        
        cost_matrix = np.linalg.norm(cluster_centers_m1[:, np.newaxis] - cluster_centers_m2, axis=2)  # shape: [n_cluster, n_cluster]
        top_k = 5
        top3_mapping = {}
        for i in range(cost_matrix.shape[0]):
            top3_indices = np.argsort(cost_matrix[i])[:top_k]  # 找到 m2 中与第 i 个 m1 cluster 最相近的 top-3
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
        
        # import pdb; pdb.set_trace()
        
        # import matplotlib.pyplot as plt
        # import seaborn as sns
        # plt.figure(figsize=(20, 20))
        # # top3_mapping heatmap with seaborn
        # sns.heatmap(
        #     cluster_mapping_matrix,
        #     annot=False,
        #     fmt="d",
        #     cmap="YlGnBu",
        #     cbar_kws={"label": "M2 Cluster Indices"},
        #     xticklabels=range(self.n_cluster),
        #     yticklabels=range(self.n_cluster),
        #     linewidths=0.5,
        #     linecolor='black',
        #     square=True,
        #     cbar=False
        # )
        # plt.title("Top-3 M2 Cluster Indices for Each M1 Cluster")
        # plt.xlabel("M1 Cluster Indices")
        # plt.ylabel("M2 Cluster Indices")
        # plt.tight_layout()
        # plt.savefig("top3_mapping_heatmap.png")
        # plt.close()        
        
        
        self.cluster_mapping_matrix_m1_to_m2 = cluster_mapping_matrix
                
        # import pdb; pdb.set_trace()
        
        
        print(f"Overlapping genes: {len(overlapping_genes)}")

        neighbors_index_m1 = self.cal_near_index(
            data_m1=data_m1,
            k=self.K,
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
            str_info='m1'
        )
        
        neighbors_index_m2 = self.cal_near_index(
            data_m1=data_m2,
            k=self.K,
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
            str_info='m2',
        )

        # 保存基因名称信息，用于可视化和分析
        self.gene_names_m1 = gene_names_m1
        self.gene_names_m2 = gene_names_m2
        self.overlapping_genes = overlapping_genes
        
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
