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
from torch.utils.data._utils.collate import default_collate



from typing import Any, Dict, List, Iterable

def make_collate_with_extra(matrx: torch.Tensor):
    def collate_with_extra(samples):
        batch = default_collate(samples)
        labels1 = batch["cluster_label_m1"].to(dtype=torch.long, device=matrx.device)
        labels2 = batch["cluster_label_m2"].to(dtype=torch.long, device=matrx.device)
        # (B1, B2) 的两次 index_select，更快更省显存碎片
        m = matrx.index_select(0, labels1).index_select(1, labels2)
        batch["m1_m2_align"] = m
        return batch
    return collate_with_extra

# def collate_with_extra(samples):
#     # 先用默认 collate
#     # matrx = samples[0]['cluster_mapping_matrix_m1_to_m2']    
#     batch = default_collate(samples)  # 支持 Tensor/np/dict/tuple 等递归处理
#     del batch['cluster_mapping_matrix_m1_to_m2']
#     labels1 = batch["cluster_label_m1"].to(dtype=torch.long, device=matrx.device)
#     labels2 = batch["cluster_label_m2"].to(dtype=torch.long, device=matrx.device)
#     match_label = matrx[labels1[:, None], labels2[None, :]]  # 形状 (B1, B2)

#     batch["m1_m2_align"] = match_label

#     return batch

class DataSetM1M2(data.Dataset):
    def __init__(
        self,
        data_m1,
        label_m1,
        neighbors_index_m1,
        data_m2=None,
        label_m2=None,
        neighbors_index_m2=None,
        cluster_mapping_matrix_m1_to_m2=None,
        cluster_pred_m1=None,
        cluster_pred_m2=None,
        n_f_per_cluster=None,
        sample_data_size_m1=None,
        sample_data_size_m2=None,
        X_gene_m1=None,
        X_gene_m2=None,
        num_mulutiple=10,
    ):
        self.num_mulutiple = num_mulutiple
        # Convert to torch tensors for faster access
        self.data_m1 = torch.from_numpy(data_m1).float()
        self.label_m1 = torch.from_numpy(label_m1).long()
        # self.neighbors_index_m1 = neighbors_index_m1

        self.data_m2 = (
            torch.from_numpy(data_m2).float() if data_m2 is not None else None
        )
        self.label_m2 = (
            torch.from_numpy(label_m2).long() if label_m2 is not None else None
        )
        # self.neighbors_index_m2 = neighbors_index_m2

        self.neighbors_index_m1 = [torch.as_tensor(arr, dtype=torch.long) for arr in neighbors_index_m1]
        self.neighbors_index_m2 = [torch.as_tensor(arr, dtype=torch.long) for arr in neighbors_index_m2]

        self.cluster_mapping_matrix_m1_to_m2 = cluster_mapping_matrix_m1_to_m2
        self.cluster_pred_m1 = cluster_pred_m1
        self.cluster_pred_m2 = cluster_pred_m2
        self.n_f_per_cluster = n_f_per_cluster
        self.sample_data_size_m1 = sample_data_size_m1
        self.sample_data_size_m2 = sample_data_size_m2
        self.X_gene_m1 = torch.from_numpy(X_gene_m1).float()
        self.X_gene_m2 = torch.from_numpy(X_gene_m2).float()
        # Precompute M1→M2 index mapping for efficiency
        # self.data_m1_to_m2_map = self._precompute_m1_to_m2_map()

        # self.zzl_get(1)
        # self.zzl_get(2)
        # import pdb; pdb.set_trace()

    def __len__(self):
        return len(self.data_m1) * self.num_mulutiple

    def augment(self, data_input_item, index, uniform_param=1.0, augment_bool=True):
        if augment_bool and len(self.neighbors_index_m1[index]) > 0:
            neighbor_index_list = self.neighbors_index_m1[index]

            # 随机选邻居索引
            sel = torch.randint(len(neighbor_index_list), (1,), device=data_input_item.device).item()
            selected_index = neighbor_index_list[sel]

            # 随机 alpha 系数
            alpha = torch.rand((), device=data_input_item.device) * uniform_param

            selected_data_input = self.data_m1[selected_index].to(data_input_item.device, non_blocking=True)
            data_input_aug = data_input_item * alpha + selected_data_input * (1 - alpha)

            return data_input_item, data_input_aug
        return data_input_item, data_input_item


    def augment_m2(self, data_input_item, index, uniform_param=1.0, augment_bool=True):
        if augment_bool and len(self.neighbors_index_m2[index]) > 0:
            neighbor_index_list = self.neighbors_index_m2[index]

            sel = torch.randint(len(neighbor_index_list), (1,), device=data_input_item.device).item()
            selected_index = neighbor_index_list[sel]

            alpha = torch.rand((), device=data_input_item.device) * uniform_param

            selected_data_input = self.data_m2[selected_index].to(data_input_item.device, non_blocking=True)
            data_input_aug = data_input_item * alpha + selected_data_input * (1 - alpha)

            return data_input_item, data_input_aug
        return data_input_item, data_input_item


    def zzl_get(self, index):
        index = index % len(self.data_m1)

        data_input_item = self.data_m1[index]
        label = self.label_m1[index]
        data_input_item, data_input_aug = self.augment(data_input_item, index)
        label_m1 = self.label_m1[index]

        index_m2 = torch.randint(len(self.data_m2), (1,), device=data_input_item.device).item()
        if index_m2 is None:
            data_input_item_m2, data_input_aug_m2 = None, None
            label_m2 = None
        else:
            data_input_item_m2 = self.data_m2[index_m2]
            label_m2 = self.label_m2[index_m2]
            data_input_item_m2, data_input_aug_m2 = self.augment_m2(
                data_input_item_m2, index_m2
            )

        gene_m1 = self.X_gene_m1[index]
        gene_m2 = self.X_gene_m2[index_m2]

        cluster_label_m1 = self.cluster_pred_m1[index]
        cluster_label_m2 = self.cluster_pred_m2[index_m2]
        return {
            "data_input_item": data_input_item,
            "data_input_aug": data_input_aug,
            "label": label,
            "index": index,
            "data_input_item_m2": data_input_item_m2,
            "data_input_aug_m2": data_input_aug_m2,
            "label_m2": label_m2,
            "label_m1": label_m1,
            "index_m2": index_m2,
            "gene_m1": gene_m1,
            "gene_m2": gene_m2,
            "cluster_label_m1": cluster_label_m1,
            "cluster_label_m2": cluster_label_m2,
            # "cluster_match_m1_to_m2": match_m1_to_m2,
            # "cluster_match_m2_to_m1": match_m2_to_m1,
            # 'cluster_mapping_matrix_m1_to_m2': self.cluster_mapping_matrix_m1_to_m2
        }

    def __getitem__(self, index):

        index_real = index % len(self.data_m1)

        return self.zzl_get(index_real)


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

    def load_data_from_raw_m2(
        self,
        sample_data_size=60000,
        top_genes_m2=500,
        add_gene=["MALAT1", "TMSB4X", "S100A8", "HBA2"],
    ):

        adata = sc.read_h5ad("/root/NatualCohort_All_FinalAnnotation_Counts_1000kcells_36326genes.h5ad")
        # adata = sc.read_h5ad("/zangzelin/data/huada_stcell/adata_ref.h5ad")

        down_sample_index_var = np.random.choice(adata.shape[0], 50000, replace=False)
        adata_down = adata[down_sample_index_var, :].copy()
        sc.pp.normalize_total(adata_down, target_sum=1e4)
        sc.pp.log1p(adata_down)

        sc.pp.highly_variable_genes(
            adata_down, n_top_genes=top_genes_m2, flavor="seurat_v3"
        )
        for gene in add_gene:
            adata_down.var.highly_variable[gene] = True

        highly_variable_gene_names = list(
            adata_down.var_names[adata_down.var.highly_variable]
        )
        # import pdb; pdb.set_trace()

        adata = adata[:, adata_down.var.highly_variable]

        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        sc.tl.pca(adata, svd_solver="arpack")

        cell_types = adata.obs["final_annotation"]
        # cell_types = adata.obs["celltype_dmt"]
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
        # cell_types_sampled = adata[down_sample_index_data].obs["celltype_dmt"]
        LABEL = np.array([cell_type_to_num[ct] for ct in cell_types_sampled], dtype=np.int32)

        # 保存label到cell type的映射
        self.label_to_cell_type_m2 = {i: cell_type for cell_type, i in cell_type_to_num.items()}

        # # 根据当前任务的top_genes选择基因
        # mask_gene = np.argsort(gene_vars)[-self.top_genes:]
        # X_top_genes = X_full[:, mask_gene]  # down_sample_index_data x top_genes
        # import pdb; pdb.set_trace()
        X_pca = np.asarray(adata.obsm["X_pca"])[down_sample_index_data]
        X_gene = adata[down_sample_index_data, :].X.todense()

        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data

        # import pdb; pdb.set_trace()

        return X_pca, X_gene, LABEL, highly_variable_gene_names  # , Types

    def load_data_m2(self, data_path, sample_data_size=60000, top_genes_m2=500):
        print(
            f"Loading M2 bin20 data from {data_path} with sample_data_size={sample_data_size}..."
        )

        cache_path = (
            f"huada_FinalAnnotation_{sample_data_size}_cache_top{top_genes_m2}.pkl"
        )

        if os.path.exists(cache_path):
            print(f"Loading data from cache for top_genes={top_genes_m2}...")
            X_pca, X_gene, LABEL, highly_variable_gene_names = joblib.load(cache_path)

            # 从缓存加载时，需要重新建立label到cell type的映射
            # 这里需要重新加载原始数据来获取cell type信息
            _, _, _, _ = self.load_data_from_raw_m2(
                sample_data_size=sample_data_size, top_genes_m2=top_genes_m2
            )

            # debug output: confirm the dimension of data loaded from cache
            print(f"🔍 Cached data shape: {X_pca.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m2}")

            return X_pca, np.asarray(X_gene), LABEL, highly_variable_gene_names
        else:
            print(
                f"Cache not found for top_genes={top_genes_m2}, loading from raw data..."
            )
            X_pca, X_gene, LABEL, highly_variable_gene_names = (
                self.load_data_from_raw_m2(
                    sample_data_size=sample_data_size, top_genes_m2=top_genes_m2
                )
            )
            if self.use_cache:
                joblib.dump(
                    (X_pca, X_gene, LABEL, highly_variable_gene_names), cache_path
                )
                print(f"✅ Data cached to {cache_path}")

            # debug output: confirm the dimension of data loaded from raw data
            print(f"🔍 Loaded data shape: {X_pca.shape}")
            print(f"🔍 Expected features (top_genes): {X_gene.shape}")

            return (
                X_pca,
                np.asarray(X_gene),
                LABEL,
                highly_variable_gene_names,
            )  # , Types

    def load_data_from_raw_m1(
        self,
        sample_data_size=60000,
        top_genes_m1=200,
        m1_gene_missing_rate_threshold=0.8,
        add_gene=["MALAT1", "TMSB4X", "S100A8", "HBA2"],
    ):

        # adata_raw = sc.read_h5ad("/zangzelin/data/huada/02.result/Y01804C1_QCed/Y01804C1_qced.h5ad")
        adata_raw = sc.read_h5ad("/root/bin20_ed.h5ad")

        print(f"adata_raw shape: {adata_raw.shape}")
        adata = anndata.AnnData(
            X=adata_raw.layers["counts"].copy(),
            obs=adata_raw.obs.copy(),
            var=adata_raw.var.copy(),
        )
        print(f"adata shape: {adata.shape}")

        if sample_data_size > adata.shape[0]:
            sample_data_size = adata.shape[0]

        conts = adata.X.sum(axis=1)

        print("Two-step gene selection:")
        print("   step 1: selecting genes with lowest missing rates (top 0.6 genes)...")

        # import pdb; pdb.set_trace()

        plt.figure(figsize=(10, 6))
        plt.hist(conts, bins=600, edgecolor="black")
        # 设定横坐标范围，比如 99% 分位数以内
        # plt.xlim(0, np.percentile(conts, 99))
        plt.title("conts_Y_EC")
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.savefig("conts_Y_EC.png")

        conts_mask = (conts > 500) & (conts < 700)
        adata = adata[conts_mask, :]

        gene_missing_rates = np.array(
            (adata.X > 0).sum(axis=0) / adata.shape[0]
        ).flatten()
        gene_missing_rate_percentile = (
            self.m1_gene_missing_rate_threshold
        )  # 现在表示保留的基因比例
        n_genes_to_keep = int(adata.shape[1] * gene_missing_rate_percentile)

        # 按缺失率排序，选择缺失率最低的基因

        sorted_gene_indices = np.argsort(gene_missing_rates)  # 从低到高排序
        selected_gene_indices = sorted_gene_indices[-n_genes_to_keep:]  # 取前60%

        # 创建基因选择掩码
        valid_genes_mask = np.zeros(adata.shape[1], dtype=bool)
        valid_genes_mask[selected_gene_indices] = True

        # import pdb; pdb.set_trace()
        print(f"original genes: {adata.shape[1]:,}")
        print(
            f"genes to keep (top {gene_missing_rate_percentile*100:.0f}%): {n_genes_to_keep:,}"
        )
        print(
            f"missing rate range of selected genes: {gene_missing_rates[selected_gene_indices].min():.3f} - {gene_missing_rates[selected_gene_indices].max():.3f}"
        )

        # 应用基因筛选
        adata = adata[:, valid_genes_mask]
        print(f"after missing rate filtering: {adata.shape}")

        # 第二步：在剩余基因中进行高变基因筛选
        # print(f"step 2: selecting top {top_genes_m1} highly variable genes from remaining genes...")
        sc.pp.highly_variable_genes(
            adata, n_top_genes=min(top_genes_m1, adata.shape[1]), flavor="seurat_v3"
        )

        for gene in add_gene:
            adata.var.highly_variable[gene] = True

        m1_gene = self.gene_name_m1
        select_high_cross = list(set(m1_gene) & set(adata.var_names))

        adata = adata[:, select_high_cross]
        # import pdb; pdb.set_trace()
        # print(f"   after HVG selection: {adata.shape}")
        print(f"final selected genes: {adata.shape[1]}")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver="arpack")

        highly_variable_gene_names = adata.var_names

        sample_data_size = min(sample_data_size, adata.shape[0])

        rng = np.random.default_rng(seed=42)
        down_sample_index_data = rng.choice(
            adata.shape[0], sample_data_size, replace=False
        )
        print(f"down_sample_index_data shape: {down_sample_index_data.shape}")
        LABEL = conts[down_sample_index_data]  # np.log1p(1+)

        X_pca = np.asarray(adata.obsm["X_pca"])[down_sample_index_data]
        print(f"X_m1_pca_out shape: {X_pca.shape}")
        X_gene = np.asarray(adata[down_sample_index_data, :].X)
        assert X_gene.shape[1] == len(highly_variable_gene_names)

        # self.gene_name_m1

        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data

        # import pdb; pdb.set_trace()

        return X_pca, X_gene, LABEL, highly_variable_gene_names

    def load_data_m1(self, data_path, sample_data_size=60000, top_genes_m1=200):

        print(
            f"Loading M1 data from {data_path} with sample_data_size={sample_data_size}..."
        )
        cache_path = f"m1_huada_Y_EC_FX_{sample_data_size}_cache_top{top_genes_m1}_missing{self.m1_gene_missing_rate_threshold}.pkl"

        if os.path.exists(cache_path):
            print(f"Loading data from cache for top_genes={top_genes_m1}...")
            X_pca, X_gene, LABEL, highly_variable_gene_names = joblib.load(cache_path)

            # debug output: confirm the dimension of data loaded from cache
            print(f"🔍 Cached data shape: {X_gene.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m1}")
            return X_pca, X_gene, LABEL, highly_variable_gene_names
        else:
            print(
                f"Cache not found for top_genes={top_genes_m1}, loading from raw data..."
            )
            X_pca, X_gene, LABEL, highly_variable_gene_names = (
                self.load_data_from_raw_m1(
                    sample_data_size=sample_data_size,
                    top_genes_m1=top_genes_m1,
                    m1_gene_missing_rate_threshold=self.m1_gene_missing_rate_threshold,
                )
            )
            if self.use_cache:
                joblib.dump(
                    (X_pca, X_gene, LABEL, highly_variable_gene_names), cache_path
                )
                print(f"✅ Data cached to {cache_path}")

            # debug output: confirm the dimension of data loaded from raw data
            print(f"🔍 Loaded data shape: {X_pca.shape}")
            print(f"🔍 Expected features (top_genes): {top_genes_m1}")

            return X_pca, X_gene, LABEL, highly_variable_gene_names

    def cal_near_index(
        self, data_m1, label_m1=None, k=10, uselabel=False, pca_dim=100, str_info="m1"
    ):
        filename = (
            "save_near_index/data_Y_EC_FX_name{}K{}uselabel{}pcadim{}.pkl".format(
                self.__class__.__name__ + str(data_m1.shape) + str_info,
                k,
                uselabel,
                pca_dim,
            )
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

        data_m1, X_gene_m1, label_m1, gene_names_m1 = self.load_data_m2(
            self.data_path,
            sample_data_size=self.sample_data_size_m1,
            top_genes_m2=self.top_genes_m1,
        )

        self.gene_name_m1 = list(gene_names_m1)

        # # 如果实际 PCA 维度大于设定的 pca_dim，则直接截取前 pca_dim 维，保持与模型一致
        # if data_m1.shape[1] > self.pca_dim:
        #     data_m1 = data_m1[:, : self.pca_dim]

        self.data_m1 = data_m1
        self.label_m1 = label_m1

        data_m2, X_gene_m2, label_m2, gene_names_m2 = self.load_data_m1(
            self.data_path,
            sample_data_size=self.sample_data_size_m2,
            top_genes_m1=self.top_genes_m2,
        )

        self.gene_name_m2 = list(gene_names_m2)

        # # 同样保证 data_m2 维度符合 pca_dim
        # if data_m2.shape[1] > self.pca_dim:
        #     data_m2 = data_m2[:, : self.pca_dim]
        self.data_m2 = data_m2
        self.label_m2 = label_m2
        # self.Types = Types

        overlapping_genes = list(set(gene_names_m1) & set(gene_names_m2))
        self.overlapping_genes = overlapping_genes
        X_gene_m1_cross = []
        X_gene_m2_cross = []
        for gene_name in overlapping_genes:
            index_m1 = self.gene_name_m1.index(gene_name)
            X_gene_m1_cross.append(X_gene_m1[:, index_m1])
            index_m2 = self.gene_name_m2.index(gene_name)
            X_gene_m2_cross.append(X_gene_m2[:, index_m2])

        X_gene_m1_cross = np.stack(X_gene_m1_cross, axis=1)
        X_gene_m2_cross = np.stack(X_gene_m2_cross, axis=1)

        # kmeans clustering
        kmeans_m1 = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
        kmeans_m1.fit(X_gene_m1_cross)
        kmeans_m2 = KMeans(n_clusters=self.n_cluster, random_state=self.seed)
        kmeans_m2.fit(X_gene_m2_cross)

        # import pdb; pdb.set_trace()

        self.cluster_pred_m1 = kmeans_m1.labels_
        self.cluster_pred_m2 = kmeans_m2.labels_

        cluster_centers_m1 = kmeans_m1.cluster_centers_
        cluster_centers_m2 = kmeans_m2.cluster_centers_
        
        overlapping_genes_use = ['SRSF11', 'SAT1', 'JUNB']
        
        # 过滤掉不在交集中的基因
        available_genes = [gene for gene in overlapping_genes_use if gene in overlapping_genes]
        if len(available_genes) == 0:
            print(f"警告：指定的基因 {overlapping_genes_use} 都不在公共基因列表中")
            print(f"前10个可用的公共基因：{overlapping_genes[:10]}")
            # 使用前3个公共基因作为替代
            available_genes = overlapping_genes[:3]
        
        print(f"使用的基因：{available_genes}")

        cluster_mapping_matrix_m1_to_m2 = np.zeros((self.n_cluster, self.n_cluster))
        toprate = 0.15
        for i, gene_name in enumerate(available_genes):
            gene_index = list(overlapping_genes).index(gene_name)

            gene_single_cluster_m1 = cluster_centers_m1[:, gene_index]
            thr_m1 = np.percentile(gene_single_cluster_m1, 100 - toprate * 100)
            cluster_mask_m1 = gene_single_cluster_m1 >= thr_m1

            gene_single_cluster_m2 = cluster_centers_m2[:, gene_index]
            thr_m2 = np.percentile(gene_single_cluster_m2, 100 - toprate * 100)
            cluster_mask_m2 = gene_single_cluster_m2 >= thr_m2

            for j1 in range(self.n_cluster):
                for j2 in range(self.n_cluster):
                    if cluster_mask_m1[j1] and cluster_mask_m2[j2]:
                        print('add gene ', j1, j2, gene_name)
                        cluster_mapping_matrix_m1_to_m2[j1, j2] = True

        self.cluster_mapping_matrix_m1_to_m2 = cluster_mapping_matrix_m1_to_m2
        self.cluster_mapping_matrix_m1_to_m2_torch = torch.tensor(cluster_mapping_matrix_m1_to_m2, dtype=torch.bool)

        # import pdb; pdb.set_trace()

        # mask_m1 = np.zeros(self.data_m1.shape[0], dtype=bool)

        # for i in range(self.cluster_mapping_matrix_m1_to_m2.shape[0]):
        #     if self.cluster_mapping_matrix_m1_to_m2[i].any():
        #         print("m1 cluster found:", i)
        #         mask_m1[self.cluster_pred_m1 == i] = True
        #     else:
        #         print("m1 cluster not found:", i)

        # self.data_m1 = self.data_m1[mask_m1]
        # X_gene_m1_cross = X_gene_m1_cross[mask_m1]
        # self.cluster_pred_m1 = self.cluster_pred_m1[mask_m1]
        # self.label_m1 = self.label_m1[mask_m1]
        # X_gene_m1 = X_gene_m1[mask_m1]

        # import pdb; pdb.set_trace()
        print(f"Overlapping genes: {len(overlapping_genes)}")

        neighbors_index_m1 = self.cal_near_index(
            data_m1=self.data_m1,
            k=self.K,
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
            str_info="m1",
        )

        neighbors_index_m2 = self.cal_near_index(
            data_m1=self.data_m2,
            k=self.K*20,
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
            str_info="m2",
        )
        # import pdb; pdb.set_trace()
        self.dataset = DataSetM1M2(
            data_m1=self.data_m1,
            data_m2=self.data_m2,
            neighbors_index_m1=neighbors_index_m1,
            neighbors_index_m2=neighbors_index_m2,
            label_m1=self.label_m1,
            label_m2=self.label_m2,
            cluster_mapping_matrix_m1_to_m2=self.cluster_mapping_matrix_m1_to_m2,
            cluster_pred_m1=self.cluster_pred_m1,
            cluster_pred_m2=self.cluster_pred_m2,
            n_f_per_cluster=self.n_f_per_cluster,
            sample_data_size_m1=self.sample_data_size_m1,
            sample_data_size_m2=self.sample_data_size_m2,
            X_gene_m1=X_gene_m1,
            X_gene_m2=X_gene_m2,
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
            collate_fn=make_collate_with_extra(self.cluster_mapping_matrix_m1_to_m2_torch),
        )

    def val_dataloader(self):

        val1 = DataLoader(
            self.dataset,
            drop_last=True,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
            collate_fn=make_collate_with_extra(self.cluster_mapping_matrix_m1_to_m2_torch),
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
            collate_fn=make_collate_with_extra(self.cluster_mapping_matrix_m1_to_m2_torch),
        )
