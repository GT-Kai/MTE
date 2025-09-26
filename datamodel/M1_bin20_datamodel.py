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

class DataSetM1(data.Dataset):
    def __init__(self, 
        data_m1,
        label_m1, 
        neighbors_index_m1,
        data_m2=None, 
        label_m2=None, 
        neighbors_index_m2=None,
        cluster_mapping_matrix_m1_to_m2=None,
        cluster_pred_m1=None, 
        cluster_pred_m2=None,
        n_f_per_cluster=None):

        # Convert to torch tensors for faster access
        self.data_m1 = torch.from_numpy(data_m1).float()
        self.label_m1 = torch.from_numpy(label_m1).long()
        self.neighbors_index_m1 = neighbors_index_m1

        # self.cluster_mapping_matrix_m1_to_m2 = cluster_mapping_matrix_m1_to_m2
        # self.cluster_pred_m1 = cluster_pred_m1
        # self.cluster_pred_m2 = cluster_pred_m2
        # self.n_f_per_cluster = n_f_per_cluster

        # Precompute M1→M2 index mapping for efficiency
        # self.data_m1_to_m2_map = self._precompute_m1_to_m2_map()

    def __len__(self):
        return len(self.data_m1)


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

    def __getitem__(self, index):
        
        index = index % self.data_m1.shape[0]

        # print('index', index)
        data_input_item = self.data_m1[index]
        label = self.label_m1[index]
        data_input_item, data_input_aug = self.augment(data_input_item, index)
        
        # data_input_item = data_input_item.astype(np.float32)
        # data_input_aug = data_input_aug.astype(np.float32)
        
        # print('data_input_item', data_input_item.shape, 'data_input_aug', data_input_aug.shape)
        return {
            "data_input_item": data_input_item,
            "data_input_aug": data_input_aug,
            "label": label,
            "index": index,
        }


class M1DataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_path: str = "/zangzelin/data",
        batch_size: int = 32,
        num_workers: int = 1,
        K: int = 3,
        uselabel: bool = False,
        pca_dim: int = 50,
        n_cluster: int = 25,
        n_f_per_cluster: int = 3,
        l_token: int = 10,
        seed: int = 0,
        sample_data_size_m1: int = 60000,
        rrc_rate: float = 0.8,
        trans_range: int = 6,
        num_positive_samples=1,
        top_genes_m1: int = None,  # 添加top_genes参数
        use_cache: bool = True,  # 添加缓存控制参数
        # unique_cell_types = None,  # 添加unique_cell_types参数
        **kwargs  # 添加kwargs来接收其他数据集特定参数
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
        self.top_genes_m1 = top_genes_m1  # 保存top_genes参数
        self.use_cache = use_cache  # 保存缓存控制参数
        self.dataset_kwargs = kwargs  # 保存额外的数据集参数
        self.sample_data_size_m1 = sample_data_size_m1  # 默认采样数据大小
        # self.unique_cell_types = unique_cell_types
        super().__init__()
        


    def load_data_from_raw_m1(self, sample_data_size=60000, top_genes_m1=200):

        adata_raw = sc.read_h5ad("/zangzelin/data/qced/bin20_ed.h5ad")
        adata = anndata.AnnData(
            X=adata_raw.layers["counts"].copy(),
            obs=adata_raw.obs.copy(),
            var=adata_raw.var.copy(),
        )
        # del adata.obsm['X_pca']
        # import pdb; pdb.set_trace()

        # 添加过滤条件
        conts = adata.X.sum(axis=1)
        mask_counts = (conts < 1050) & (conts > 750)
        adata = adata[mask_counts, :].copy()
        
        # 检查样本大小是否超过数据集大小
        if sample_data_size > adata.shape[0]:
            print(f"⚠️ 警告: 样本大小 {sample_data_size} 超过数据集大小 {adata.shape[0]}，使用整个数据集")
            sample_data_size = adata.shape[0]
        
        conts = adata.X.sum(axis=1)

        plt.figure(figsize=(10, 6))
        plt.hist(conts, bins=60, edgecolor="black")
        plt.title("bin20 Histogram of conts")
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.savefig("bin20_conts_histogram.png")

        sc.pp.highly_variable_genes(adata, n_top_genes=top_genes_m1, flavor="seurat_v3")
        adata = adata[:, adata.var.highly_variable]
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver="arpack")

        highly_variable_gene_names = adata.var_names[adata.var.highly_variable]

        # leiden
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=50)
        sc.tl.leiden(adata, resolution=0.5)

        cell_types = adata.obs["leiden"]
        unique_cell_types = sorted(cell_types.unique())
        cell_type_to_num = {
            cell_type: i for i, cell_type in enumerate(unique_cell_types)
        }

        rng = np.random.default_rng(seed=42)
        down_sample_index_data = rng.choice(
            adata.shape[0], sample_data_size, replace=False
        )
        cell_types_sampled = adata[down_sample_index_data].obs["leiden"]
        LABEL = np.array(
            [cell_type_to_num[ct] for ct in cell_types_sampled], dtype=np.int32
        )
        # LABEL = conts[down_sample_index_data] # np.log1p(1+)
        # import pdb; pdb.set_trace()

        X_pca = np.asarray(adata.obsm["X_pca"])[down_sample_index_data]
        X_gene = np.asarray(adata[down_sample_index_data, :].X)

        assert X_gene.shape[1] == len(highly_variable_gene_names)

        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data

        return X_pca, X_gene, LABEL, highly_variable_gene_names

    def load_data_m1(self, data_path, sample_data_size=60000, top_genes_m1=200):

        print(
            f"Loading M1 data from {data_path} with sample_data_size={sample_data_size}..."
        )
        cache_path = f"m1_bin20_{sample_data_size}_cache_top{top_genes_m1}.pkl"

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
                    sample_data_size=sample_data_size, top_genes_m1=top_genes_m1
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

    def cal_near_index(self, data_m1, label_m1=None, k=10, uselabel=False, pca_dim=100, str_info='m1'):
        filename = "save_near_index/data_bin20_name{}K{}uselabel{}pcadim{}.pkl".format(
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
        
        self.data_m1 = data_m1
        self.label_m1 = label_m1
        
        neighbors_index_m1 = self.cal_near_index(
            data_m1=data_m1,
            k=self.K,
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
            str_info='m1_bin20'
        )
        
        self.dataset = DataSetM1(
            data_m1=self.data_m1,  # 确保 self.data 已定义
            label_m1=self.label_m1,  # 确保 self.label 已定义
            neighbors_index_m1=neighbors_index_m1,
        )

    def train_dataloader(self):
        return DataLoader(
            self.dataset,
            drop_last=True,
            shuffle=True,
            batch_size=min(self.batch_size, self.dataset.data_m1.shape[0]),
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self):
        
        val1 = DataLoader(
            self.dataset,
            drop_last=True,
            batch_size=min(self.batch_size, self.dataset.data_m1.shape[0]),
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

        return val1

    def test_dataloader(self):
        return DataLoader(
            self.dataset,
            drop_last=True,
            batch_size=min(self.batch_size, self.dataset.data_m1.shape[0]),
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )
        
