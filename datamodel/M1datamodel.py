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




class DataSetM1(data.Dataset):
    def __init__(self, data, label, neighbors_index):
        self.data = data
        self.label = label
        self.neighbors_index = neighbors_index

    def __len__(self):
        return len(self.data)


    def augment(self, data_input_item, index, uniform_param=1, augment_bool=True):
        
        if augment_bool:
            neighbor_index_list = self.neighbors_index[index]
            selected_index = np.random.choice(neighbor_index_list)
            alpha = np.random.uniform(0, uniform_param)
            try:
                selected_data_input = self.data[selected_index]
                data_input_aug = data_input_item * alpha + selected_data_input * (1 - alpha)
            except:
                data_input_aug = data_input_item
        else:
            data_input_aug = data_input_item
        return data_input_item, data_input_aug

    def __getitem__(self, index):
        
        index = index % self.data.shape[0]

        # print('index', index)
        data_input_item = self.data[index]
        label = self.label[index]
        data_input_item, data_input_aug = self.augment(data_input_item, index)
        
        data_input_item = data_input_item.astype(np.float32)
        data_input_aug = data_input_aug.astype(np.float32)
        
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
        sample_data_size=600000,
        rrc_rate: float = 0.8,
        trans_range: int = 6,
        num_positive_samples=1,
        top_genes: int = None,  # 添加top_genes参数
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
        self.top_genes = top_genes  # 保存top_genes参数
        self.use_cache = use_cache  # 保存缓存控制参数
        self.dataset_kwargs = kwargs  # 保存额外的数据集参数
        self.sample_data_size = sample_data_size  # 默认采样数据大小
        # self.unique_cell_types = unique_cell_types
        super().__init__()
        


    def load_data_from_raw(self, sample_data_size=60000):

        adata_raw = sc.read_h5ad("/zangzelin/data/qced/cellbin_ed.h5ad")
        adata = anndata.AnnData(
            X=adata_raw.layers['counts'].copy(),
            obs=adata_raw.obs.copy(),var=adata_raw.var.copy())
        # del adata.obsm['X_pca']
        # import pdb; pdb.set_trace()
        
        conts = adata.X.sum(axis=1)
        mask_counts = (conts < 1500) & (conts > 800)
        adata = adata[mask_counts, :].copy()
        conts = adata.X.sum(axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.hist(conts, bins=60, edgecolor='black')
        plt.title("Histogram of conts")
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.savefig("conts_histogram.png")
        
        sc.pp.highly_variable_genes(adata, n_top_genes=60, flavor='seurat_v3')
        adata = adata[:, adata.var.highly_variable]
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver='arpack')
        
        # leiden 
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=50)
        sc.tl.leiden(adata, resolution=10)
        
        cell_types = adata.obs['leiden']
        unique_cell_types = sorted(cell_types.unique())
        cell_type_to_num = {cell_type: i for i, cell_type in enumerate(unique_cell_types)}
        
        rng = np.random.default_rng(seed=42)
        down_sample_index_data = rng.choice(adata.shape[0], sample_data_size, replace=False)
        cell_types_sampled = adata[down_sample_index_data].obs['leiden']
        LABEL = np.array([cell_type_to_num[ct] for ct in cell_types_sampled], dtype=np.int32)
        # LABEL = conts[down_sample_index_data] # np.log1p(1+)
        # import pdb; pdb.set_trace()

        X_top_genes = np.asarray(adata.obsm['X_pca'])[down_sample_index_data]
        
        # 保存adata用于可视化
        self.adata_M2 = adata[down_sample_index_data, :].copy()
        self.down_sample_index_data = down_sample_index_data
        
        return X_top_genes, LABEL

    def load_data(self, data_path, sample_data_size=60000):
        
        cache_path = f'm1_huada_{sample_data_size}_cache_top{self.top_genes}.pkl'
        
        if os.path.exists(cache_path):
            print(f"Loading data from cache for top_genes={self.top_genes}...")
            X_top_genes, LABEL = joblib.load(cache_path)
            
            # debug output: confirm the dimension of data loaded from cache
            print(f"🔍 Cached data shape: {X_top_genes.shape}")
            print(f"🔍 Expected features (top_genes): {self.top_genes}")
            
            return X_top_genes, LABEL
        else:
            print(f"Cache not found for top_genes={self.top_genes}, loading from raw data...")
            X_top_genes, LABEL = self.load_data_from_raw(sample_data_size=sample_data_size)
            if self.use_cache:
                joblib.dump((X_top_genes, LABEL), cache_path)
                print(f"✅ Data cached to {cache_path}")
            
            # debug output: confirm the dimension of data loaded from raw data
            print(f"🔍 Loaded data shape: {X_top_genes.shape}")
            print(f"🔍 Expected features (top_genes): {self.top_genes}")
            
            return X_top_genes, LABEL     

    def cal_near_index(self, k=10, device="cuda", uselabel=False, pca_dim=100):
        filename = "save_near_index/data_name{}K{}uselabel{}pcadim{}.pkl".format(
            self.__class__.__name__+str(self.data.shape), k, uselabel, pca_dim
        )
        os.makedirs("save_near_index", exist_ok=True)
        
        if not os.path.exists(filename):
            print("save data to ", filename)
            X_rshaped = self.data.reshape((self.data.shape[0], -1))
            if pca_dim < X_rshaped.shape[1]:
                X_rshaped = PCA(n_components=pca_dim).fit_transform(X_rshaped)
            if not uselabel:
                index = NNDescent(X_rshaped, n_jobs=-1)
                neighbors_index, neighbors_dist = index.query(X_rshaped, k=k + 1)
                neighbors_index = neighbors_index[:, 1:]
            else:
                dis = pairwise_distances(X_rshaped)
                M = np.repeat(self.label.reshape(1, -1), X_rshaped.shape[0], axis=0)
                dis[(M - M.T) != 0] = dis.max() + 1
                neighbors_index = dis.argsort(axis=1)[:, 1 : k + 1]
            joblib.dump(value=neighbors_index, filename=filename)

        else:
            print("load data from ", filename)
            neighbors_index = joblib.load(filename)
        return neighbors_index


    def setup(self, stage: str):
        
        data, label = self.load_data(self.data_path, sample_data_size=self.sample_data_size)
        
        
        # data = np.log1p(data)  # 对数据进行log1p变换
        # mean = data.mean()
        # std = data.std()
        # data = (data - mean) / std
        
        # pca_projector = PCA(n_components=50)
        # data = pca_projector.fit_transform(data)
        
        self.data = data
        self.label = label
        
        neighbors_index = self.cal_near_index(
            k=self.K,
            device="cuda",
            uselabel=self.uselabel,
            pca_dim=self.pca_dim,
        )
        
        self.dataset = DataSetM1(
            data=self.data,
            label=self.label,
            neighbors_index=neighbors_index,  # 这里可以根据需要设置邻居索引
        )

    def train_dataloader(self):
        return DataLoader(
            self.dataset,
            drop_last=True,
            shuffle=True,
            batch_size=min(self.batch_size, self.dataset.data.shape[0]),
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self):
        
        val1 = DataLoader(
            self.dataset,
            drop_last=True,
            batch_size=min(self.batch_size, self.dataset.data.shape[0]),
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
        
