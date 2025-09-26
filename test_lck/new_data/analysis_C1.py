import scanpy as sc
import anndata
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def load_data_from_m1(sample_data_size=60000, top_genes_m1=600):

    # adata_raw = sc.read_h5ad("/zangzelin/data/huada/Y01804C1_SquidpySpatialObj.h5ad")
    adata_raw = sc.read_h5ad("/zangzelin/data/qced/bin20_ed.h5ad")
    adata_C1 = sc.read_h5ad("/zangzelin/data/huada/02.result/Y01804C1_QCed/Y01804C1_qced.h5ad")
    adata_K4 = sc.read_h5ad("/zangzelin/data/huada/02.result/Y01804K4_QCed/Y01804K4_qced.h5ad")
    adata_K5 = sc.read_h5ad("/zangzelin/data/huada/02.result/Y01804K5_QCed/Y01804K5_qced.h5ad")
    adata_EC = sc.read_h5ad("/zangzelin/data/huada/02.result/Y01804EC_QCed/Y01804EC_qced.h5ad")
    # import pdb; pdb.set_trace()
    
    print(f"adata_raw shape: {adata_raw.shape}")
    print(f"adata_C1 shape: {adata_C1.shape}")
    print(f"adata_K4 shape: {adata_K4.shape}")
    print(f"adata_K5 shape: {adata_K5.shape}")
    print(f"adata_EC shape: {adata_EC.shape}")

    adata_raw = anndata.AnnData(
        X=adata_raw.layers["counts"].copy(),
        obs=adata_raw.obs.copy(),
        var=adata_raw.var.copy(),
    )
    adata_C1 = anndata.AnnData(
        X=adata_C1.layers["counts"].copy(),
        # X=adata_raw.X.copy(),
        obs=adata_C1.obs.copy(),
        var=adata_C1.var.copy(),
    )
    adata_K4 = anndata.AnnData(
        X=adata_K4.layers["counts"].copy(),
        obs=adata_K4.obs.copy(),
        var=adata_K4.var.copy(),
    )
    adata_K5 = anndata.AnnData(
        X=adata_K5.layers["counts"].copy(),
        obs=adata_K5.obs.copy(),
        var=adata_K5.var.copy(),
    )
    adata_EC = anndata.AnnData(
        X=adata_EC.layers["counts"].copy(),
        obs=adata_EC.obs.copy(),
        var=adata_EC.var.copy(),
    )
    # del adata.obsm['X_pca']
    # import pdb; pdb.set_trace()
    print(f"adata_raw shape: {adata_raw.shape}")
    print(f"adata_C1 shape: {adata_C1.shape}")
    print(f"adata_K4 shape: {adata_K4.shape}")
    print(f"adata_K5 shape: {adata_K5.shape}")
    print(f"adata_EC shape: {adata_EC.shape}")

    # conts = adata.X.sum(axis=1)
    # mask_counts = (conts < 750) & (conts > 400)
    # print(f"mask_counts shape: {mask_counts.shape}")
    # adata = adata[mask_counts, :].copy()


    # 检查样本大小是否超过数据集大小
    if sample_data_size > adata_raw.shape[0]:
        sample_data_size = adata_raw.shape[0]

    print(f"sample_data_size_out shape: {sample_data_size}")

    return adata_raw, adata_C1, adata_K4, adata_K5, adata_EC

def calculate_statistics(adata_dict):
    """计算每个数据集的统计量"""
    stats_list = []
    
    for name, adata in adata_dict.items():
        # 计算cont统计量
        conts = adata.X.sum(axis=1)
        cont_mean = np.mean(conts)
        cont_var = np.var(conts)
        
        # 基因数量
        n_genes = adata.shape[1]
        
        # 细胞数量
        n_cells = adata.shape[0]
        
        # 0值率计算
        # 对于稀疏矩阵，优化计算方法
        if hasattr(adata.X, 'toarray'):
            # 稀疏矩阵情况
            total_elements = adata.X.shape[0] * adata.X.shape[1]
            nonzero_elements = adata.X.nnz
            zero_elements = total_elements - nonzero_elements
            zero_rate = zero_elements / total_elements
        else:
            # 密集矩阵情况
            X_dense = adata.X
            total_elements = X_dense.size
            zero_elements = np.sum(X_dense == 0)
            zero_rate = zero_elements / total_elements
        
        stats_list.append({
            'dataset': name,
            'cell_number': n_cells,
            'gene_number': n_genes,
            'cont_mean': cont_mean,
            'cont_var': cont_var,
            'zero_rate': zero_rate
        })
    
    return pd.DataFrame(stats_list)

def plot_scatter(conts, data_name, saved_path):

    plt.figure(figsize=(10, 6))
    plt.hist(conts, bins=600, edgecolor="black")
    plt.title(f"conts_{data_name}")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.savefig(f"{saved_path}/conts_{data_name}.png")

def main():

    adata_raw, adata_C1, adata_K4, adata_K5, adata_EC = load_data_from_m1(sample_data_size=60000, top_genes_m1=600)
    saved_path = "/ssdwork/zangzelin/lck/zzl/dmtme4cellmerge/test_lck/new_data/result"
    
    os.makedirs(saved_path, exist_ok=True)
    
    adata_dict = {
        'raw': adata_raw,
        'C1': adata_C1,
        'K4': adata_K4,
        'K5': adata_K5,
        'EC': adata_EC
    }
    
    # 计算统计量
    stats_df = calculate_statistics(adata_dict)
    
    # 保存统计表格
    stats_df.to_csv(f"{saved_path}/data_statistics.csv", index=False, encoding='utf-8-sig')
    stats_df.to_excel(f"{saved_path}/data_statistics.xlsx", index=False)
    
    # 打印统计表格
    print("\nData statistics comparison:")
    print("="*80)
    print(stats_df.to_string(index=False, float_format='%.4f'))
    
    # 绘制cont分布图
    for name, adata in adata_dict.items():
        conts = adata.X.sum(axis=1)
        plot_scatter(conts, name, saved_path)
    
    print(f"\nResults saved to: {saved_path}")
    print("- data_statistics.csv: CSV format statistics table")
    print("- data_statistics.xlsx: Excel format statistics table")
    print("- conts_*.png: cont distribution of each dataset")

if __name__ == '__main__':
    main()