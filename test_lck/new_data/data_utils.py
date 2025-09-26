import scanpy as sc
import anndata
import pandas as pd
import numpy as np
import os

def calculate_dataset_statistics(adata, dataset_name):
    """计算单个数据集的基本统计量"""
    print(f"processing dataset: {dataset_name}")
    
    # 计算cont统计量
    conts = adata.X.sum(axis=1)
    if hasattr(conts, 'A1'):  # if the format is matrix, convert to array
        conts = conts.A1
    
    cont_mean = float(np.mean(conts))
    cont_var = float(np.var(conts))
    
    # 基因数量
    n_genes = int(adata.shape[1])
    
    # 零值率计算
    if hasattr(adata.X, 'toarray'):
        # sparse matrix
        total_elements = adata.X.shape[0] * adata.X.shape[1]
        nonzero_elements = adata.X.nnz
        zero_elements = total_elements - nonzero_elements
        zero_rate = zero_elements / total_elements
    else:
        # dense matrix
        X_dense = adata.X
        total_elements = X_dense.size
        zero_elements = np.sum(X_dense == 0)
        zero_rate = zero_elements / total_elements
    
    # organize the statistics result
    stats = {
        'dataset': dataset_name,
        'cont_mean': cont_mean,
        'cont_var': cont_var,
        'gene_number': n_genes,
        'zero_rate': float(zero_rate)
    }
    
    print(f"  - gene number: {n_genes:,}")
    print(f"  - cont mean: {cont_mean:.2f}, cont variance: {cont_var:.2f}")
    print(f"  - zero rate: {zero_rate:.4f}")
    
    return stats

def save_results(stats, saved_path, dataset_name):
    """保存结果到文件"""
    # 保存CSV格式的汇总结果（用于后续汇总）
    summary_stats = {
        'dataset': stats['dataset'],
        'cont mean': stats['cont_mean'],
        'cont variance': stats['cont_var'],
        'gene number': stats['gene_number'],
        'zero rate': stats['zero_rate']
    }
    
    summary_df = pd.DataFrame([summary_stats])
    summary_df.to_csv(f"{saved_path}/{dataset_name}_summary.csv", index=False, encoding='utf-8-sig')
    
    print(f"  saved result file: {dataset_name}_summary.csv")

def load_and_process_data(data_path, dataset_name, result_path, top_genes=100):
    """加载并处理单个数据集的完整流程"""
    print(f"start processing dataset: {dataset_name}")
    print("="*60)
    
    # 创建结果目录
    os.makedirs(result_path, exist_ok=True)
    
    # 加载数据
    print("1. loading data...")
    adata = sc.read_h5ad(data_path)
    print(f"   original data shape: {adata.shape}")
    
    # 提取counts数据
    if 'counts' in adata.layers:
        print("2. extracting counts data...")
        adata = anndata.AnnData(
            X=adata.layers["counts"].copy(),
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        print(f"   extracted data shape: {adata.shape}")
    
    # 两步筛选：第一步筛掉缺失率大于80%的基因，第二步进行高变基因筛选
    print("3. two-step gene selection:")
    print("   step 1: filtering genes with missing rate > 80%...")
    
    # 第一步：计算每个基因的缺失率并筛选
    if hasattr(adata.X, 'toarray'):
        # 稀疏矩阵
        gene_missing_rates = 1 - np.array(adata.X.astype(bool).sum(axis=0)).flatten() / adata.shape[0]
    else:
        # 密集矩阵
        gene_missing_rates = np.sum(adata.X == 0, axis=0) / adata.shape[0]
    
    # 筛选缺失率<=80%的基因
    missing_rate_threshold = 0.8
    valid_genes_mask = gene_missing_rates <= missing_rate_threshold
    
    print(f"   original genes: {adata.shape[1]:,}")
    print(f"   genes with missing rate <= {missing_rate_threshold}: {np.sum(valid_genes_mask):,}")
    print(f"   filtered out {np.sum(~valid_genes_mask):,} genes")
    
    # 应用基因筛选
    adata = adata[:, valid_genes_mask]
    print(f"   after missing rate filtering: {adata.shape}")
    
    # 第二步：高变基因筛选（保持原始数据）
    print(f"   step 2: selecting top {top_genes} highly variable genes (keeping raw data)...")
    
    # 保存原始X到raw
    adata.raw = adata
    
    # 高变基因筛选
    sc.pp.highly_variable_genes(adata, n_top_genes=min(top_genes, adata.shape[1]), flavor="seurat_v3")
    adata = adata[:, adata.var.highly_variable]
    print(f"   after HVG selection: {adata.shape}")
    print(f"   final selected genes: {adata.shape[1]} (using raw counts data)")
    
    # 计算统计量
    print("4. calculating statistics...")
    stats = calculate_dataset_statistics(adata, dataset_name)
    
    # 保存结果
    print("5. saving results...")
    save_results(stats, result_path, dataset_name)
    
    print("="*60)
    print(f"✅ {dataset_name} processing completed!")
    print("="*60)
    
    return stats
