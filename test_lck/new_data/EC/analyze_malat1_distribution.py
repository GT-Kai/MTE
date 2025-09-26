#!/usr/bin/env python3
"""
MALAT1基因表达分布分析脚本

分析MALAT1基因在M1和M2数据中的表达分布情况，
为后续可视化染色提供数据洞察。
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import sys
from pathlib import Path

# 添加项目根路径
project_root = Path(__file__).parent.parent.parent.parent  # 回到dmtme4cellmerge根目录
sys.path.insert(0, str(project_root))

print(f"📁 项目根目录: {project_root}")
print(f"📁 当前工作目录: {os.getcwd()}")
print(f"📁 Python路径: {sys.path[:3]}...")  # 显示前3个路径

# 导入数据模块
try:
    from datamodel.datamodel_Y_EC import M1M2DataModule
    print("✅ 成功导入数据模块")
except ImportError as e:
    print(f"❌ 导入数据模块失败: {e}")
    print("💡 请检查当前目录和项目结构")
    # 尝试备用导入路径
    try:
        sys.path.insert(0, os.getcwd())
        from datamodel.datamodel_Y_EC import M1M2DataModule
        print("✅ 使用备用路径成功导入")
    except ImportError:
        print("❌ 备用路径也失败，请手动检查路径")
        sys.exit(1)


def find_malat1_gene_index(gene_names, target_gene='MALAT1'):
    """
    查找目标基因在基因列表中的索引
    
    Args:
        gene_names: 基因名称列表
        target_gene: 目标基因名称
    
    Returns:
        int: 基因索引，如果未找到返回-1
    """
    if gene_names is None:
        return -1
    
    target_indices = []
    for i, gene_name in enumerate(gene_names):
        if target_gene.upper() in str(gene_name).upper():
            target_indices.append(i)
    
    if len(target_indices) > 0:
        print(f"✅ 找到{target_gene}基因:")
        for idx in target_indices:
            print(f"   索引: {idx}, 基因名: {gene_names[idx]}")
        return target_indices[0]  # 返回第一个匹配的
    else:
        print(f"❌ 未找到{target_gene}基因")
        return -1


def analyze_gene_distribution(expression_data, gene_name="MALAT1", modality=""):
    """
    分析基因表达分布
    
    Args:
        expression_data: 基因表达数据 (n_samples,)
        gene_name: 基因名称
        modality: 模态名称 (M1/M2)
    
    Returns:
        dict: 统计信息字典
    """
    data = expression_data.flatten()
    
    # 基本统计信息
    stats = {
        'count': len(data),
        'min': data.min(),
        'max': data.max(),
        'mean': data.mean(),
        'std': data.std(),
        'median': np.median(data),
        'q25': np.percentile(data, 25),
        'q75': np.percentile(data, 75),
        'q95': np.percentile(data, 95),
        'q99': np.percentile(data, 99),
        'zero_ratio': (data == 0).mean(),
        'positive_ratio': (data > 0).mean(),
    }
    
    # 打印统计信息
    print(f"\n{'='*50}")
    print(f"{modality} {gene_name}基因表达分布统计")
    print(f"{'='*50}")
    print(f"样本数量:     {stats['count']:,}")
    print(f"表达范围:     [{stats['min']:.6f}, {stats['max']:.6f}]")
    print(f"均值:         {stats['mean']:.6f}")
    print(f"标准差:       {stats['std']:.6f}")
    print(f"中位数:       {stats['median']:.6f}")
    print(f"25%分位数:    {stats['q25']:.6f}")
    print(f"75%分位数:    {stats['q75']:.6f}")
    print(f"95%分位数:    {stats['q95']:.6f}")
    print(f"99%分位数:    {stats['q99']:.6f}")
    print(f"零值比例:     {stats['zero_ratio']:.2%}")
    print(f"正值比例:     {stats['positive_ratio']:.2%}")
    
    # 检查数据分布特征
    if stats['zero_ratio'] > 0.5:
        print("⚠️  数据非常稀疏 (>50%零值)")
    elif stats['zero_ratio'] > 0.2:
        print("⚠️  数据较为稀疏 (>20%零值)")
    
    if stats['max'] / stats['mean'] > 100:
        print("⚠️  存在极值，建议使用log变换")
    
    if stats['std'] / stats['mean'] > 2:
        print("⚠️  数据变异度很大，建议标准化")
    
    return stats


def plot_distribution(expression_data_m1, expression_data_m2, gene_name="MALAT1", save_path="malat1_distribution.png"):
    """
    绘制基因表达分布图
    
    Args:
        expression_data_m1: M1模态的基因表达数据
        expression_data_m2: M2模态的基因表达数据
        gene_name: 基因名称
        save_path: 保存路径
    """
    # 设置绘图风格
    plt.style.use('default')
    sns.set_palette("husl")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{gene_name}基因表达分布分析', fontsize=16, fontweight='bold')
    
    # 准备数据
    data_m1 = expression_data_m1.flatten()
    data_m2 = expression_data_m2.flatten()
    
    # 1. 原始分布直方图
    axes[0, 0].hist(data_m1, bins=50, alpha=0.7, label='M1', color='blue', density=True)
    axes[0, 0].hist(data_m2, bins=50, alpha=0.7, label='M2', color='red', density=True)
    axes[0, 0].set_title('原始表达量分布')
    axes[0, 0].set_xlabel('表达量')
    axes[0, 0].set_ylabel('密度')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Log变换后分布
    log_data_m1 = np.log1p(data_m1)
    log_data_m2 = np.log1p(data_m2)
    axes[0, 1].hist(log_data_m1, bins=50, alpha=0.7, label='M1', color='blue', density=True)
    axes[0, 1].hist(log_data_m2, bins=50, alpha=0.7, label='M2', color='red', density=True)
    axes[0, 1].set_title('Log(x+1)变换后分布')
    axes[0, 1].set_xlabel('Log(表达量+1)')
    axes[0, 1].set_ylabel('密度')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Box plot
    box_data = [data_m1[data_m1 > 0], data_m2[data_m2 > 0]]  # 只显示非零值
    axes[0, 2].boxplot(box_data, labels=['M1', 'M2'])
    axes[0, 2].set_title('箱线图 (仅非零值)')
    axes[0, 2].set_ylabel('表达量')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 累积分布函数
    axes[1, 0].hist(data_m1, bins=100, cumulative=True, alpha=0.7, label='M1', color='blue', density=True)
    axes[1, 0].hist(data_m2, bins=100, cumulative=True, alpha=0.7, label='M2', color='red', density=True)
    axes[1, 0].set_title('累积分布函数')
    axes[1, 0].set_xlabel('表达量')
    axes[1, 0].set_ylabel('累积概率')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 分位数图
    percentiles = np.arange(0, 101, 5)
    q_m1 = np.percentile(data_m1, percentiles)
    q_m2 = np.percentile(data_m2, percentiles)
    axes[1, 1].plot(percentiles, q_m1, 'o-', label='M1', color='blue', markersize=4)
    axes[1, 1].plot(percentiles, q_m2, 'o-', label='M2', color='red', markersize=4)
    axes[1, 1].set_title('分位数图')
    axes[1, 1].set_xlabel('分位数 (%)')
    axes[1, 1].set_ylabel('表达量')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 零值vs非零值比例
    zero_ratios = [(data_m1 == 0).mean(), (data_m2 == 0).mean()]
    nonzero_ratios = [1 - r for r in zero_ratios]
    
    x = ['M1', 'M2']
    width = 0.35
    axes[1, 2].bar(x, zero_ratios, width, label='零值', color='lightcoral')
    axes[1, 2].bar(x, nonzero_ratios, width, bottom=zero_ratios, label='非零值', color='lightblue')
    axes[1, 2].set_title('零值vs非零值比例')
    axes[1, 2].set_ylabel('比例')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, (zero, nonzero) in enumerate(zip(zero_ratios, nonzero_ratios)):
        axes[1, 2].text(i, zero/2, f'{zero:.1%}', ha='center', va='center', fontweight='bold')
        axes[1, 2].text(i, zero + nonzero/2, f'{nonzero:.1%}', ha='center', va='center', fontweight='bold')
    
    plt.tight_layout()
    
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 分布图已保存到: {save_path}")
    
    return fig


def main():
    """主函数"""
    print("🔬 开始分析MALAT1基因表达分布...")
    
    # 初始化数据模块
    try:
        # 根据您的实际配置调整参数
        datamodule = M1M2DataModule(
            data_path="/zangzelin/data",  # 根据实际路径调整
            batch_size=1000,  # 使用较大的batch_size加快分析
            sample_data_size_m1=60000,
            sample_data_size_m2=80000,
            top_genes_m1=200,
            top_genes_m2=500,
        )
        
        # 加载数据
        print("📥 正在加载数据...")
        datamodule.setup(stage='fit')  # 指定stage参数
        
        # 获取验证数据加载器
        val_loader = datamodule.val_dataloader()
        
        # 收集所有数据
        all_data_m1 = []
        all_data_m2 = []
        
        print("🔄 正在收集数据...")
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx % 10 == 0:
                print(f"   处理批次 {batch_idx}...")
            
            data_m1 = batch["data_input_item"].cpu().numpy()
            data_m2 = batch["data_input_item_m2"].cpu().numpy()
            
            all_data_m1.append(data_m1)
            all_data_m2.append(data_m2)
            
            # 为了演示，只处理前50个batch
            if batch_idx >= 50:
                break
        
        # 拼接数据
        all_data_m1 = np.concatenate(all_data_m1, axis=0)
        all_data_m2 = np.concatenate(all_data_m2, axis=0)
        
        print(f"✅ 数据收集完成:")
        print(f"   M1数据形状: {all_data_m1.shape}")
        print(f"   M2数据形状: {all_data_m2.shape}")
        
        # 查找MALAT1基因索引
        gene_names_m1 = getattr(datamodule, 'highly_variable_gene_names_m1', None)
        gene_names_m2 = getattr(datamodule, 'highly_variable_gene_names_m2', None)
        
        print(f"\n🧬 查找MALAT1基因...")
        malat1_idx_m1 = find_malat1_gene_index(gene_names_m1, 'MALAT1')
        malat1_idx_m2 = find_malat1_gene_index(gene_names_m2, 'MALAT1')
        
        # 提取MALAT1表达数据
        if malat1_idx_m1 >= 0:
            malat1_data_m1 = all_data_m1[:, malat1_idx_m1]
        else:
            print("⚠️ M1中未找到MALAT1，使用第一个基因")
            malat1_data_m1 = all_data_m1[:, 0]
            
        if malat1_idx_m2 >= 0:
            malat1_data_m2 = all_data_m2[:, malat1_idx_m2]
        else:
            print("⚠️ M2中未找到MALAT1，使用第一个基因")
            malat1_data_m2 = all_data_m2[:, 0]
        
        # 分析分布
        stats_m1 = analyze_gene_distribution(malat1_data_m1, "MALAT1", "M1")
        stats_m2 = analyze_gene_distribution(malat1_data_m2, "MALAT1", "M2")
        
        # 绘制分布图
        fig = plot_distribution(malat1_data_m1, malat1_data_m2, "MALAT1", "malat1_distribution_analysis.png")
        
        # 提供建议
        print(f"\n{'='*60}")
        print("💡 数据处理建议:")
        print(f"{'='*60}")
        
        # 根据数据特征提供建议
        max_zero_ratio = max(stats_m1['zero_ratio'], stats_m2['zero_ratio'])
        max_cv = max(stats_m1['std']/stats_m1['mean'], stats_m2['std']/stats_m2['mean'])
        max_range_ratio = max(stats_m1['max']/stats_m1['mean'], stats_m2['max']/stats_m2['mean'])
        
        if max_zero_ratio > 0.3:
            print("📝 1. 数据稀疏度较高，建议使用log(x+1)变换处理零值")
        
        if max_range_ratio > 50:
            print("📝 2. 存在明显极值，强烈建议log变换")
        
        if max_cv > 2:
            print("📝 3. 数据变异度大，建议Z-score标准化")
        
        if max_zero_ratio < 0.1 and max_cv < 1.5:
            print("📝 数据分布相对良好，可以直接使用或简单标准化")
        
        print("\n🎨 推荐的可视化方案:")
        if max_zero_ratio > 0.2 or max_range_ratio > 20:
            print("   使用 log(x+1) + Z-score 标准化")
        elif max_cv > 1.5:
            print("   使用 Z-score 标准化")
        else:
            print("   可以直接使用原始数据或简单的最小-最大标准化")
            
    except Exception as e:
        print(f"❌ 分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
