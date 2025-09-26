#!/usr/bin/env python3
"""
HUADA 数据集缓存管理工具
用于管理600K细胞的统一缓存文件，支持不同top_genes值的动态基因选择
预生成缓存：python test/step1/cache_utils.py pregenerate
"""

import os
import sys
import numpy as np

# 添加项目根目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from data_model.dataset_bio import HUADA_PBMC_M2_ALLDataset

def list_cache():
    """列出缓存文件信息"""
    print("=== HUADA 缓存文件状态 ===")
    
    cache_info = HUADA_PBMC_M2_ALLDataset.get_cache_info()
    
    if cache_info is None:
        print("❌ 缓存文件不存在")
        print("\n推荐操作：")
        print("1. 运行 'python test/step1/cache_utils.py pregenerate' 预生成缓存")
        print("2. 或直接运行 sweep，首个任务会自动生成缓存")
    else:
        print("✅ 缓存文件已存在")
        print(f"📁 文件数量: {len(cache_info['files'])}")
        print(f"💾 总大小: {cache_info['total_size_mb']:.1f} MB")
        print(f"📄 数据文件: {cache_info['data_file']}")
        print("\n说明: 600K细胞×36K基因的完整缓存，支持所有top_genes配置")

def clear_cache():
    """清理缓存文件"""
    print("=== 清理 HUADA 缓存文件 ===")
    
    # 创建临时实例用于清理
    dataset = HUADA_PBMC_M2_ALLDataset(top_genes=2000, use_cache=True)
    dataset.clear_cache()
    print("✅ 缓存文件已清理")

def pregenerate_cache():
    """预生成缓存文件"""
    print("=== 预生成 HUADA 缓存文件 ===")
    print("正在处理原始数据...")
    
    # 使用任意top_genes值创建数据集实例（实际会保存完整数据）
    dataset = HUADA_PBMC_M2_ALLDataset(top_genes=2000, use_cache=True)
    
    # 触发数据加载，如果缓存不存在会自动生成
    try:
        data, label = dataset.load_data(data_path="", train=True, filter=True)
        print(f"✅ 缓存生成成功！")
        print(f"📊 数据形状: {data.shape} (当前top_genes=2000的结果)")
        print(f"🏷️  标签数量: {len(label)}")
        print(f"🧬 细胞类型: {len(dataset.unique_cell_types)}种")
        
        # 显示缓存信息
        print("\n" + "="*50)
        list_cache()
        
    except Exception as e:
        print(f"❌ 缓存生成失败: {e}")

def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法:")
        print("  python test/step1/cache_utils.py list         # 查看缓存状态")
        print("  python test/step1/cache_utils.py clear        # 清理缓存")
        print("  python test/step1/cache_utils.py pregenerate  # 预生成缓存")
        return
    
    command = sys.argv[1].lower()
    
    if command == 'list':
        list_cache()
    elif command == 'clear':
        clear_cache()
    elif command == 'pregenerate':
        pregenerate_cache()
    else:
        print(f"未知命令: {command}")
        print("支持的命令: list, clear, pregenerate")

if __name__ == "__main__":
    main() 