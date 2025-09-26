import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_utils import load_and_process_data

def main():
    # 数据路径配置
    data_path = "/zangzelin/data/huada/02.result/Y01804K5_QCed/Y01804K5_qced.h5ad"
    dataset_name = "K5"
    result_path = "/ssdwork/zangzelin/lck/zzl/dmtme4cellmerge/test_lck/new_data/result"
    top_genes = 100  # 筛选top 100高变基因
    
    # 处理数据
    stats = load_and_process_data(data_path, dataset_name, result_path, top_genes)
    
    # 输出关键信息
    print(f"\n📊 {dataset_name} dataset key metrics:")
    print(f"  gene number: {stats['gene_number']:,}")
    print(f"  cont mean: {stats['cont_mean']:.2f}")
    print(f"  cont variance: {stats['cont_var']:.2f}")
    print(f"  zero rate: {stats['zero_rate']:.4f}")

if __name__ == "__main__":
    main()
