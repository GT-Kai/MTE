import pandas as pd
import os

def load_all_summaries(result_path):
    """加载所有数据集的汇总结果"""
    print("1. loading the analysis results of each dataset...")
    
    datasets = ['raw', 'C1', 'K4', 'K5', 'EC']
    all_stats = []
    
    for dataset in datasets:
        summary_file = f"{result_path}/{dataset}_summary.csv"
        if os.path.exists(summary_file):
            df = pd.read_csv(summary_file)
            all_stats.append(df)
            print(f"   ✓ loaded {dataset} dataset results")
        else:
            print(f"   ✗ not found {dataset} dataset result file: {summary_file}")
    
    if not all_stats:
        raise FileNotFoundError("not found any dataset result file, please run the data processing scripts first")
    
    # 合并所有统计结果
    combined_stats = pd.concat(all_stats, ignore_index=True)
    print(f"   📊 loaded {len(combined_stats)} datasets results")
    
    return combined_stats



def main():

    result_path = "/ssdwork/zangzelin/lck/zzl/dmtme4cellmerge/test_lck/new_data/result"
    
    print("start summarizing the analysis results of all datasets...")
    print("="*80)
    
    try:
        # 1. loading all summary results
        combined_stats = load_all_summaries(result_path)
        
        # 2. save the merged statistics table
        combined_stats.to_csv(f"{result_path}/final_statistics.csv", index=False, encoding='utf-8-sig')
        combined_stats.to_excel(f"{result_path}/final_statistics.xlsx", index=False)
        print("2. saved the merged statistics table")
        
        # 3. display the result summary
        print("\n" + "="*80)
        print("✅ summarizing analysis completed!")
        print(f"📁 result saved path: {result_path}")
        print("\n📊 statistics result table:")
        print("="*80)
        print(combined_stats.to_string(index=False, float_format='%.4f'))
        
        print("\n📈 generated files:")
        print("  - final_statistics.csv: CSV format statistics table")
        print("  - final_statistics.xlsx: Excel format statistics table")
        print("="*80)
        
    except Exception as e:
        print(f"❌ error during summarizing analysis: {e}")
        print("please ensure that all data processing scripts have been run (process_*.py)")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
