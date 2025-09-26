import plotly.express as px
import pandas as pd
import numpy as np
import joblib
import os
import dash
from dash import dcc, html, Input, Output
import argparse
import tempfile
import subprocess
import sys
import multiprocessing

def run_dash_app(vis_data, labels_data, output_path):
    """
    运行Dash应用进行交互式点选择
    
    参数:
        vis_data (np.array): 2D可视化数据，形状为(N, 2)
        labels_data (np.array): 标签数据，形状为(N,)
        output_path (str): 保存选中索引的文件路径
    """
    # 创建DataFrame
    df = pd.DataFrame({
        'x': vis_data[:, 0],
        'y': vis_data[:, 1],
        'label': labels_data
    })
    
    app = dash.Dash(__name__)
    
    fig = px.scatter(df, x='x', y='y', color='label')
    fig.update_layout(dragmode='lasso', title='选择要删除的噪声点')
    
    app.layout = html.Div([
        dcc.Graph(
            id='scatter-plot',
            figure=fig,
            config={'displayModeBar': True}
        ),
        html.Pre(id='selected-info'),
        html.Button('保存选择', id='save-button', n_clicks=0),
        html.Div(id='dummy-div', style={'display': 'none'})
    ])
    
    selected_indices = []
    
    @app.callback(
        Output('selected-info', 'children'),
        Input('scatter-plot', 'selectedData')
    )
    def display_selected_data(selectedData):
        if selectedData is None:
            return "未选择任何点"
        
        nonlocal selected_indices
        selected_indices = [point["pointIndex"] for point in selectedData["points"]]
        return f"已选择 {len(selected_indices)} 个点。点击'保存选择'按钮确认。"
    
    @app.callback(
        Output('dummy-div', 'children'),
        Input('save-button', 'n_clicks'),
        prevent_initial_call=True
    )
    def save_selection(n_clicks):
        if n_clicks > 0:
            # 过滤掉超出范围的索引
            n_points = len(df)
            valid_indices = [idx for idx in selected_indices if 0 <= idx < n_points]
            if len(valid_indices) != len(selected_indices):
                print(f"⚠️ Warning: {len(selected_indices) - len(valid_indices)} indices are out of range and have been removed")
            
            np.save(output_path, np.array(valid_indices))
            # 保存后立即退出进程
            os._exit(0)
        return dash.no_update
    
    print("启动Dash应用进行交互式选择...")
    app.run(debug=True, use_reloader=False, port=8051)

def run_dash_app_in_process(vis_data, labels_data, output_path):
    # 这个函数在子进程中运行
    run_dash_app(vis_data, labels_data, output_path)

def select_points_with_dash(vis_data, labels_data, cache_path, original_h5ad_path):
    """
    使用Dash应用选择噪声点并处理去噪
    
    参数:
        vis_data (np.array): 2D可视化数据，形状为(N, 2)
        labels_data (np.array): 标签数据，形状为(N,)
        cache_path (str): 原始缓存文件路径
        original_h5ad_path (str): 原始h5ad文件路径
    """
    # 创建临时文件保存选择的索引
    temp_output = tempfile.mktemp(suffix='.npy')
    
    # 创建子进程运行Dash应用
    p = multiprocessing.Process(target=run_dash_app_in_process, args=(vis_data, labels_data, temp_output))
    p.start()
    p.join()  # 等待子进程结束

    # 然后检查临时文件是否存在
    if os.path.exists(temp_output):
        selected_indices = np.load(temp_output)
        print(f"接收到 {len(selected_indices)} 个索引")
        
        # 删除噪声点
        clean_cache_path, clean_h5ad_path = remove_noise_from_cache(
            cache_path, selected_indices, original_h5ad_path
        )
        print(f"已从缓存中删除 {len(selected_indices)} 个噪声点")
        print(f"清理后的缓存数据: {clean_cache_path}")
        print(f"清理后的h5ad文件: {clean_h5ad_path}")
        
        # 清理临时文件
        os.remove(temp_output)
    else:
        print("未找到选择结果文件，跳过删除操作")

def remove_noise_from_cache(cache_path, noise_index_in_vis, original_h5ad_path):
    """
    从缓存文件和原始h5ad文件中删除选中的噪声点
    
    参数:
        cache_path (str): 原始缓存文件路径
        noise_index_in_vis (list): 要删除的点的索引列表
        original_h5ad_path (str): 原始h5ad文件路径
    """
    # 加载缓存数据
    loaded_data = joblib.load(cache_path)
    
    # 处理不同格式的缓存
    if len(loaded_data) == 5:
        _, X_top_genes, LABEL, _, full_original_indices = loaded_data
    elif len(loaded_data) == 4:
        _, X_top_genes, LABEL, full_original_indices = loaded_data
    else:
        raise ValueError(f"Unexpected cache format with {len(loaded_data)} items")
    
    # 使用完整原始索引
    n_points = len(full_original_indices)
    valid_indices = [idx for idx in noise_index_in_vis if 0 <= idx < n_points]
    
    if len(valid_indices) != len(noise_index_in_vis):
        print(f"⚠️ 过滤无效索引: {len(noise_index_in_vis) - len(valid_indices)}个")
    
    indices_to_remove = full_original_indices[valid_indices]
    
    # 创建掩码，保留未被选中的点
    mask = np.ones(X_top_genes.shape[0], dtype=bool)
    mask[noise_index_in_vis] = False
    
    # 应用掩码
    X_top_genes_clean = X_top_genes[mask]
    LABEL_clean = LABEL[mask]
    
    # 生成清理后的缓存文件名
    base_name, ext = os.path.splitext(cache_path)
    clean_cache_path = f"{base_name}_cleaned{ext}"
    
    # 保存清理后的数据
    joblib.dump((X_top_genes_clean, LABEL_clean), clean_cache_path)
    print(f"已保存清理后的缓存数据到: {clean_cache_path}")
    print(f"原始数据点: {len(X_top_genes)}，清理后数据点: {len(X_top_genes_clean)}")
    
    # ===== 处理原始h5ad文件 =====
    import scanpy as sc
    import anndata
    
    # 加载原始h5ad文件
    print(f"加载原始h5ad文件: {original_h5ad_path}")
    adata_raw = sc.read_h5ad(original_h5ad_path)
    
    # 获取要删除的原始索引
    # 添加边界检查，确保索引在有效范围内
    valid_indices = [idx for idx in noise_index_in_vis if 0 <= idx < len(full_original_indices)]
    
    if len(valid_indices) != len(noise_index_in_vis):
        invalid_count = len(noise_index_in_vis) - len(valid_indices)
        print(f"⚠️ 警告: 发现 {invalid_count} 个无效索引，已自动过滤")
    
    indices_to_remove = full_original_indices[valid_indices]
    
    # 创建保留样本的掩码
    adata_mask = np.ones(adata_raw.n_obs, dtype=bool)
    adata_mask[indices_to_remove] = False
    
    # 应用掩码
    adata_clean = adata_raw[adata_mask, :].copy()
    
    # 生成清理后的h5ad文件名
    h5ad_base, h5ad_ext = os.path.splitext(original_h5ad_path)
    clean_h5ad_path = f"{h5ad_base}_cleaned{h5ad_ext}"
    
    # 保存清理后的h5ad文件
    adata_clean.write(clean_h5ad_path)
    print(f"已保存清理后的h5ad文件到: {clean_h5ad_path}")
    print(f"原始细胞数: {adata_raw.n_obs}，清理后细胞数: {adata_clean.n_obs}")
    
    return clean_cache_path, clean_h5ad_path

# 添加命令行接口
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='运行噪声点选择Dash应用')
    parser.add_argument('--data', type=str, required=True, help='数据文件路径')
    parser.add_argument('--labels', type=str, required=True, help='标签文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出文件路径')
    parser.add_argument('--cache', type=str, required=True, help='原始缓存文件路径')
    parser.add_argument('--original_h5ad', type=str, required=True, help='原始h5ad文件路径')
    
    args = parser.parse_args()
    
    # 加载数据
    vis_data = np.load(args.data)
    labels_data = np.load(args.labels)
    
    # 运行选择和处理
    select_points_with_dash(vis_data, labels_data, args.cache, args.original_h5ad)