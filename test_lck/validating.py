import torch
import numpy as np
from model.DMT_Align import DMTEVT_model
from call_backs.visualize_results_m1m2 import WandbSignalPlotCallback

def infer_and_vis(ckpt_path, config_path, sample_data_size=60000, top_genes_m1=200, use_cache=True):
    # ===== 1. 读取模型配置和权重 =====
    import yaml
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    model_args = config['model']['init_args']
    model = DMTEVT_model(**model_args)
    state = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state['state_dict'])
    model.eval().cuda()

    # ===== 2. 加载和预处理推理数据 =====
    # ⬇️ 替换成你的数据加载类名和路径！
    from datamodel.M1M2datamodel_bin20 import M1M2DataModule  # 你的数据处理类
    data_class = M1M2DataModule(use_cache=use_cache)
    X_pca, X_gene, LABEL, highly_variable_gene_names = data_class.load_data_m1(
        data_path="/zangzelin/data/huada_pbmc_bin20/huada_pbmc_bin20_m1.h5ad",
        sample_data_size=sample_data_size,
        top_genes_m1=top_genes_m1
    )
    tensor_data = torch.tensor(X_gene, dtype=torch.float32).cuda()

    # ===== 3. 推理，特征抽取 =====
    with torch.no_grad():
        _, _, lat_vis, _ = model(tensor_data, tau=10)
        vis_feat = lat_vis.cpu().numpy()

    # ===== 4. 可视化（用真实label） =====
    callback = WandbSignalPlotCallback()
    fig, path = callback.plot_scatter(vis_feat, LABEL)
    print("Scatter plot saved to:", path)

    # ===== 5. 可选：TSNE可视化 =====
    try:
        from sklearn.manifold import TSNE
        tsne_proj = TSNE(n_components=2, random_state=42).fit_transform(vis_feat)
        fig_tsne, path_tsne = callback.plot_scatter(tsne_proj, LABEL)
        print("TSNE plot saved to:", path_tsne)
    except Exception as e:
        print("TSNE skipped:", e)

if __name__ == '__main__':
    infer_and_vis(
        ckpt_path="zzl_checkpoints/huada_pbmc_bin20/checkpoints/epoch=599-step=10000.ckpt",
        config_path="conf/step1/m1m2_zzl_bin20.yaml",
        sample_data_size=60000,
        top_genes_m1=200,
        use_cache=True
    )
