import scanpy as sc
import anndata
import numpy as np
import matplotlib.pyplot as plt

adata_bin20 = sc.read_h5ad("/zangzelin/data/qced/bin20_ed.h5ad")
adata_bin50 = sc.read_h5ad("/zangzelin/data/qced/bin50_ed.h5ad")

adata_bin20 = anndata.AnnData(
    X=adata_bin20.layers["counts"].copy(),
    obs=adata_bin20.obs.copy(),
    var=adata_bin20.var.copy(),
)
# del adata.obsm['X_pca']
# import pdb; pdb.set_trace()

conts = adata_bin20.X.sum(axis=1)
# mask_counts = (conts < 1500) & (conts > 800)
adata_bin20 = adata_bin20.copy()
conts = adata_bin20.X.sum(axis=1)

plt.figure(figsize=(10, 6))
plt.hist(conts, bins=60, edgecolor="black")
plt.title("Histogram of conts")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.savefig("bin20_conts_histogram.png")

conts = adata_bin50.X.sum(axis=1)
# mask_counts = (conts < 1500) & (conts > 800)
adata_bin50 = adata_bin50.copy()
conts = adata_bin50.X.sum(axis=1)

plt.figure(figsize=(10, 6))
plt.hist(conts, bins=60, edgecolor="black")
plt.title("Histogram of conts")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.savefig("bin50_conts_histogram.png")
