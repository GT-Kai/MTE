import scanpy as sc

adata_raw = sc.read_h5ad("/zangzelin/data/qced/cellbin_ed.h5ad")

print(adata_raw.shape)







