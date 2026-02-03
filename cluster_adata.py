import numpy as np
import pandas as pd
import pickle
from sklearn.random_projection import SparseRandomProjection
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import SparseRandomProjection
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA  # 用于2D可视化
import seaborn as sns
import anndata as ad 
import scanpy as sc
import time
import scipy.sparse as sp
from PIL import Image
import gseapy as gp
import umap
import sys

def load_image(filename, verbose=True):
    img = Image.open(filename)
    img = np.array(img)
    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]  # remove alpha channel
    #if verbose:
        #print(f'Image loaded from {filename}')
    return img

def load_pickle(filename, verbose=True):
    with open(filename, 'rb') as file:
        x = pickle.load(file)
    #if verbose:
        #print(f'Pickle loaded from {filename}')
    return x

def read_lines(filename):
    with open(filename, 'r') as file:
        lines = [line.rstrip() for line in file]
    return lines

# 假设 gene_expr 是一个包含基因表达数据的 DataFrame
# 基因表达数据预处理

prefix = sys.argv[1]

slice_img = Image.open(f"{prefix}he_rescaled.png")

gene_names = read_lines(f'{prefix}gene-names.txt')
# valid_cells = None
# cols = []
# for gene in gene_names:
#     mask = load_image(f'{prefix}mask-small.png') > 0

#     #cnt = load_pickle(f'/data/guobaiyun/pythonproject/iStar/data/{dataset_name}/cnts-super/{gene}.pickle')
#     cnt = load_pickle(f'{prefix}outputs/cnts_super_HIPT/{gene}.pickle')#cnts-super/cnts_super_HIPT
#     #cnt = load_pickle(f'/data/guobaiyun/pythonproject/data/{dataset_name}/outs/pickle/{gene}.pickle')
#     cnt[~mask] = 0
#     # count_matrix[gene] = cnt.reshape(-1)
#     flat = cnt.reshape(-1)
#     if valid_cells is None:
#         valid_cells = mask.reshape(-1) > 0

#     cols.append(sp.csr_matrix(flat[valid_cells]).T)

# X = sp.hstack(cols).tocsr()

#         # 构建 AnnData 并写入 HDF5 文件
# adata = ad.AnnData(X=X)
# adata.obs_names = [f"cell_{i}" for i in range(X.shape[0])]
# adata.var_names = gene_names
# coords = np.column_stack(np.where(mask))
# adata.obs[['y', 'x']] = pd.DataFrame(coords, index=adata.obs_names)

# outdir = f'{prefix}analysis/'
# #outdir = f'/data/guobaiyun/pythonproject/data/{dataset_name}/outs/analysis/'
# #outdir = f'/data/guobaiyun/pythonproject/iStar/data/{dataset_name}/analysis/'
# adata.write(f"{outdir}/adata.h5ad")
# print("adata done\n")

outdir = f'{prefix}analysis/'
adata = sc.read_h5ad(f"{outdir}/adata.h5ad")

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()
sc.pp.scale(adata)
X = adata.X.toarray() if sp.issparse(adata.X) else adata.X

# 标准化
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# PCA 降维
start = time.time()
pca = PCA(n_components=50, random_state=42)
X_pca = pca.fit_transform(X)
end = time.time()
print(f"[1] PCA 降维时间：{end - start:.4f} 秒")

adata.obsm['X_pca'] = X_pca
#UMAP 降维
# start = time.time()
# sc.pp.neighbors(adata, use_rep='X_pca')
# sc.tl.umap(adata)
# end = time.time()
# print(f"[2] UMAP 降维时间：{end - start:.4f} 秒")
# start = time.time()
# umap_reducer = umap.UMAP(n_components=2, random_state=42)
# X_umap = umap_reducer.fit_transform(X_pca)
# end = time.time()
# print(f"[2] UMAP 降维时间：{end - start:.4f} 秒")

num = 4
# KMeans 聚类
start = time.time()
kmeans = KMeans(n_clusters=num, random_state=42)
labels = kmeans.fit_predict(X_pca)
end = time.time()
print(f"[3] KMeans 聚类时间：{end - start:.4f} 秒")

# 保存结果到 adata
# adata.obsm['X_umap_custom'] = X_umap
adata.obs['kmeans_cluster'] = labels.astype(str)



# UMAP 2D 可视化（仅用于聚类分布观察）
# plt.figure(figsize=(8, 6))
# plt.scatter(
#     X_umap[:, 0], X_umap[:, 1],
#     c=adata.obs['kmeans_cluster'].astype(int),
#     cmap='tab20', s=5
# )
# plt.title("UMAP Clustering Visualization")
# plt.xlabel("UMAP 1")
# plt.ylabel("UMAP 2")
# plt.colorbar(label='Cluster ID')
# plt.tight_layout()
# plt.show()

#sc.pl.umap(adata, color='kmeans_cluster', legend_loc='on data')
# 空间可视化
plt.figure(figsize=(8, 8))
plt.scatter(adata.obs['x'], adata.obs['y'], c=adata.obs['kmeans_cluster'].astype(int), cmap='tab20', s=5)#leiden
plt.gca().invert_yaxis()
plt.axis('equal')
plt.title("Spatial Clustering")
plt.xlabel("X")
plt.ylabel("Y")
plt.colorbar(label='Cluster ID')
plt.show()
print("clsuter done\n")
# outdir = ''
# adata.obs['cluster'] = adata.obs['leiden']
# adata.obs[['cluster']].to_csv(f"{outdir}/cell_clusters.csv")


#差异分析
sc.tl.rank_genes_groups(adata, groupby='kmeans_cluster', method='wilcoxon', n_genes=100)#leiden
sc.pl.rank_genes_groups(adata, n_genes=20, sharey=False)
de_results = adata.uns['rank_genes_groups']
groups = de_results['names'].dtype.names  # cluster labels
print("DE done\n")


# for cluster in groups:
#     top_genes = de_results['names'][cluster][:50].tolist()

#     try:
#         enr = gp.enrichr(
#             gene_list=top_genes,
#             gene_sets='GO_Biological_Process_2018',
#             organism='Human',
#             outdir=None,  # 不生成子文件夹
#             cutoff=0.05
#         )
#         # 保存 GO 富集结果
#         enr.results.to_csv(f"{outdir}/GO_cluster_{cluster}.csv", index=False)
#     except Exception as e:
#         print(f"GO enrichment failed for cluster {cluster}: {e}")

adata.write(f"{outdir}/adata_processed_kmeans_scscale{num}.h5ad")

