import numpy as np
import torch
import scanpy as sc
import scipy.sparse as sp
import pandas as pd
from pandas import value_counts
from sympy.stats.sampling.sample_scipy import scipy
from tifffile import imread
from scipy.sparse import issparse
import stlearn as st
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter, ImageDraw
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import pickle
import anndata as ad
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
import torch
import os
import TESLA
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import math
import celltypist
from scipy import ndimage
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
import h5py
import matplotlib as mpl
import re
mpl.rcParams['figure.dpi'] = 300
mpl.rcParams['savefig.dpi'] = 300
mpl.rcParams['font.family'] = 'Arial'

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


def compute_dist(path):
    df = pd.read_csv(path, sep="\\\\t", header=0,
                     index_col=0)  # , names=["id", "x", "y"]


    coords = df[["x", "y"]].values

    nbrs = NearestNeighbors(n_neighbors=2).fit(coords)
    distances, indices = nbrs.kneighbors(coords)

    nearest_distances = distances[:, 1]

    ## show
    # plt.hist(nearest_distances, bins=50)
    # plt.xlabel("Nearest Neighbor Distance")
    # plt.ylabel("Count")
    # plt.title("Distribution of Spot-to-Spot Distance")
    # plt.show()

    mean_spacing = np.median(nearest_distances)

    estimated_diameter = mean_spacing / 1.41#visium

    print(f"Estimated Spot distance: {mean_spacing:.2f}")
    print(f"Estimated Spot Diameter: {estimated_diameter:.2f}")


def pickle_to_adata(prefix):
    gene_names = read_lines(f'{prefix}gene-names.txt')
    valid_cells = None
    cols = []
    for gene in gene_names:
        mask = load_image(f'{prefix}mask-small.png') > 0

        cnt = load_pickle(f'{prefix}outputs/cnts_super_HIPT/{gene}.pickle')
        cnt[~mask] = 0
        # count_matrix[gene] = cnt.reshape(-1)
        flat = cnt.reshape(-1)
        if valid_cells is None:
            valid_cells = mask.reshape(-1) > 0

        cols.append(sp.csr_matrix(flat[valid_cells]).T)

    X = sp.hstack(cols).tocsr()

    adata = ad.AnnData(X=X)
    adata.obs_names = [f"cell_{i}" for i in range(X.shape[0])]
    adata.var_names = gene_names
    coords = np.column_stack(np.where(mask))
    adata.obs[['y', 'x']] = pd.DataFrame(coords, index=adata.obs_names)

    outdir = f'{prefix}analysis/'
    os.makedirs(outdir, exist_ok=True)
    adata.write(f"{outdir}/adata.h5ad")#for clustering
    print("adata done\n")

def show_specific_cluster(adata, prefix):
    slice_img = Image.open(f"{prefix}he_rescaled.png")
    selected_clusters = ['3', '9']#, '6', '7', '8'
    adata_sub = adata[adata.obs['kmeans_cluster'].isin(selected_clusters)]
    #
    plt.figure(figsize=(10, 8))
    plt.imshow(slice_img)

    # cluster id
    clusters = adata_sub.obs['kmeans_cluster'].astype(str)

    cluster_ids = adata.obs['kmeans_cluster'].cat.categories
    cluster_colors = adata.uns['kmeans_cluster_colors']
    color_map = dict(zip(cluster_ids, cluster_colors)) # dict: cluster -> color

    point_colors = clusters.map(color_map)

    sc = plt.scatter(
        adata_sub.obs['x'],
        adata_sub.obs['y'],
        c=point_colors,
        s=5
    )

    handles = [
        plt.Line2D([0], [0], marker='o', color='w', label=cl, markerfacecolor=color_map[cl],
                   markersize=6)
        for cl in selected_clusters
    ]
    plt.legend(handles=handles, title="Cluster", loc="upper right", frameon=False)

    plt.gca().set_aspect('equal', adjustable='box')
    plt.axis('off')
    plt.title(f"Spatial Clustering: Cluster {selected_clusters}")
    plt.show()

def gene_search(target_gene, de_results):
    gene_names = de_results['names']  # shape: (n_genes, n_clusters)
    clusters = de_results['names'].dtype.names  # cluster ( '0', '1', '2')

    # 遍历每个 cluster
    for cluster in clusters:
        cluster = '0'
        deg_list = gene_names[cluster]  # DEG
        if target_gene in deg_list:
            index = list(deg_list).index(target_gene)
            print(f"✅ {target_gene} is in cluster {cluster}'s DEG list (rank: {index + 1})")
        else:
            print(f"❌ {target_gene} is NOT in cluster {cluster}'s DEG list")

def gene_search_GO(target_gene, outdir):
    for file in os.listdir(outdir):
        if file.startswith("GO_cluster_") and file.endswith(".csv"):
            match = re.search(r"GO_cluster_(\d+)\.csv", file)
            if match:
                cluster_id = int(match.group(1))
            else:
                continue

            file_path = os.path.join(outdir, file)
            try:
                df = pd.read_csv(file_path)

                # Find rows in the Genes column that contain the target gene
                gene_match_df = df[df['Genes'].str.contains(rf"\b{target_gene}\b", case=False, na=False)]
                if not gene_match_df.empty:
                    print(f"\n=== Cluster {cluster_id} ===")
                    print(gene_match_df[['Term', 'Adjusted P-value', 'Genes']])
            except Exception as e:
                print(f"Error reading {file}: {e}")

def expression_diff(prefix, alpha=6):#for alpha selected
    gene_data = pd.read_csv(f'{prefix}\cnts.tsv', sep='\t').drop(['spot'], axis=1).to_numpy()#Gene_Block
    gene_data = torch.tensor(gene_data, dtype=torch.float32)
    expr_mean = gene_data.mean(dim=1)
    expr_mean = (expr_mean - expr_mean.mean()) / expr_mean.std()
    expr_mean = expr_mean.sigmoid()
    expr_matrix = expr_mean.unsqueeze(1).repeat(1, expr_mean.shape[0])  # [N, N]
    expr_diff = expr_matrix - expr_matrix.T

    expr_boost = torch.sigmoid(alpha * expr_diff)

    range_diff = expr_boost.max() - expr_boost.min()
    print(f"expression_diff std: {expr_diff.std().item()}")
    print(f"expr_boost range: min={expr_boost.min().item():.4f}, max={expr_boost.max().item():.4f}, difference={range_diff.item():.4f}")
    return expr_diff

