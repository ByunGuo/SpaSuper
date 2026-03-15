import os
import anndata
import numpy as np
import scanpy as sc
from spatialdata_io import visium_hd
import matplotlib.pyplot as plt
import pandas as pd
from scipy.sparse import issparse
from matplotlib.pyplot import rc_context
from scipy.spatial import KDTree
from pathlib import Path
from tifffile import imread

from scstGCN.Baselines.iStar.utils import read_lines

plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
os.environ['OPENBLAS_NUM_THREADS'] = '32'
sc.settings.set_figure_params(dpi=100, dpi_save=200, figsize=(5, 5), facecolor='white')

## 多样本数据读取
def load_visium_hd_data(path, bin_size=8):
    sdata = visium_hd(
        path=path,
        #dataset_id=sample_name,
        bin_size=bin_size,
        load_all_images=True,
        fullres_image_file=None
    )

    if bin_size == 8:
        adata = sdata.tables['square_008um']
    elif bin_size == 16:
        adata = sdata.tables['square_016um']

    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    return adata

def BasicFilter(adata,qc_min_genes=200,qc_min_cells=200,plot_show=False):
    """
    do basic filtering
    :param adata: adata object
    :param qc_min_genes: filter cell, which expresses genes number less than this paramters
    :param qc_min_cells: filter gene, which expressed in cells number less than this paramters
    :param plot_show: show the plot not not
    :return: adata object
    """
    sc.pl.highest_expr_genes(adata, n_top=20, save='_20TopGene.png' ,show=plot_show)

    print('Before filter, %d Cells, %d Genes' % (adata.shape))
    sc.pp.filter_cells(adata, min_genes=qc_min_genes)
    sc.pp.filter_genes(adata, min_cells=qc_min_cells)
    print('After filter, %d Cells, %d Genes' % (adata.shape))

    return adata

def data_qc(adata):
    adata = adata.copy()

    adata.var['mt'] = adata.var_names.str.upper().str.startswith('MT-')
    adata.var['ribo'] = adata.var_names.str.upper().str.startswith(("RPS","RPL"))
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)#Screening of potentially dead cells (excessive proportion of mitochondria)
    adata.obs['log10GenesPerUMI'] = np.log10(adata.obs['n_genes_by_counts']) / np.log10(adata.obs['total_counts'])
    sc.pl.violin(
        adata,
        ['n_genes_by_counts', 'total_counts', 'pct_counts_mt', 'log10GenesPerUMI'],
        #groupby='sample',
        jitter=False,
        rotation=90,
        multi_panel=True,
        show=False
    )

    return adata


def filter_by_quantile(adata, qt_min=0.05, qt_max=0.95):
    adata_list = []

    tmp = adata
    tmp = tmp[(tmp.obs['log10GenesPerUMI'] > 0.9) & (tmp.obs['log10GenesPerUMI'] < 0.99)]
    min_counts = int(np.quantile(tmp.obs['total_counts'], qt_min))
    max_counts = int(np.quantile(tmp.obs['total_counts'], qt_max))
    tmp = tmp[(tmp.obs['total_counts'] > min_counts) & (tmp.obs['total_counts'] < max_counts) & (
                tmp.obs['pct_counts_mt'] < 30)]

    sc.pl.violin(
        tmp,
        ['n_genes_by_counts', 'total_counts', 'pct_counts_mt', 'log10GenesPerUMI'],
        #groupby='sample',
        jitter=False,
        rotation=90,
        multi_panel=True,
        show=False
    )

    return tmp

def divide_genes_into_circles(cnts, locs, path, diameter, distance):
    import numpy as np
    import pandas as pd

    count_matrix = cnts
    spatial_matrix = locs#array_x, array_y, x, y

    gene_names = count_matrix.columns.tolist()
    gene_names.remove('cell')
    expression_matrix = count_matrix.drop(['cell'], axis=1).to_numpy()
    position_matrix = spatial_matrix.to_numpy()#.drop(['cell'], axis=1)

    valid_mask = (position_matrix[:, 2] >= 0) & (position_matrix[:, 3] >= 0)
    position_matrix = position_matrix[valid_mask]
    expression_matrix = expression_matrix[valid_mask]

    min_x, max_x = position_matrix[:, 2].min(), position_matrix[:, 2].max()
    min_y, max_y = position_matrix[:, 3].min(), position_matrix[:, 3].max()

    radius = diameter / 2.0

    #Generate the grid of the center point of the block
    x_centers = np.arange(min_x + radius, max_x - radius + distance, distance)
    y_centers = np.arange(min_y + radius, max_y - radius + distance, distance)
    centers = np.array(np.meshgrid(x_centers, y_centers)).T.reshape(-1, 2)

    array_coords_generated = []
    for i_y, y in enumerate(y_centers):
        for i_x, x in enumerate(x_centers):
            array_coords_generated.append([i_x, i_y])
    array_coords_generated = np.array(array_coords_generated)

    # KDTree is constructed by using the x, y coordinates.
    points = position_matrix[:, 2:4]
    tree = KDTree(points)

    # KDTree 's batch query, the index of all points within the radius of each center point is returned.
    indices_list = tree.query_ball_point(centers, r=radius)

    blocks = []
    empty_s = 0
    small_blocks = 0
    print('read begin\n')

    # Traverse all the center points and their corresponding indexes
    for idx, (center, indices) in enumerate(zip(centers, indices_list)):
        if indices:
            array_coord = array_coords_generated[idx]
            if len(indices) < 3:
                small_blocks += 1
            block_expression = expression_matrix[indices, :]
            block_expression_sum = block_expression.sum(axis=0)

            blocks.append({
                'gene_names': gene_names,
                'expression': block_expression,
                'expression_sum': block_expression_sum,
                'position': center,
                'array_coord': array_coord
            })
        else:
            empty_s += 1

    print(f"Non-empty blocks: {len(blocks)}, empty blocks: {empty_s}, small_blocks:{small_blocks}")

    expression_tsv = "Gene_Block\t" + "\t".join(gene_names) + "\n"
    position_tsv = "Gene_Block\tPosition_X\tPosition_Y\tArray_X\tArray_Y\n"

    for i, block in enumerate(blocks):
        gene_block_name = f"Block_{i + 1}"
        expression_tsv += gene_block_name + "\t" + "\t".join(map(str, block['expression_sum'])) + "\n"

        pos_x, pos_y = block['position']
        array_x, array_y = block['array_coord']
        position_tsv += f"{gene_block_name}\t{pos_x}\t{pos_y}\t{array_x}\t{array_y}\n"
        if i % 5000 == 0:
            print(i)

    with open(f"{path}/cnts_{diameter}.tsv", "w") as expr_file:
        expr_file.write(expression_tsv)

    with open(f"{path}/locs_{diameter}.tsv", "w") as pos_file:
        pos_file.write(position_tsv)

    print("TSV files have been generated.")

def divide_genes_into_hexcircles(cnts, locs, path, diameter=55, distance=100):

    count_matrix = cnts
    spatial_matrix = locs

    gene_names = count_matrix.columns.tolist()
    gene_names.remove('cell')
    expression_matrix = count_matrix.drop(['cell'], axis=1).to_numpy()
    position_matrix = spatial_matrix.to_numpy()


    valid_mask = (position_matrix[:, 2] >= 0) & (position_matrix[:, 3] >= 0)
    position_matrix = position_matrix[valid_mask]
    expression_matrix = expression_matrix[valid_mask]

    min_x, max_x = position_matrix[:, 2].min(), position_matrix[:, 2].max()
    min_y, max_y = position_matrix[:, 3].min(), position_matrix[:, 3].max()

    radius = diameter / 2.0

    # Generate hexagonally arranged centers
    centers = []
    array_coords_generated = []
    row_idx = 0
    y = min_y + radius
    while y <= max_y - radius:
        if row_idx % 2 == 0:
            x_offset = 0
        else:
            x_offset = distance / 2.0  #Even rows offset half a distance

        x = min_x + radius + x_offset
        col_idx = 0
        while x <= max_x - radius:
            centers.append([x, y])
            array_coords_generated.append([col_idx, row_idx])
            x += distance
            col_idx += 1
        y += radius * np.sqrt(3)
        row_idx += 1

    centers = np.array(centers)
    array_coords_generated = np.array(array_coords_generated)

    # Using KDTree to find adjacent points
    points = position_matrix[:, 2:4]
    tree = KDTree(points)
    indices_list = tree.query_ball_point(centers, r=radius)

    blocks = []
    empty_s = 0
    small_blocks = 0
    print('read begin\n')

    for idx, (center, indices) in enumerate(zip(centers, indices_list)):
        if indices:
            array_coord = array_coords_generated[idx]
            if len(indices) < 3:
                small_blocks += 1
            block_expression = expression_matrix[indices, :]
            block_expression_sum = block_expression.sum(axis=0)

            blocks.append({
                'gene_names': gene_names,
                'expression': block_expression,
                'expression_sum': block_expression_sum,
                'position': center,
                'array_coord': array_coord
            })
        else:
            empty_s += 1

    print(f"Non-empty blocks: {len(blocks)}, empty blocks: {empty_s}, small_blocks:{small_blocks}")

    expression_tsv = "Gene_Block\t" + "\t".join(gene_names) + "\n"
    position_tsv = "Gene_Block\tPosition_X\tPosition_Y\tArray_X\tArray_Y\n"

    for i, block in enumerate(blocks):
        gene_block_name = f"Block_{i + 1}"
        expression_tsv += gene_block_name + "\t" + "\t".join(map(str, block['expression_sum'])) + "\n"

        pos_x, pos_y = block['position']
        array_x, array_y = block['array_coord']
        position_tsv += f"{gene_block_name}\t{pos_x}\t{pos_y}\t{array_x}\t{array_y}\n"
        if i % 5000 == 0:
            print(i)

    with open(f"{path}/cnts.tsv", "w") as expr_file:
        expr_file.write(expression_tsv)

    with open(f"{path}/locs-raw.tsv", "w") as pos_file:
        pos_file.write(position_tsv)

    print("TSV files have been generated.")


path = 'G:/datasets/highres/HBCHD'
data = load_visium_hd_data(path)
print(data)
data = BasicFilter(data)
qc_data = data_qc(data)
filter_data = filter_by_quantile(qc_data)
filter_data.write_h5ad(f"{path}/outs/ori.h5ad")

adata = filter_data
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=1000)
adata = adata[:, adata.var['highly_variable']]

#save ori
locs_a = pd.DataFrame(np.column_stack((adata.obs['array_col'].values, adata.obs['array_row'].values)),
                      columns=['array_x', 'array_y'])
locs_p = pd.DataFrame(adata.obsm['spatial'], columns=['x', 'y'])
locs = pd.concat([locs_a, locs_p], axis=1)
locs.to_csv(f'{path}/outs/locs-ori.tsv', sep='\t', index=False)

cnts = adata.X
is_sparse = issparse(cnts)
if is_sparse == True:
    cnts = cnts.todense()
c_matrix = pd.DataFrame(cnts, index=adata.obs_names, columns=adata.var_names)
c_matrix = c_matrix.reset_index()
c_matrix = c_matrix.rename(columns={'index': 'cell'})
c_matrix.to_csv(f'{path}/outs/cnts-ori.tsv', sep='\t', index=False)

#divide into spots
c_matrix = pd.read_csv(f'{path}/outs/cnts-ori.tsv', sep='\t')
locs = pd.read_csv(f'{path}/outs/locs-ori.tsv', sep='\t')

diameter = 200  # 55/100/200(55um)/180/150
distance = 380  # 100/200/380/330/270

divide_genes_into_hexcircles(c_matrix, locs, path, diameter, distance)

