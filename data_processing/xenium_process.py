import spatialdata as sd
from spatialdata_io import xenium
from tifffile import imread
import matplotlib.pyplot as plt
import seaborn as sns
from cv2 import perspectiveTransform
import scanpy as sc
import squidpy as sq
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from scipy.spatial import KDTree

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

    with open(f"{path}/cnts_hex{diameter}.tsv", "w") as expr_file:
        expr_file.write(expression_tsv)

    with open(f"{path}/locs_hex{diameter}.tsv", "w") as pos_file:
        pos_file.write(position_tsv)

    print("TSV files have been generated.")

xenium_path = "D:/download/datasets/Xenium_human"
zarr_path = "D:/download/datasets/Xenium_human/outs/Xenium.zarr"
path = 'G:/datasets/highres/HBC/outs'

mat = pd.read_csv(f"{xenium_path}/HE/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_imagealignment.csv", header=None)
image_path = f'{xenium_path}/HE/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.ome.tif'

sdata = xenium(xenium_path)
# sdata.write(zarr_path)

# sdata = sd.read_zarr(zarr_path)#Faster read speed
adata = sdata.tables["table"]

expression_matrix = adata.X
is_sparse = issparse(expression_matrix)
if is_sparse == True:
    expression_matrix = expression_matrix.todense()

c_matrix = pd.DataFrame(expression_matrix, index=adata.obs_names, columns=adata.var_names)
c_matrix = c_matrix.reset_index()
c_matrix = c_matrix.rename(columns={'index': 'cell'})
##save original cnts
c_matrix.to_csv(f'{path}/cnts-ori.tsv', sep='\t', index=False)

coords_ori = adata.obsm["spatial"]

def coords_trans(coords_ori, mat, m_res):
    pixel_coords = coords_ori / m_res

    mat_inv = np.linalg.inv(mat.values)
    pixel_coords_reshaped = pixel_coords.reshape(-1, 1, 2).astype(np.float32)  # shape: (cells, 1, 2)
    transformed_coords = perspectiveTransform(pixel_coords_reshaped, mat_inv)  # shape: (cells, 1, 2)
    transformed_coords = transformed_coords[:, 0, :]
    coords = transformed_coords

    return coords

m_res = 0.2125 #morphology resolution
coords = coords_trans(coords_ori, mat, m_res)

##save original locs
locs_c = pd.DataFrame(coords_ori, columns=['array_x', 'array_y'])#array
locs_p = pd.DataFrame(coords, columns=['x', 'y'])#transformed
locs = pd.concat([locs_c,locs_p], axis=1)
locs.to_csv(f'{path}/locs-ori.tsv', sep='\t', index=False)

##show
fig, axes = plt.subplots(1, 2, figsize=(15, 7))

image = imread(image_path)
flipped_image = np.fliplr(image)
axes[0].scatter(coords[:, 0], coords[:, 1], s=1, c='yellow', marker='o')

axes[0].set_title("Transformed Cell Coordinates")
axes[0].set_xlabel("X")
axes[0].set_ylabel("Y")
axes[0].set_aspect("equal")
axes[0].spines.right.set_visible(False)
axes[0].spines.top.set_visible(False)

axes[1].imshow(image)
axes[1].scatter(
    coords[:, 0], coords[:, 1],
    s=10, color='yellow', edgecolors='none', alpha=0.1
)
# axes[1].invert_yaxis()
axes[1].set_title("locs in HE", fontsize=12)
plt.show()

##divide into spots
c_matrix = pd.read_csv(f'{path}/cnts-ori.tsv', sep='\t')
locs = pd.read_csv(f'{path}/locs-ori.tsv', sep='\t')

diameter = 200  # 55/100/200(55um)/180/150
distance = 380  # 100/200/380/330/270

divide_genes_into_hexcircles(c_matrix, locs, path, diameter, distance)


