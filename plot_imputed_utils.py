import sys

import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import rescale, resize
from utils import load_pickle, save_image, read_lines, load_image
from tifffile import imread
# from visual import cmap_turbo_truncated


def plot_super(
        x, outfile, underground=None, truncate=None):

    x = x.copy()
    non_zero_count = np.count_nonzero(x)
    mask = np.isfinite(x)

    if truncate is not None:
        x -= np.nanmean(x)
        x /= np.nanstd(x) + 1e-12
        x = np.clip(x, truncate[0], truncate[1])
    #normalise(0-1)
    x -= np.nanmin(x)
    x /= np.nanmax(x) + 1e-12
    m = np.nanmax(x)
    non_z_count = np.count_nonzero(x)
    cmap = plt.get_cmap('turbo')
    # cmap = cmap_turbo_truncated
    if underground is not None:
        under = underground.mean(-1, keepdims=True)
        under -= under.min()
        under /= under.max() + 1e-12

    img = cmap(x)[..., :3]
    if underground is not None:
        img = img * 0.5 + under * 0.5
    img[~mask] = 1.0
    img = (img * 255).astype(np.uint8)
    save_image(img, outfile)


def main():
    #plot origin
    #prefix = 'D:/download/datasets/Xenium_human/outs/Xenium_human_iStar/'
    file = '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/HTHD_large_ablation/'#sys.argv[1]
    #base_path = f'/data/guobaiyun/pythonproject/prov-gigapath/Dataset/{dataset_name}/outputs/'
    prefix = f'{file}outputs/'#impute_HIPT_pre_trans_CIGCtest
    gene_names = read_lines(f'{file}gene-names.txt')#gene-names\top_genes_cv
    #gene_names = read_lines(f'{base_path}iStar/gene-names.txt')

    mask = load_image(f'{file}mask-small.png') > 0#shape mask
    nonzero_count = np.count_nonzero(mask)
    print(nonzero_count)
    #mask = load_image(f'{base_path}iStar/mask-small.png') > 0

    #index_mask = load_pickle('D:/download/datasets/Xenium_human/outs/index_mask.pickle') > 0


    # he_img = imread('D:/download/datasets/Xenium_human/HE/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.ome.tif')
    # rows = he_img.shape[0]
    # cols = he_img.shape[1]
    # shape = (rows, cols)
    for gn in gene_names:
        # if gn == 'ERBB2':
        #     continue
        #gn = 'C6orf58'

        #ori = load_pickle(f'G:/SR-outs/Xenium_human/ori-align_xenium/{gn}.pickle')
        #ori_mask = load_pickle(f'{base_path}ori/pickle/{gn}.pickle') > 0

        # non_zero_values = cnts[cnts != 0]
        # non_zero_count = np.count_nonzero(cnts)

        # cnts = load_pickle(f'{prefix}cnts-super-n/{gn}.pickle')
        #cnts_i = load_pickle(f'{base_path}/iStar/cnts-super/{gn}.pickle')
        cnts = load_pickle(f'{prefix}/cnts_super_HIPT1/{gn}.pickle')#cnts-super/cnts_super_HIPT/pickle
        #cnts = load_pickle(f'{prefix}/{gn}.pickle')
        cnts = cnts.astype(np.float64)
        # mask = resize(mask, shape)
        cnts[~mask] = np.nan
        non_nan_count = np.count_nonzero(~np.isnan(cnts))
        #cnts[~ori_mask] = np.nan
        non_nan_count = np.count_nonzero(~np.isnan(cnts))#1085651
        plot_super(cnts, f'{prefix}/cnts_super_plot/{gn}.png')#cnts_super_plot


if __name__ == '__main__':
    main()
