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
    file = sys.argv[1]
    prefix = f'{file}outputs/'
    gene_names = read_lines(f'{file}gene-names.txt')#gene-names\top_genes_cv

    mask = load_image(f'{file}mask-small.png') > 0#shape mask
    nonzero_count = np.count_nonzero(mask)
    print(nonzero_count)

    for gn in gene_names:
        cnts = load_pickle(f'{prefix}/cnts_super_HIPT/{gn}.pickle')
        cnts = cnts.astype(np.float64)
        # mask = resize(mask, shape)
        cnts[~mask] = np.nan
        non_nan_count = np.count_nonzero(~np.isnan(cnts))
        plot_super(cnts, f'{prefix}/cnts_super_plot/{gn}.png')


if __name__ == '__main__':
    main()
