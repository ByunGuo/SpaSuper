import argparse
import multiprocessing

import torch
from torch.utils.data import Dataset
from torch.optim import Adam
from torch import nn
import copy
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from utils import get_embeddings, get_disk_mask, read_string, load_tsv
#from annoy import AnnoyIndex


from utils import read_lines, read_string, save_pickle, load_pickle, get_disk_mask
from train import (
        LOCAL_NEIGHBOR_OFFSETS,
        get_model as train_load_model)
from sklearn.neighbors import NearestNeighbors

from utils import (
        load_tsv, load_pickle, save_pickle, load_image, save_image, get_embeddings,
        read_lines)
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

class SpotDataset(Dataset):
    def __init__(self, x_all, y, locs, radius, k_neighbors):#x=embs, y=cnts
        super().__init__()
        mask = get_disk_mask(radius)
        x, h_set = get_patches_flat(x_all, locs, mask, k_neighbors)

        isin = np.isfinite(x).all((-1, -2))#two dims，(-1, -2)three dims
        self.x = x[isin]
        self.y = y[isin]
        self.locs = locs[isin]
        self.h_set = h_set

        self.size = x_all.shape[:2]
        self.radius = radius
        self.mask = mask

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        
        return self.x[idx], self.y[idx], self.h_set[idx]

    def show(self, channel_x, channel_y, prefix):
        mask = self.mask
        size = self.size
        locs = self.locs
        xs = self.x
        ys = self.y


def save_pred_spot_tsv(pred_spot, locs_ori, gene_names, out_path):
    df = pd.DataFrame(pred_spot)

    df.index = [f"spot{i}" for i in range(pred_spot.shape[0])]
    df.index.name = "spot"

    df.columns = gene_names
    df.to_csv(out_path, sep='\t')

def get_disk(img, ij, radius):
    i, j = ij
    patch = img[i-radius:i+radius, j-radius:j+radius]
    disk_mask = get_disk_mask(radius)
    patch[~disk_mask] = 0.0
    return patch

def build_knn_set(hp, image_loc, k_neighbors):
    model = NearestNeighbors(n_neighbors=k_neighbors)
    model.fit(image_loc)
    distances, indices = model.kneighbors(image_loc)
    h_list = []
    h_set = [None] * k_neighbors
    for col_index in range(hp.shape[0]):
        for i in range(k_neighbors):
            h_set[i] = hp[indices[col_index][i]]
        h_list.append(h_set)
    h_array = np.array(h_list)
    return h_array     

def get_patches_flat(img, locs, mask, k_neighbors):
    if k_neighbors != len(LOCAL_NEIGHBOR_OFFSETS):
        raise ValueError(
                "A1 spot patches require the shared ordered 3x3 "
                f"neighborhood ({len(LOCAL_NEIGHBOR_OFFSETS)} neighbors).")
    shape = np.array(mask.shape)
    center = shape // 2
    r = np.stack([-center, shape-center], -1)  # offset
    n_cells = int(mask.sum()) if not mask.all() else int(mask.size)
    x_array = np.empty(
            (len(locs), n_cells, img.shape[-1]), dtype=img.dtype)
    x_neigh_array = np.empty(
            (len(locs), len(LOCAL_NEIGHBOR_OFFSETS), n_cells,
             img.shape[-1]), dtype=img.dtype)

    # A1 reason: the old h_set contained patches from KNN spots roughly eight
    # pixels away, while dense inference supplied adjacent pixels. Extract the
    # same ordered local-pixel neighbors here so pretraining, spot training,
    # and dense inference share one spatial meaning.
    padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    for spot_index, s in enumerate(locs):
        si, sj = int(s[0]) + 1, int(s[1]) + 1
        patch = padded[
                si+r[0][0]:si+r[0][1],
                sj+r[1][0]:sj+r[1][1]]
        x_array[spot_index] = (
                patch.reshape(-1, patch.shape[-1])
                if mask.all() else patch[mask])

        for neighbor_index, (di, dj) in enumerate(LOCAL_NEIGHBOR_OFFSETS):
            neighbor_patch = padded[
                    si+r[0][0]+di:si+r[0][1]+di,
                    sj+r[1][0]+dj:sj+r[1][1]+dj]
            x_neigh_array[spot_index, neighbor_index] = (
                    neighbor_patch.reshape(-1, neighbor_patch.shape[-1])
                    if mask.all() else neighbor_patch[mask])

    return x_array, x_neigh_array

def get_patches_predict(img, locs, mask, name_list, prefix):
    shape = np.array(mask.shape)
    center = shape // 2
    r = np.stack([-center, shape-center], -1)  # offset
    x_list = []
    x_neigh_list = []

    for s in locs:#ori-locs
        patch = img[
                s[0]+r[0][0]:s[0]+r[0][1],
                s[1]+r[1][0]:s[1]+r[1][1]]
        if mask.all():
            x = patch
        else:
            x = patch[mask]
        x_list.append(x)
    x_list = np.stack(x_list)
    x_spot = x_list.sum(1)
    print(f'x_spot shape:{x_spot.shape}')

    save_pred_spot_tsv(x_spot, locs, name_list, f'{prefix}cnts_completion_2D.tsv')
    

def add_coords(embs):
    coords = np.stack(np.meshgrid(
            np.linspace(-1, 1, embs.shape[0]),
            np.linspace(-1, 1, embs.shape[1]),
            indexing='ij'), -1)
    coords = coords.astype(embs.dtype)
    mask = np.isfinite(embs).all(-1)
    coords[~mask] = np.nan
    embs = np.concatenate([embs, coords], -1)
    return embs


def get_locs(locs_prefix, prefix, target_shape=None):#prefix, target_shape=embs.shape[:2]

    locs = load_tsv(locs_prefix)

    # change xy coordinates to ij coordinates
    locs = np.stack([locs['y'], locs['x']], -1)#(y,x)

    # match coordinates of embeddings and spot locations
    if target_shape is not None:
        
        wsi = load_image(f'{prefix}he.jpg')
        current_shape = np.array(wsi.shape[:2])
        rescale_factor = current_shape // target_shape
        
        locs = locs.astype(float)
        locs /= rescale_factor

    # find the nearest pixel
    locs = locs.round().astype(int)

    return locs

def get_gene_counts(cnts_prefix, reorder_genes=True):
    cnts = load_tsv(cnts_prefix)
    if reorder_genes:
        order = cnts.var().to_numpy().argsort()[::-1]
        cnts = cnts.iloc[:, order]
    return cnts

def get_data(prefix):
    gene_names = read_lines(f'{prefix}gene-names.txt')#gene-names\top_genes
    cnts = get_gene_counts(f'{prefix}cnts.tsv')#_masked_2D: for gene completion
    cnts = cnts[gene_names]
    embs = get_embeddings(prefix)
    
    #locs = get_locs(f'{prefix}locs_masked.tsv', prefix, target_shape=embs.shape[:2])
    locs_ori = get_locs(f'{prefix}locs.tsv', prefix, target_shape=embs.shape[:2])
    # embs = add_coords(embs)
    return embs, cnts, locs_ori, locs_ori


def get_model_kwargs(kwargs):
    result  = get_model(**kwargs)
    print(f"[INFO] lr = {kwargs['config']['lr']}, batch_size = {kwargs['config']['batch_size']}")

    return result


def get_model(
        x, y, locs, radius, prefix, config, k_neigh, pcc_matrix,
        load_saved=False, device='cuda'):#embs, cnts

    print('x:', x.shape, ', y:', y.shape)
    x = x.copy()

    dataset = SpotDataset(x, y, locs, radius, k_neigh)
    
    model = train_load_model(
            dataset=dataset, prefix=prefix, pcc_matrix=pcc_matrix,
            config=config, device=device)#load_saved=load_saved,
    model.eval()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return model, dataset


def normalize(embs, cnts):

    embs = embs.copy()
    cnts = cnts.copy()

    # TODO: check if adjsut_weights in extract_features can be skipped
    embs_mean = np.nanmean(embs, (0, 1))
    embs_std = np.nanstd(embs, (0, 1))
    embs -= embs_mean
    embs /= embs_std + 1e-12

    cnts_min = cnts.min(0)
    cnts_max = cnts.max(0)
    cnts -= cnts_min
    cnts /= (cnts_max - cnts_min) + 1e-12

    return embs, cnts, (embs_mean, embs_std), (cnts_min, cnts_max)


def predict_single_out(
        model, img_batch, h_set_batch, y_range, pcc_mat, device):
    img_batch = torch.as_tensor(img_batch, device=device, dtype=torch.float32)
    h_set_batch = torch.as_tensor(h_set_batch, device=device, dtype=torch.float32)

    img_batch = img_batch.permute(1, 0, 2)
    h_set_batch = h_set_batch.permute(1, 0, 2, 3)

    hcp_set = []
    for i in range(img_batch.shape[0]):
        hp_cell = img_batch[i]
        h_k_cell = h_set_batch[i]

        hcp_set_cell = model.local_transformer(hp_cell, h_k_cell)
        hcp_cat = torch.cat([hcp_set_cell, hp_cell], dim=1)
        hcp_set.append(hcp_cat)

    hcp_set_cat = torch.stack(hcp_set)
    latent = hcp_set_cat.permute(1, 0, 2)

    if hasattr(model, "predict_from_latent"):
        outputs = model.predict_from_latent(latent, pcc_mat)
        y_pred = outputs.get("pred_cell")
        if y_pred is None:
            raise KeyError("model.predict_from_latent() must return 'pred_cell'.")
    else:
        y = model.mlp(latent, indices=None)
        pcc_embs = model.cigc(pcc_mat)
        if hasattr(model, "selected_fusion_cell"):
            y_pred = model.selected_fusion_cell(y, pcc_embs)
        else:
            y_pred = torch.einsum("bcd,gd->bcg", y, pcc_embs)

    if y_pred.shape[-1] != y_range.shape[0]:
        raise ValueError(
            "Prediction gene dimension does not match y_range: "
            f"pred_cell has {y_pred.shape[-1]} outputs, "
            f"but y_range has {y_range.shape[0]} genes."
        )

    del img_batch, h_set_batch
    if device == 'cuda':
        torch.cuda.empty_cache()

    scale = y_range[:, 1] - y_range[:, 0]
    offset = y_range[:, 0]
    y = y_pred.cpu().detach().numpy()
    y = y * scale + offset
    return y


def list_shape(lst):
    if isinstance(lst, list):
        return [len(lst)] + list_shape(lst[0])
    else:
        return []
    
class LocalNeighborBatchSequence:
    """Lazily materialize one ordered 3x3-neighbor row batch at a time."""

    def __init__(self, embs, batch_size_row):
        self.n_rows, self.n_cols, self.n_features = embs.shape
        self.batch_size_row = int(batch_size_row)
        self.padded = np.pad(
                embs, ((1, 1), (1, 1), (0, 0)), mode="edge")

    def __len__(self):
        return int(np.ceil(self.n_rows / self.batch_size_row))

    def __getitem__(self, batch_index):
        if batch_index < 0:
            batch_index += len(self)
        if batch_index < 0 or batch_index >= len(self):
            raise IndexError(batch_index)
        start = batch_index * self.batch_size_row
        stop = min(start + self.batch_size_row, self.n_rows)
        neighbors = []
        for di, dj in LOCAL_NEIGHBOR_OFFSETS:
            neighbors.append(self.padded[
                    start+1+di:stop+1+di,
                    1+dj:1+dj+self.n_cols])
        batch = np.stack(neighbors, axis=2)
        if stop - start < self.batch_size_row:
            padding = np.zeros(
                    (self.batch_size_row - (stop - start), self.n_cols,
                     len(LOCAL_NEIGHBOR_OFFSETS), self.n_features),
                    dtype=batch.dtype)
            batch = np.concatenate([batch, padding], axis=0)
        return batch


def local_neighbor_batches(embs, batch_size_row):
    """Return a lazy sequence of ordered 3x3 neighbor tensors."""
    # A1 reason: constructing all eight dense neighbors at once would allocate
    # roughly 18 GB for HBCHD. Lazy materialization preserves the exact A1
    # neighborhood while retaining only the current row batch.
    return LocalNeighborBatchSequence(embs, batch_size_row)
 
def pad_and_batch(data, batch_size_row):
    """
    Pad `data` with zeros so that the number of rows becomes a multiple of `batch_size_row`, and generate a mask.

    Parameters:
    - data: NumPy array with shape (num_rows, col, ..., dim), supporting 3D or 4D data.
    - batch_size_row: Number of rows per batch.

    Returns:
    - data_batches: List[np.ndarray], each with shape (batch_size_row, col, ..., dim).
    - mask_batches: List[np.ndarray], mask arrays where original data = 1 and padded zeros = 0.
    """

    num_rows = data.shape[0]
    remaining_shape = data.shape[1:]

    padding_rows = (batch_size_row - (num_rows % batch_size_row)) % batch_size_row

    mask = np.ones((num_rows, data.shape[1]), dtype=np.uint8)

    if padding_rows > 0:
        padding = np.zeros((padding_rows,) + remaining_shape, dtype=data.dtype)
        padding_mask = np.zeros((padding_rows, data.shape[1]), dtype=np.uint8)

        padded_data = np.vstack([data, padding])
        padded_mask = np.vstack([mask, padding_mask])
    else:
        padded_data = data
        padded_mask = mask

    # split by batch_size_row
    n_batches = padded_data.shape[0] // batch_size_row
    data_batches = np.split(padded_data, n_batches, axis=0)

    return data_batches, padding_rows

def predict(
        model_states, x_batches, neigh_batches, name_list, y_range, prefix, pcc_matrix, target_shape, locs_ori, radius,
        device='cuda'):

    # states: different initial values for training
    # batches: subsets of observations
    # groups: subsets outcomes
    
    model_states = [mod.to(device) for mod in model_states]

    # predict and save y by batches in outcome dimension
    idx_list = np.arange(len(name_list))
    n_groups_outcome = 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)

    num_rows, _ = target_shape
    for idx_grp in idx_groups:
        name_grp = name_list[idx_grp]
        
        y_ran = y_range[idx_grp]
        final_batches = []
        for x_bat, neigh_bat in zip(x_batches, neigh_batches):
            state_predictions = [
                predict_single_out(
                    mod, x_bat, neigh_bat, y_ran, pcc_matrix, device)
                for mod in model_states
            ]
            final_batches.append(
                    np.median(state_predictions, axis=0)[
                        ..., idx_grp])
        y_grp = np.concatenate(final_batches)
        y_grp = y_grp[:num_rows, ...]
        print(f'y_grp shape:{y_grp.shape}')

        #spot-level prediction
        mask = get_disk_mask(radius)
        get_patches_predict(y_grp, locs_ori, mask, name_list, prefix)#cell-pred, ori-locs, mask
        
        #cell prediction
        for i, name in enumerate(name_grp):
            y_single = y_grp[..., i]
            save_pickle(y_single, f'{prefix}cnts_super_HIPT/{name}.pickle')


def impute(
        embs, cnts, locs, locs_ori, radius, config, k_neigh, prefix, pcc_matrix,
        n_states=1, load_saved=False, device='cuda', n_jobs=1):

    names = cnts.columns
    cnts = cnts.to_numpy()
    cnts = cnts.astype(np.float32)

    target_shape = embs.shape[:2]
    
    __, cnts, __, (cnts_min, cnts_max) = normalize(embs, cnts)
    kwargs_list = []
    for _ in range(n_states):
        cfg = copy.deepcopy(config)
        kwargs =dict(
                    x=embs, y=cnts, locs=locs, radius=radius,
                    config=cfg, k_neigh=k_neigh, pcc_matrix=pcc_matrix,
                    #prefix=f'{prefix}states/{i:02d}/',
                    prefix = prefix,
                    load_saved=load_saved, device=device)
        kwargs_list.append(kwargs)

    if n_jobs is None or n_jobs < 1:
        n_jobs = n_states
    if n_jobs == 1:
        out_list = [get_model_kwargs(kwargs) for kwargs in kwargs_list]
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            out_list = pool.map(get_model_kwargs, kwargs_list)

    model_list = [out[0] for out in out_list]

    dataset_list = [out[1] for out in out_list]
    mask_size = dataset_list[0].mask.sum()
    print(f"mask{dataset_list[0].mask},{dataset_list[0].mask.shape} mask size{mask_size.shape}")#(11,11)
    # embs[~mask] = np.nan
    cnts_range = np.stack([cnts_min, cnts_max], -1)
    cnts_range /= mask_size

    batch_size_row = config["batch_size"]
    img_batches, padding_row = pad_and_batch(embs, batch_size_row)
    h_set_batches = local_neighbor_batches(embs, batch_size_row)

    print(f"img batches: {len(img_batches)}, {img_batches[0].shape}")
    print(f"h_set batches: {len(h_set_batches)}, {h_set_batches[0].shape}")
    print(cnts.shape, embs.shape)

    del embs
    prefix_out = os.path.join(prefix, 'outputs') + os.sep
    os.makedirs(f'{prefix_out}cnts_super_HIPT', exist_ok=True)#save pickle
    os.makedirs(f'{prefix_out}cnts_super_plot', exist_ok=True)#save plot
    with torch.no_grad():
        predict(
                model_states=model_list, x_batches=img_batches, neigh_batches=h_set_batches, pcc_matrix=pcc_matrix,
                name_list=names, y_range=cnts_range,target_shape=target_shape, locs_ori=locs_ori, radius=radius,
                prefix=prefix_out, device=device)
    # show_results(cnts_pred, names, prefix)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)
    parser.add_argument('--epochs', type=int, default=None)  # e.g. 400
    parser.add_argument('--n-states', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--load-saved', action='store_true')
    args = parser.parse_args()
    return args


def main():
    config = {
        "gene_numbers": None,
        "image_input_dim": 579,
        # Shared-target experiment returns to A4's 50-dimensional bottleneck;
        # only the fixed cross-modal target construction changes.
        "hidden_dim": 50,
        # The compact 128-dimensional Transformer context uses four attention
        # heads; the 50-dimensional output is projected only after attention.
        "num_heads": 4,
        "num_layers": 2,
        "lr": 1e-4,
        "batch_size": 256,
        "epochs": 400,
    }
    args = get_args()
    args.prefix = args.prefix.rstrip(os.sep) + os.sep
    if args.epochs is not None:
        config["epochs"] = args.epochs
    
    embs, cnts, locs, locs_ori = get_data(args.prefix)

    n_samples = cnts.shape[0]
    if n_samples < 1000:
        config["batch_size"] = 32#n_samples

    factor = 16
    radius = int(read_string(f'{args.prefix}radius.txt'))
    radius = radius / factor
    
    gene_names = list(cnts.columns)
    config["gene_numbers"] = len(gene_names)
    config["gene_names"] = gene_names
    config["alignment_dir"] = os.path.join(args.prefix, "outputs")
    print(f"[INFO] genes loaded: {config['gene_numbers']}")

    pcc_path = os.path.join(args.prefix, "pcc_ori_reorder.tsv")
    pcc_frame = pd.read_csv(pcc_path, sep='\t', index_col=0)
    pcc_frame = pcc_frame.loc[gene_names, gene_names]
    pcc_matrix = pcc_frame.to_numpy(dtype=np.float32)
    if pcc_matrix.shape != (config["gene_numbers"], config["gene_numbers"]):
        raise ValueError(
                "PCC matrix shape does not match loaded genes: "
                f"{pcc_matrix.shape} vs "
                f"({config['gene_numbers']}, {config['gene_numbers']}).")
    print(f"[INFO] using gene-graph matrix: {pcc_path}")
    # A1 reason: spot training now uses the same ordered 3x3 neighborhood as
    # dense inference instead of KNN neighborhoods of other spots.
    k_neigh = len(LOCAL_NEIGHBOR_OFFSETS)


    impute(
            embs=embs, cnts=cnts, locs=locs, locs_ori=locs_ori, radius=radius,
            config=config, k_neigh=k_neigh,pcc_matrix=pcc_matrix,
            n_states=args.n_states, prefix=args.prefix,
            load_saved=args.load_saved,
            device=args.device, n_jobs=args.n_jobs)


if __name__ == '__main__':
    main()
