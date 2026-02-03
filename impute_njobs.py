import argparse
import multiprocessing

import torch
from torch.utils.data import Dataset
from torch.optim import Adam
from torch import nn
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

#from annoy import AnnoyIndex


from utils import read_lines, read_string, save_pickle, load_pickle, get_disk_mask
from train import get_model as train_load_model
# from reduce_dim import reduce_dim
# from visual import plot_matrix, plot_spot_masked_image
from sklearn.neighbors import NearestNeighbors

from utils import (
        load_tsv, load_pickle, save_pickle, load_image, save_image, get_embeddings,
        read_lines)
import pprint
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

class SpotDataset(Dataset):
    def __init__(self, x_all, y, locs, x_locs, radius, k_neighbors):#x=embs, y=cnts
        super().__init__()
        mask = get_disk_mask(radius)
        x, h_set = get_patches_flat(x_all, locs, mask, x_locs, k_neighbors)
        #save_pickle(x, 'emb.pickle')
        #print(x)
        isin = np.isfinite(x).all((-1, -2))#二维，(-1, -2)三维
        self.x = x#[isin]
        self.y = y[isin]
        self.locs = locs[isin]
        self.h_set = h_set
        #print(f"x shape:{self.x.shape}, {x[isin].shape}h_set shape:{self.h_set.shape}")
        #self.h_set = build_knn_set(x_all, x_locs, k_neighbors)

        self.size = x_all.shape[:2]
        self.radius = radius
        self.mask = mask

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        #print(f"x shape:{self.x[idx].shape}, y shape:{self.y[idx].shape}h_set shape:{self.h_set[idx].shape}")
        return self.x[idx], self.y[idx], self.h_set[idx]

    def show(self, channel_x, channel_y, prefix):
        mask = self.mask
        size = self.size
        locs = self.locs
        xs = self.x
        ys = self.y

        # plot_spot_masked_image(
        #         locs=locs, values=xs[:, :, channel_x], mask=mask, size=size,
        #         outfile=f'{prefix}x{channel_x:04d}.png')

        # plot_spot_masked_image(
        #         locs=locs, values=ys[:, channel_y], mask=mask, size=size,
        #         outfile=f'{prefix}y{channel_y:04d}.png')


def get_disk(img, ij, radius):
    i, j = ij
    patch = img[i-radius:i+radius, j-radius:j+radius]
    disk_mask = get_disk_mask(radius)
    patch[~disk_mask] = 0.0
    return patch

def build_knn_set(hp, image_loc, k_neighbors):
    hp_re = hp.reshape(-1, hp.shape[-1])
    image_loc_re = image_loc.reshape(-1, image_loc.shape[-1])
    
    model = NearestNeighbors(n_neighbors=k_neighbors)
    print("--------------------fit----------------------------\n")
    model.fit(image_loc_re)
    distances, indices = model.kneighbors(image_loc_re)
    print("--------------------fit done-----------------------\n")
    h_list = []
    h_set = [None] * k_neighbors
    #print(distances.shape)#(103090, 4), (103090, 4)
    for col_index in range(hp_re.shape[0]):
        for i in range(k_neighbors):
            h_set[i] = hp_re[indices[col_index][i]]
        h_list.append(h_set)
    h_array = np.array(h_list)#(103090,4,1536)
    h_re = h_array.reshape(hp.shape[0], hp.shape[1], k_neighbors, hp.shape[-1])
    return h_re     

def get_patches_flat(img, locs, mask, img_locs, k_neighbors):
    shape = np.array(mask.shape)
    center = shape // 2
    r = np.stack([-center, shape-center], -1)  # offset
    x_list = []
    x_neigh_list = []

    model = NearestNeighbors(n_neighbors=k_neighbors)
    #print("--------------------fit----------------------------\n")
    model.fit(locs)
    _, indices = model.kneighbors(locs)
    # print(f"indices shape:{indices.shape}")#(3996,5)
    for s in locs:
        patch = img[
                s[0]+r[0][0]:s[0]+r[0][1],
                s[1]+r[1][0]:s[1]+r[1][1]]
        if mask.all():
            x = patch
        else:
            x = patch[mask]
        x_list.append(x)
    x_list = np.stack(x_list)#(3996,61,579)

    #x_list = x_list.reshape(x_list.shape[0], -1)

    for i in range(len(x_list)):
        idx = indices[i]
        x_neigh = x_list[idx]
        #print(f"x_neigh shape:{x_neigh.shape}, idx shape:{idx.shape}")#(5,61,579)
        x_neigh_list.append(x_neigh)
    x_neigh_array = np.array(x_neigh_list)
    #print(f"x_list shape:{x_list.shape}, x_sin shape:{x_sin.shape}")#(3996,5,61,579)
    return x_list, x_neigh_array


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


# def reduce_embeddings(embs):
#     # cls features
#     cls, __ = reduce_dim(embs[..., :192], 0.99)
#     # sub features
#     sub, __ = reduce_dim(embs[..., 192:-3], 0.90)
#     rgb = embs[..., -3:]
#     embs = np.concatenate([cls, sub, rgb], -1)
#     return embs

def get_locs(prefix, target_shape=None):#prefix, target_shape=embs.shape[:2]

    locs = load_tsv(f'{prefix}locs.tsv')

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

def get_data(prefix):
    gene_names = read_lines(f'{prefix}gene-names.txt')
    cnts = pd.read_csv('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/cnts.tsv', sep='\t').drop(['spot'], axis=1)
    cnts = cnts[gene_names]
    #embs = get_embeddings(prefix)
    embs = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_embeds_re.npy')
    print('embs load from gigapath\n')
    embs_locs = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_coords_re.npy')
    # embs = embs[..., :192]  # use high-level features only
    # embs = reduce_embeddings(embs)
    locs = get_locs(prefix, target_shape=embs.shape[:2])
    # embs = add_coords(embs)
    return embs, cnts, locs, embs_locs


def get_model_kwargs(kwargs):
    return get_model(**kwargs)


def get_model(
        x, y, locs, embs_locs, radius, prefix, config, k_neigh,
        load_saved=False, device='cuda'):#embs, cnts

    print('x:', x.shape, ', y:', y.shape)

    x = x.copy()

    dataset = SpotDataset(x, y, locs, embs_locs, radius, k_neigh)
    
    model = train_load_model(
            dataset=dataset, prefix=prefix,
            config=config,
            device=device)#load_saved=load_saved, 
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


# def show_results(x, names, prefix):
#     for name in ['CD19', 'MS4A1', 'ERBB2', 'GNAS']:
#         if name in names:
#             idx = np.where(names == name)[0][0]
#             plot_matrix(x[..., idx], prefix+name+'.png')


def predict_single_out(model, z, indices, names, y_range):
    z = torch.tensor(z, device='cuda')
    #fneigh = torch.tensor(fneigh, device=model.device)
    # print("__----------------------test-------------\n")
    # print(z.shape, neigh.shape)
    y = model.lat_to_out(z, indices=indices)
    #print(y.shape, neigh.shape)
    y = y.cpu().detach().numpy()
    # y[y < 0.01] = 0.0
    # y[y > 1.0] = 1.0
    #print(f"y shape:{y.shape}, indices shape:{indices.shape}")
    #从normalize还原
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y


def predict_single_lat(model, x, neigh):
    x = torch.tensor(x, device='cuda')
    neigh = torch.tensor(neigh, device='cuda')
    neigh = neigh.permute(0, 2, 1, 3)
    #print(f"x shape:{x.shape},neigh shape:{neigh.shape}")
    #print(torch.cuda.memory_summary())
    z = model.inp_to_lat(x, neigh)#(1344,50,579)
    z = z.permute(1, 0, 2)
    #print(f"z shape:{z.shape}")
    z = z.cpu().detach().numpy()
    return z


# def cluster_lat(x, prefix, device='cuda'):
#     x_minor = x
#     x_major = smoothen(
#             x_minor, size=8, method='cnn', mode='mean',
#             device=device)
#     labels = cluster_hierarchical(
#             x_major.transpose(2, 0, 1), x_minor.transpose(2, 0, 1),
#             method='km', n_clusters=10)
#     # x = reduce_dim(x, method='pca', n_components=0.95)[0]
#     # labels_raw = cluster(
#     #         x.transpose(2, 0, 1), method='km', n_clusters=10)[0]
#     # labels_cls = relabel_small_connected(labels_raw, min_size=1000)
#     # labels_con = cluster_connected(labels_cls)
#     # labels = np.stack([labels_cls, labels_con], -1)
#     plot_labels(labels[..., :2], prefix+'clusters-genes.png')
#     save_pickle(labels, prefix+'clusters-genes.pickle')
#     return labels

def list_shape(lst):
    if isinstance(lst, list):
        return [len(lst)] + list_shape(lst[0])
    else:
        return []
    
def predict(
        model_states, x_batches, neigh_batches, name_list, y_range, prefix,
        device='cuda'):

    # states: different initial values for training
    # batches: subsets of observations
    # groups: subsets outcomes

    batch_size_outcome = 100

    model_states = [mod.to(device) for mod in model_states]

    # get features of second last layer
    z_states_batches = [
            [predict_single_lat(mod, x_bat, neigh_bat) for mod in model_states]
            for x_bat, neigh_bat in zip(x_batches, neigh_batches)]
    #pprint.pprint(z_states_batches, indent=4)
    z_point = np.concatenate([
        np.median(z_states, 0)
        for z_states in z_states_batches])
    print(f"z_point:{z_point.shape}")
    z_dict = dict(cls=z_point.transpose(2, 0, 1))
    save_pickle(
            z_dict,
            prefix+'embeddings-gene.pickle')
    del z_point

    # predict and save y by batches in outcome dimension
    idx_list = np.arange(len(name_list))
    n_groups_outcome = len(idx_list) // batch_size_outcome + 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)
    for idx_grp in idx_groups:
        name_grp = name_list[idx_grp]
        #neigh_grp = [sublist[:,:,idx_grp] for sublist in neigh_batches]
        
        # print("------------neigh-------------\n")
        # #print(neigh_grp)
        # print(len(neigh_grp), neigh_grp[0].shape)
        # print(list_shape(neigh_grp)) 
        y_ran = y_range[idx_grp]
        y_grp = np.concatenate([
            np.median([
                predict_single_out(mod, z, idx_grp, name_grp, y_ran)
                for mod, z in zip(model_states, z_states)], 0)
            for z_states in z_states_batches])
        for i, name in enumerate(name_grp):
            save_pickle(y_grp[..., i], f'{prefix}outputs/cnts-super/{name}.pickle')

def neigh_for_cell(embs, n_neighbors):#embs, cnts, locs
    rows, cols = np.indices(embs.shape[:2])
    position_matrix = np.column_stack((rows.ravel(), cols.ravel()))
    embs_re = embs.reshape(-1, embs.shape[-1])
    model = NearestNeighbors(
            n_neighbors=n_neighbors)
    model.fit(position_matrix)
    _, ind = model.kneighbors(position_matrix)
    #print(f"ind shape:{ind.shape}")#(1488*1344.2)
    emb_neigh_list = []
    for i in range(len(embs_re)):
        emb_neigh = embs_re[ind[i]]
        emb_neigh_list.append(emb_neigh)
    embs_neigh_array = np.array(emb_neigh_list)
    #print(f"embs_neigh_array shape:{embs_neigh_array.shape}")
    embs_neigh_reshaped = embs_neigh_array.reshape(1488, 1344, n_neighbors, embs_neigh_array.shape[-1])

    return embs_neigh_reshaped
 

def impute(
        embs, cnts, locs, embs_locs, radius, config, k_neigh, prefix,
        n_states=1, load_saved=False, device='cuda', n_jobs=1):

    names = cnts.columns
    cnts = cnts.to_numpy()
    cnts = cnts.astype(np.float32)

    __, cnts, __, (cnts_min, cnts_max) = normalize(embs, cnts)

    kwargs_list = [
            dict(
                x=embs, y=cnts, locs=locs, embs_locs=embs_locs, radius=radius,
                config=config, k_neigh=k_neigh,
                prefix=f'{prefix}states/{i:02d}/',
                load_saved=load_saved, device=device)
            for i in range(n_states)]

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

    batch_size_row = 30
    n_batches_row = embs.shape[0] // batch_size_row + 1
    embs_batches = np.array_split(embs, n_batches_row)

    neigh_cell = neigh_for_cell(embs, n_neighbors=5)

    # neigh = load_pickle('/data/guobaiyun/pythonproject/iStar/istar-master/data/Visium_human/feature_neigh.pickle')
    # wts = load_pickle('/data/guobaiyun/pythonproject/iStar/istar-master/data/Visium_human/feature_neigh_wts.pickle')
    # fneigh_cell = fneigh_for_cell(neigh, wts, locs, cnts)
    #print("------------test-----------------\n")
    
    neigh_cell_batches = np.array_split(neigh_cell, n_batches_row)
    #fneigh_cell_batches = np.array_split(fneigh_cell, n_batches_row)
    print(len(embs_batches), embs_batches[0].shape)#(50,1344,579)
    print(len(neigh_cell_batches), neigh_cell_batches[0].shape)#(50,1344,5,579)
    del embs
    predict(
            model_states=model_list, x_batches=embs_batches,neigh_batches=neigh_cell_batches,
            name_list=names, y_range=cnts_range,
            prefix=prefix, device=device)
    # show_results(cnts_pred, names, prefix)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', type=str, default='/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/')
    parser.add_argument('--epochs', type=int, default=None)  # e.g. 400
    parser.add_argument('--n-states', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--load-saved', action='store_true')
    args = parser.parse_args()
    return args


def main():
    config = {
        "gene_numbers": 1000,
        "hidden_dim": 1536,
        "num_heads": 8,
        "num_layers": 2,
        "lr": 1e-3,
        "batch_size": 128,
        "epochs": 4
    }
    args = get_args()
    
    embs, cnts, locs, embs_locs = get_data(args.prefix)
    args = get_args()

    factor = 16
    radius = int(read_string(f'{args.prefix}radius.txt'))
    radius = radius / factor
    
    k_neigh = 4


    impute(
            embs=embs, cnts=cnts, locs=locs, embs_locs=embs_locs, radius=radius,
            config=config, k_neigh=k_neigh,
            n_states=args.n_states, prefix=args.prefix,
            load_saved=args.load_saved,
            device=args.device, n_jobs=args.n_jobs)


if __name__ == '__main__':
    # torch.multiprocessing.set_start_method('spawn')
    main()
