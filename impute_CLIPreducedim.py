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
from train_test import get_model as train_load_model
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
    def __init__(self, x_all, y, locs, radius, k_neighbors):#x=embs, y=cnts
        super().__init__()
        mask = get_disk_mask(radius)
        x, h_set = get_patches_flat(x_all, locs, mask, k_neighbors)
        #save_pickle(x, 'emb.pickle')
        #print(x)
        isin = np.isfinite(x).all((-1, -2))#二维，(-1, -2)三维
        self.x = x[isin]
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

def save_pred_spot_tsv(pred_spot, locs_ori, gene_names, out_path):
    # 转成 DataFrame
    df = pd.DataFrame(pred_spot)

    df.index = [f"spot{i}" for i in range(pred_spot.shape[0])]
    df.index.name = "spot"

    df.columns = gene_names
    # 保存为 TSV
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
    #print(distances.shape)#(103090, 4), (103090, 4)
    for col_index in range(hp.shape[0]):
        for i in range(k_neighbors):
            h_set[i] = hp[indices[col_index][i]]
        h_list.append(h_set)
    h_array = np.array(h_list)#(103090,4,1536)
    return h_array     

def get_patches_flat(img, locs, mask, k_neighbors):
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
    x_list = np.stack(x_list)#(3996,61,579)
    x_spot = x_list.sum(1)
    print(f'x_spot shape:{x_spot.shape}')#(5960,1000)
    #x_list = x_list.reshape(x_list.shape[0], -1)

    save_pred_spot_tsv(x_spot, locs, name_list, f'{prefix}/cnts_completion_2D.tsv')
    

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
    cnts = get_gene_counts(f'{prefix}cnts.tsv')#_masked_2D
    cnts = cnts[gene_names]
    #embs = get_embeddings(prefix)
    embs = get_embeddings(prefix)
    
    #locs = get_locs(f'{prefix}locs_masked.tsv', prefix, target_shape=embs.shape[:2])
    locs_ori = get_locs(f'{prefix}locs.tsv', prefix, target_shape=embs.shape[:2])
    # embs = add_coords(embs)
    return embs, cnts, locs_ori, locs_ori


def get_model_kwargs(kwargs):
    result  = get_model(**kwargs)
    print(f"[INFO] lr = {kwargs['config']['lr']}, CIGC_ratio = {kwargs['config']['ratio']}, batch_size = {kwargs['config']['batch_size']}")

    return result


def get_model(
        x, y, locs, radius, prefix, config, k_neigh, pcc_matrix,
        load_saved=False, device='cuda'):#embs, cnts

    print('x:', x.shape, ', y:', y.shape)
    #print(f"lr={config['lr']}, CIGC_ratio:{config['ratio']}")
    x = x.copy()

    dataset = SpotDataset(x, y, locs, radius, k_neigh)
    
    model = train_load_model(
            dataset=dataset, prefix=prefix, pcc_matrix=pcc_matrix,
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


def predict_single_out(model, img_batch, h_set_batch, idx_grp, name_grp, y_range, pcc_mat, ratio):
    # ratio_learn = torch.clamp(model.ratio, min=0.01, max=0.99)
    # print(f"trained ratio:{ratio_learn}")
    img_batch = torch.tensor(img_batch, device='cuda')#(50,1344,1536)
    h_set_batch = torch.tensor(h_set_batch, device='cuda')#(50,1344,5,1536)
    #pcc_mat = torch.tensor(pcc_mat, device='cuda')

    img_batch = img_batch.permute(1, 0, 2)
    h_set_batch = h_set_batch.permute(1, 0, 2, 3)
    #print(f"img_batch shape:{img_batch.shape}, h_set_batch shape{h_set_batch.shape}")#(1344,10,579),(1344,10,5,579)
    hcp_set = []
    pcc_embs = model.cigc(pcc_mat)#(1000,256)
    for i in range(img_batch.shape[0]):
        hp_cell = img_batch[i]
        h_k_cell = h_set_batch[i]
        #reducedim_x = self.reducedim(hp_cell, h_k_cell)
        hcp_set_cell = model.local_transformer(hp_cell, h_k_cell)
        #hcp_set_cell_trans = model.local_transformer_added(hcp_set_cell)
        #hp_cell = model.norm_hp(hp_cell)
        hcp_cat = torch.cat([hcp_set_cell, hp_cell], dim=1)

        y = model.mlp(hcp_cat, indices=None)
        #y_direct = model.direct_mlp(hcp_cat, indices=None)
        #print(f"y shape:{y.shape}")#(batch, genes)
        
        pred = torch.einsum("cd,gd->cg", y, pcc_embs)# + model.gene_bias
        #y_out = torch.expm1(pred)
        #ratio = ratio_learn
        #y_out = (1 - ratio) * y_direct + ratio * pred

        #y_out = torch.expm1(y_out)
        #pcc_matrix = calculate_pcc_matrix(y)
        
        #f_mix = model.cigc(y, pcc_mat, ratio)
        # pcc_mat.fill_diagonal_(0)
        # col_sum = pcc_mat.sum(dim=0, keepdim=True) + 1e-6
        # I_normalized = pcc_mat / col_sum
        # y_weighted = y @ pcc_mat#.detach()
        # y_out = model.ratio * y_weighted + (1 - model.ratio) * y 

        #print(f"f_mix shape:{f_mix.shape}")#(128,512)
        hcp_set.append(pred)#y/fix/pred/y_out
    
    hcp_set_cat = torch.stack(hcp_set)#(1344,128,1000)
    
    #y_pred = model.lat_to_out(hcp_set_cat, pcc_matrix)#idx_grp
    y_pred = hcp_set_cat.permute(1, 0, 2)
    #print(f"predict:{hcp_set_cat.shape}, pred shape{y_pred.shape}")#(1344,10,579),(10,1344,79)
    del img_batch, h_set_batch  
    torch.cuda.empty_cache()

    y = y_pred.cpu().detach().numpy()
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y#(num_group,cols,gene_nums)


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
        model_states, x_batches, neigh_batches, name_list, y_range, prefix, pcc_matrix, ratio, target_shape, locs_ori, radius,
        device='cuda'):

    # states: different initial values for training
    # batches: subsets of observations
    # groups: subsets outcomes
    
    model_states = [mod.to(device) for mod in model_states]

    # get features of second last layer
    # z_states_batches = [
    #         [predict_single_lat(mod, x_bat, neigh_bat) for mod in model_states]
    #         for x_bat, neigh_bat in zip(x_batches, neigh_batches)]

    # z_point = np.concatenate([
    #     np.median(z_states, 0)
    #     for z_states in z_states_batches])
    # print(f"z_point:{z_point.shape}")
    # z_dict = dict(cls=z_point.transpose(2, 0, 1))
    # save_pickle(
    #         z_dict,
    #         prefix+'embeddings-gene.pickle')
    # del z_point

    # predict and save y by batches in outcome dimension
    idx_list = np.arange(len(name_list))
    n_groups_outcome = 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)

    num_rows, _ = target_shape
    for idx_grp in idx_groups:
        name_grp = name_list[idx_grp]
        
        y_ran = y_range[idx_grp]
        y_grp = np.concatenate([
            np.median([
                predict_single_out(mod, x_bat, neigh_bat, idx_grp, name_grp, y_ran, pcc_matrix, ratio)
                for mod in model_states
            ], axis=0)
            for x_bat, neigh_bat in zip(x_batches, neigh_batches)
            ])
        y_grp = y_grp[:num_rows, ...]
        print(f'y_grp shape:{y_grp.shape}')#(1024,1136,1000)

        #spot prediction
        mask = get_disk_mask(radius)
        get_patches_predict(y_grp, locs_ori, mask, name_list, prefix)#cell-pred, ori-locs, mask
        

        #cell prediction
        for i, name in enumerate(name_grp):
            y_single = y_grp[..., i]
            #y_single = y_single[:num_rows, :]
            save_pickle(y_single, f'{prefix}cnts_super_HIPT/{name}.pickle')
        

def neigh_for_cell(embs, n_neighbors):#embs, cnts, locs
    rows, cols = np.indices(embs.shape[:2])
    position_matrix = np.column_stack((rows.ravel(), cols.ravel()))
    embs_re = embs.reshape(-1, embs.shape[-1])
    model = NearestNeighbors(
            n_neighbors=n_neighbors)
    model.fit(position_matrix)
    _, ind = model.kneighbors(position_matrix)
    #print(f"embs shape:{embs.shape}, {embs_re.shape}")
    emb_neigh_list = []
    for i in range(len(embs_re)):
        emb_neigh = embs_re[ind[i]]
        emb_neigh_list.append(emb_neigh)
    embs_neigh_array = np.array(emb_neigh_list)
    #print(f"embs_neigh_array shape:{embs_neigh_array.shape}")
    embs_neigh_reshaped = embs_neigh_array.reshape(embs.shape[0], embs.shape[1], n_neighbors, embs_neigh_array.shape[-1])

    return embs_neigh_reshaped
 
def pad_and_batch(data, batch_size_row):
    """
    对 data 进行补零，使其行数成为 batch_size_row 的整数倍，并生成 mask。

    参数:
    - data: 形状为 (num_rows, col, ..., dim) 的 NumPy 数组，可以是 3D 或 4D 数据
    - batch_size_row: 每个 batch 的行数

    返回:
    - data_batches: List[np.ndarray]，每个 batch 的形状均为 (batch_size_row, col, ..., dim)
    - mask_batches: List[np.ndarray]，mask 数组，补零部分为 0，原始数据部分为 1
    """

    num_rows = data.shape[0]  # 获取数据的行数
    remaining_shape = data.shape[1:]  # 取除第一维外的其余维度

    # 计算需要补充的行数
    padding_rows = (batch_size_row - (num_rows % batch_size_row)) % batch_size_row

    # 生成 mask（原始数据为 1，补零部分为 0）
    mask = np.ones((num_rows, data.shape[1]), dtype=np.uint8)

    if padding_rows > 0:
        # 创建零填充数组（保持数据类型）
        padding = np.zeros((padding_rows,) + remaining_shape, dtype=data.dtype)
        padding_mask = np.zeros((padding_rows, data.shape[1]), dtype=np.uint8)

        # 合并原始数据和填充数据
        padded_data = np.vstack([data, padding])
        padded_mask = np.vstack([mask, padding_mask])
    else:
        padded_data = data
        padded_mask = mask

    # 按 batch_size_row 进行切分
    n_batches = padded_data.shape[0] // batch_size_row
    data_batches = np.split(padded_data, n_batches, axis=0)


    return data_batches, padding_rows

def impute(
        embs, cnts, locs, locs_ori, radius, config, k_neigh, prefix, pcc_matrix, ratio,
        n_states=1, load_saved=False, device='cuda', n_jobs=1):

    names = cnts.columns
    cnts = cnts.to_numpy()
    cnts = cnts.astype(np.float32)

    target_shape = embs.shape[:2]
    
    __, cnts, __, (cnts_min, cnts_max) = normalize(embs, cnts)
    ratios_list = [0.9, 0.1, 1, 0.3, 0.5]
    kwargs_list = []
    for i, ratio in zip(range(n_states), ratios_list):
        cfg = copy.deepcopy(config)
        cfg.update({'ratio': ratio})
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
    neigh_cell = 5
    h_set = neigh_for_cell(embs, neigh_cell)

    img_batches, padding_row = pad_and_batch(embs, batch_size_row)
    h_set_batches, _ = pad_and_batch(h_set, batch_size_row)

    print(f"img batches: {len(img_batches)}, {img_batches[0].shape}")
    print(f"h_set batches: {len(h_set_batches)}, {h_set_batches[0].shape}")
    print(cnts.shape, embs.shape, h_set.shape)

    del embs
    prefix_out = prefix + 'outputs/'
    with torch.no_grad():
        predict(
                model_states=model_list, x_batches=img_batches, neigh_batches=h_set_batches, pcc_matrix=pcc_matrix, ratio=ratio,
                name_list=names, y_range=cnts_range,target_shape=target_shape, locs_ori=locs_ori, radius=radius,
                prefix=prefix_out, device=device)
    # show_results(cnts_pred, names, prefix)

def normalize_adjacency_cpu(adj):
    """
    在 CPU 上归一化邻接矩阵。

    :param adj: 传入的邻接矩阵，numpy 数组或 torch 张量 (shape: [N, N])
    :return: 归一化后的邻接矩阵 (torch.Tensor, shape: [N, N])
    """
    if isinstance(adj, np.ndarray):
        adj = torch.tensor(adj, dtype=torch.float32)
    else:
        adj = adj.clone().detach().to(dtype=torch.float32)

    adj.fill_diagonal_(0)  # 去除自环

    # 过滤掉小于90%分位数的值
    threshold = torch.quantile(adj, 0.9)
    adj = torch.where(adj >= threshold, adj, torch.zeros_like(adj))

    # 加上单位阵，添加自环
    I = torch.eye(adj.shape[0], dtype=torch.float32)
    adj = adj + I

    # 计算 D 的逆
    D = torch.diag(torch.sum(adj, dim=1))
    D_inv = torch.inverse(D + 1e-6 * torch.eye(D.shape[0]))  # 防止奇异矩阵

    return torch.matmul(D_inv, adj)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)#ablation/, default='/data/guobaiyun/pythonproject/prov-gigapath/Dataset/HBCHD_ablation/'
    parser.add_argument('--epochs', type=int, default=None)  # e.g. 400
    parser.add_argument('--n-states', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--load-saved', action='store_true')
    args = parser.parse_args()
    return args


def main():
    config = {
        "gene_numbers": 1000,
        "image_input_dim": 579,
        "hidden_dim": 50,
        "num_heads": 3,
        "num_layers": 2,
        "lr": 1e-4,
        "batch_size": 256,
        "ratio": 0.1,
        "epochs": 400
    }
    args = get_args()
    
    embs, cnts, locs, locs_ori = get_data(args.prefix)
    args = get_args()

    n_samples = cnts.shape[0]
    if n_samples < 1000:
        config["batch_size"] = 32#n_samples  # 全量 batch

    factor = 16
    radius = int(read_string(f'{args.prefix}radius.txt'))
    radius = radius / factor
    
    pcc_matrix = pd.read_csv(f'{args.prefix}pcc_ori_reorder.tsv', sep='\t').drop(['Unnamed: 0'], axis=1).to_numpy()#
    #pcc_matrix = normalize_adjacency_cpu(pcc_matrix)
    CIGC_ratio = config["ratio"]

    k_neigh = 4


    impute(
            embs=embs, cnts=cnts, locs=locs, locs_ori=locs_ori, radius=radius,
            config=config, k_neigh=k_neigh,pcc_matrix=pcc_matrix, ratio=CIGC_ratio,
            n_states=args.n_states, prefix=args.prefix,
            load_saved=args.load_saved,
            device=args.device, n_jobs=args.n_jobs)


if __name__ == '__main__':
    main()
