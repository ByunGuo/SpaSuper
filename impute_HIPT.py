import os
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torch.optim.lr_scheduler import SequentialLR, StepLR, CosineAnnealingLR, LambdaLR
import os
import pickle
from os import makedirs
from os.path import join
from huggingface_hub import hf_hub_download
import json
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchmetrics
import huggingface_hub
from gigapath.pipeline import tile_one_slide
from gigapath.preprocessing.data.slide_utils import find_level_for_target_mpp
from gigapath.pipeline import load_tile_slide_encoder
from gigapath.pipeline import run_inference_with_tile_encoder
from gigapath.pipeline import run_inference_with_slide_encoder

from utils import get_embeddings, get_disk_mask, read_string, get_locs, load_tsv
# os.environ["HF_TOKEN"] = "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"
# assert "HF_TOKEN" in os.environ, "Please set the HF_TOKEN environment variable to your Hugging Face API token"

if torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA is available! Using GPU.")
else:
    device = torch.device("cpu")
    print("CUDA is not available. Using CPU.")

# # Download the pretrained weights
local_dir = "./checkpoints"
config = json.load(open(join(local_dir, "config.json")))

##loading pretrained models locally
tile_encoder = timm.create_model(
    model_name=config['architecture'],
    checkpoint_path=join(local_dir, "pytorch_model.bin"),
    **config["model_args"]
)
#tile_encoder.eval()
#ImageEncoder = tile_encoder()
 
# wsi path
# slide_path = '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/PROV-000-000001.ndpi'
# # 注：Prov-GigaPath 使用以 0.5 MPP 预处理的载玻片进行训练。确保为 0.5 MPP 使用适当的级别。
# # 这里使用  1_slide_mpp_check.py  的方法检查图像
# # 检查图像 mpp = 0.5 的层数
# tmp_dir = './Dataset/Visium_human/outputs/preprocessing/' # 分割后的图像保存的路径
# target_mpp = 0.5
# level = find_level_for_target_mpp(slide_path, target_mpp)
# if level is not None:
#     print(f"mpp为0.5的层数是: {level}")
# else:
#     raise EOFError('没有找到mpp为0.5的层数')
# #tile wsi
# tile_one_slide(slide_path, save_dir=tmp_dir, level=level)
 
 
# load tiled images
# slide_dir = "./Dataset/Visium_human/outputs/preprocessing/output/" + os.path.basename(slide_path) + "/"
# image_paths = [os.path.join(slide_dir, img) for img in os.listdir(slide_dir) if img.endswith('.png')]
# print(f"找到 {len(image_paths)} 个图像")
 
 
# # 运行平铺级别推理
# tile_encoder_outputs = run_inference_with_tile_encoder(image_paths, tile_encoder)
# for k in tile_encoder_outputs.keys():
#     print(f"tile_encoder_outputs[{k}].shape: {tile_encoder_outputs[k].shape}")



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
#from transformers import TransformerEncoder, TransformerEncoderLayer
from sklearn.neighbors import NearestNeighbors
# ------------------
# 1. 数据预处理模块
# ------------------
class MultiModalDataset(Dataset):
    def __init__(self, gene_data, image_data, locs, radius, k_neighbors):
        self.gene_data = torch.tensor(gene_data, dtype=torch.float32)  # 基因表达数据
        #self.image_data = image_data  # 病理图像数据
        #self.h_set = build_knn_set(image_data, image_locs, k_neighbors)
        mask = get_disk_mask(radius)
        x, h_set = get_patches_flat(image_data, locs, mask, k_neighbors)
        self.image_data = x
        self.h_set = h_set
        self.mask = mask

    def __len__(self):
        return len(self.gene_data)

    def __getitem__(self, idx):
        return self.gene_data[idx], self.image_data[idx], self.h_set[idx]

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

def build_knn_set_cell(hp, image_loc, k_neighbors):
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

class FeedForward(nn.Module):

    def __init__(
            self, n_inp, n_out,
            activation=None, residual=False):
        super().__init__()
        self.linear = nn.Linear(n_inp, n_out)
        if activation is None:
            # TODO: change activation to LeakyRelu(0.01)
            activation = nn.LeakyReLU(0.1, inplace=True)
        self.activation = activation
        self.residual = residual

    def forward(self, x, indices=None):
        if indices is None:
            y = self.linear(x)
        else:
            weight = self.linear.weight[indices]
            bias = self.linear.bias[indices]
            y = nn.functional.linear(x, weight, bias)
        y = self.activation(y)
        if self.residual:
            y = y + x
        return y


class ELU(nn.Module):

    def __init__(self, alpha, beta):
        super().__init__()
        self.activation = nn.ELU(alpha=alpha, inplace=True)
        self.beta = beta

    def forward(self, x):
        return self.activation(x) + self.beta
    
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.net_lat = nn.Sequential(
                FeedForward(input_size, 1024),
                FeedForward(1024, 512),
                FeedForward(512, 512),
                FeedForward(512, 512))
        self.net_out = FeedForward(
                512, output_size,
                activation=ELU(alpha=0.01, beta=0.01))
    
    def inp_to_lat_MLP(self, x):
        return self.net_lat.forward(x)

    def lat_to_out_MLP(self, x, indices=None):
        x = self.net_out.forward(x, indices)
        return x

    def forward(self, x, indices=None):
        #print(f"当前显存占用2: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        x = self.inp_to_lat_MLP(x)
        #print(f"当前显存占用3: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        x = self.lat_to_out_MLP(x, indices)
        return x

class MLP1(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()#nn.ELU(alpha=0.01, inplace=True)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.activation = nn.ELU(alpha=0.01, inplace=True)
    def forward(self, x, indices=None):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.activation(x) + 0.01
        return x

class SelfAttentionPooling(nn.Module):
    def __init__(self, input_dim):
        super(SelfAttentionPooling, self).__init__()
        # 定义一个可学习的权重矩阵
        self.query = nn.Parameter(torch.randn(input_dim, input_dim))  # Query矩阵，大小为(embedding_dim, embedding_dim)
        self.key = nn.Parameter(torch.randn(input_dim, input_dim))  # Key矩阵，大小为(embedding_dim, embedding_dim)
        self.value = nn.Parameter(torch.randn(input_dim, input_dim))  # Value矩阵，大小为(embedding_dim, embedding_dim)
        # self.query = nn.Linear(input_dim, input_dim, bias=False)  # Query矩阵，大小为(embedding_dim, embedding_dim)
        # self.key = nn.Linear(input_dim, input_dim, bias=False) # Key矩阵，大小为(embedding_dim, embedding_dim)
        # self.value = nn.Linear(input_dim, input_dim, bias=False)  # Value矩阵，大小为(embedding_dim, embedding_dim)

    def forward(self, x):
        # x.shape = (batch_size, num_cells, embedding_dim)
        batch_size, num_cells, embedding_dim = x.shape

        # 计算Q, K, V
        Q = torch.matmul(x, self.query)  # Q.shape = (batch_size, num_cells, embedding_dim)
        K = torch.matmul(x, self.key)    # K.shape = (batch_size, num_cells, embedding_dim)
        V = torch.matmul(x, self.value)  # V.shape = (batch_size, num_cells, embedding_dim)
        # Q = self.query(x)  # (batch_size, num_cells, embedding_dim)
        # K = self.key(x)    
        # V = self.value(x)  

        # 计算注意力权重
        attention_scores = torch.matmul(Q, K.transpose(-1, -2)) / torch.sqrt(torch.tensor(embedding_dim, dtype=torch.float32))
        attention_weights = F.softmax(attention_scores, dim=-1)  # 注意力权重，shape=(batch_size, num_cells, num_cells)

        # 计算加权和
        output = torch.matmul(attention_weights, V)  # shape=(batch_size, num_cells, embedding_dim)
        
        # 对每个样本在细胞维度上做池化，得到一个固定维度的表示
        pooled_output = output.sum(dim=1)  # (batch_size, embedding_dim)
        
        return pooled_output

# ------------------
# 3. LocalTransformer 模块
# ------------------
class LocalTransformer(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim=1536):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim)* 0.01)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, hp, h_k):
        hp_expanded = hp.unsqueeze(1)
        sp = torch.cat((hp_expanded, h_k), dim=1)#(64,5,1536)
        sp = sp.permute(1, 0, 2)
        #print(sp.shape)#(5,64,1536)
        
        batch_size = hp.size(0)
        # 添加可学习的[CLS]标记到序列开头
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)#(batch_size, 1, hidden_dim)
        cls_tokens = cls_tokens.permute(1, 0, 2)
        #print(f"shape: {sp.shape}, {cls_tokens.shape}")
        x = torch.cat([cls_tokens, sp], dim=0)

        x = self.transformer(x)
        x = self.layer_norm(x)
        
        #output = self.layer_norm(hcp[0,:,:])#(batch, dim)

        # out_list = [None]*neigh
        # # for i in range(neigh):
        # #     out_list[i] = self.output_layer(hcp[i,:,:])
        # out_list = [self.layer_norm(hcp[i, :, :]) for i in range(neigh + 1)]
        # out_tensor = torch.stack(out_list, dim=0)

        #print(out_list[0])#(64,1536)
        # sp: (K+1, batch_size, hidden_dim)
        #print(f"out_tensor: {x[0, :, :].shape}")#(5,128,1536)
        return x[0, :, :]#out_tensor/hcp/output
    
class LocalTransformer_added(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim=1536):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim)* 0.01)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)#取最后一个时间步的输出

    def forward(self, sp):#hp, h_k/sp

        ##input: sp
        hcp = self.transformer(sp)
        hcp = self.layer_norm(hcp)
        ##output

        ##input: hp, h_k
        # hp_expanded = hp.unsqueeze(1)
        # sp = torch.cat((hp_expanded, h_k), dim=1)#(64,5,1536)
        # sp = sp.permute(1, 0, 2)
        # #print(sp.shape)#(5,64,1536)
        
        # batch_size = hp.size(0)
        # # 添加可学习的[CLS]标记到序列开头
        # cls_tokens = self.cls_token.expand(batch_size, -1, -1)#(batch_size, 1, hidden_dim)
        # cls_tokens = cls_tokens.permute(1, 0, 2)
        # #print(f"shape: {sp.shape}, {cls_tokens.shape}")
        # x = torch.cat([cls_tokens, sp], dim=0)

        # x = self.transformer(x)
        # x = self.layer_norm(x)
        ##output
        
        return hcp#hcp/x[0, :, :]

# Define the Graph Convolutional Network (GCN) layer
class GraphConvolutionLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer, self).__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, adj_matrix, input_features):
        # Perform GCN update: output = activation(I * input_features * Wg)
        # I is the co-expression intensity matrix, adj_matrix is used here
        support = torch.matmul(input_features, self.weight)  # FxWg
        output = torch.matmul(adj_matrix, support)  # I * (FxWg)
        return output


# Co-expression Intensity-Based Gene-Correlation Graph (CIGC-Graph)
class CIGCGraphNetwork(nn.Module):
    def __init__(self, N, C):
        super(CIGCGraphNetwork, self).__init__()
        self.N = N  # Number of genes (nodes)
        self.C = C  # Number of channels/features(spot numbers)

        # Graph Convolution Layer
        self.gcn_layer = GraphConvolutionLayer(C, C)

    def forward(self, Fx, I):
        """
        Forward pass for the CIGC-Graph network.

        Parameters:
        Fx (Tensor): The encoded features of noised HR ST maps (N x C)
        I (Tensor): The co-expression intensity-based correlation matrix (N x N)

        Returns:
        F_out_x (Tensor): The output gene features after the graph convolution (N x C)
        """
        # Apply Graph Convolution
        F_mid_x = F.relu(self.gcn_layer(I, Fx.T))  # I * Fx * Wg and apply ReLU
        return F_mid_x

class CosineSimilarityLoss(nn.Module):
    def __init__(self):
        super(CosineSimilarityLoss, self).__init__()

    def forward(self, pred, target):
        # 计算 Cosine 相似度
        cosine_sim = F.cosine_similarity(pred, target, dim=-1)  # 计算相似度
        cosine_loss = 1 - cosine_sim.mean()  # 余弦损失: 1 - cos(θ)
        return cosine_loss

class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.6):  # 控制 SSIM Loss 影响的权重
        super(CombinedLoss, self).__init__()
        self.mse = nn.MSELoss()
        self.ssim = CosineSimilarityLoss()
        self.alpha = alpha  # MSE 和 SSIM 的权重系数

    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        ssim_loss = self.ssim(pred, target)
        total_loss = (1 - self.alpha) * mse_loss + self.alpha * ssim_loss
        return total_loss

# ------------------
# 5. 主模型模块
# ------------------
class LocalCLIP(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim):#feature_dim, , ,gene numbers
        super().__init__()
        #self.gene_encoder = GeneEncoder(gene_input_dim, hidden_dim)#frozen(gwt data)
        #self.image_encoder = ImageEncoder(image_input_dim, hidden_dim)
        self.pool = SelfAttentionPooling(hidden_dim)
        self.local_transformer = LocalTransformer(hidden_dim, num_heads, num_layers)#pretrained
        self.local_transformer_added = LocalTransformer_added(hidden_dim, num_heads, num_layers)
        self.mlp = MLP(hidden_dim, 512, output_dim)
        self.loss = CombinedLoss()
    
    def inp_to_lat(self, hp, h_k, neigh):
        hp = hp.permute(1, 0, 2)
        h_k = h_k.permute(2, 0, 1, 3)
        hcp_set = []
        for i in range(hp.shape[0]):
            hp_cell = hp[i]
            h_k_cell = h_k[i]
            #reducedim_x = self.reducedim(hp_cell, h_k_cell)
            hcp_set_cell = self.local_transformer(hp_cell, h_k_cell)
            hcp_set_cell_trans = self.local_transformer_added(hcp_set_cell)#hcp_set_cell/hp_cell, h_k_cell
            #print(f"hcp_set_cell shape:{hcp_set_cell.shape}")#(128,512)
            hcp_set.append(hcp_set_cell_trans)
        
        hcp_set_cat = torch.stack(hcp_set)
        #print(f"hcp_set shape:{hcp_set_cat.shape}")#(61,64,1536)
        hcp_set_cat = hcp_set_cat.permute(1, 0, 2)#(batch_size, num_cells, embedding_dim)
        #hcp = self.pool(hcp_set_cat)#(128,579)

        return hcp_set_cat#hcp/hcp_set_cat
    
    def lat_to_out(self, x, indices=None):

        return self.mlp(x, indices)
        
    def forward(self, gene_data, image_data, h_set, neigh, indices=None):
        #cell_level
        hp = image_data#self.image_encoder(image_data)

        # 构建 k-NN 邻居集
        h_k = h_set#self._build_knn_set(hp, image_loc, k_neighbors)
        #print(hp.shape, h_k.shape)#(128,61,579)
        
        hcp_set_trans_norm = self.inp_to_lat(hp, h_k, neigh)#F.softplus(hcp_set_trans)
        #print(hcp_set_trans_norm)
        pred_gene = self.lat_to_out(hcp_set_trans_norm)#self.mlp(hcp_set_trans_norm, indices=None)

        y_mean_pred = pred_gene.mean(1)#pred_gene/pred_gene.mean(1)

        #print(f"ypred: {y_mean_pred.shape},{pred_gene.shape}")#(128,313)
        #print(pred_gene)

        ##rmse loss
        loss = ((y_mean_pred - gene_data)**2).mean()
        rmse = loss**0.5
        
        ##fixed loss
        #total_loss = self.loss(y_mean_pred, gene_data) 

        return rmse#rmse/total_loss



def mkdir(path):
    dirname = os.path.dirname(path)
    if dirname != '':
        os.makedirs(dirname, exist_ok=True)

def save_pickle(x, filename):
    mkdir(filename)
    with open(filename, 'wb') as file:
        pickle.dump(x, file)
    print(filename)

def predict_single_out(model, img_batch, h_set_batch, idx_grp, name_grp, neigh, y_range):
    img_batch = torch.tensor(img_batch, device=device)#(50,1344,1536)
    h_set_batch = torch.tensor(h_set_batch, device=device)#(50,1344,5,1536)
    
    img_batch = img_batch.permute(1, 0, 2)
    h_set_batch = h_set_batch.permute(1, 0, 2, 3)
    #print(f"img_batch shape:{img_batch.shape}, h_set_batch shape{h_set_batch.shape}")#(1344,10,579),(1344,10,5,579)
    hcp_set = []
    for i in range(img_batch.shape[0]):
        hp_cell = img_batch[i]
        h_k_cell = h_set_batch[i]
        #reducedim_x = self.reducedim(hp_cell, h_k_cell)
        hcp_set_cell = model.local_transformer(hp_cell, h_k_cell)
        hcp_set_cell_trans = model.local_transformer_added(hcp_set_cell)#hcp_set_cell/hp_cell, h_k_cell
        #print(f"hcp_set_cell shape:{hcp_set_cell.shape}")#(128,512)
        hcp_set.append(hcp_set_cell_trans)
    
    hcp_set_cat = torch.stack(hcp_set)

    # for i in range(img_batch.shape[0]):
    #     img_b = img_batch[i]
    #     h_set_b = h_set_batch[i]

    #     hcp_set_trans_norm = model.inp_to_lat(img_b, h_set_b, neigh)#F.softplus(hcp_set_trans)
    #     print(hcp_set_trans_norm.shape)
    #     y = model.lat_to_out(hcp_set_trans_norm, idx_grp)
    #     y = y.cpu().detach().numpy()
    #     y_list.append(y)
    #     # if i == 0:
    #     #     print(f"img_b:{img_b.shape}, y: {y.shape}")
    # y_pred = np.stack(y_list, axis=0)
    #print(f"当前显存占用1: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    
    y_pred = model.lat_to_out(hcp_set_cat, idx_grp)
    y_pred = y_pred.permute(1, 0, 2)
    #print(f"predict:{hcp_set_cat.shape}, pred shape{y_pred.shape}")#(1344,10,579),(10,1344,79)
    del img_batch, h_set_batch  
    torch.cuda.empty_cache()

    y = y_pred.cpu().detach().numpy()
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y

def predict(model, img_batches, h_set_batches, name_list, neigh, cnts_range, prefix):
    #gene较多，分批
    batch_size_outcome = 100
    idx_list = np.arange(len(name_list))
    n_groups_outcome = 1#len(idx_list) // batch_size_outcome + 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)
    
    for idx_grp in idx_groups:
        name_grp = name_list[idx_grp]
        y_ran = cnts_range[idx_grp]
        y_grp = np.concatenate([predict_single_out(model, img_batch, h_set_batch, idx_grp, name_grp, neigh, y_ran) for img_batch, h_set_batch in zip(img_batches, h_set_batches)])
        
        for i, name in enumerate(name_grp):
            save_pickle(y_grp[..., i], f'{prefix}cnts_super_HIPT/{name}.pickle')
    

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

def normalize(cnts):

    cnts = cnts.copy()

    # TODO: check if adjsut_weights in extract_features can be skipped
    # embs_mean = np.nanmean(embs, (0, 1))
    # embs_std = np.nanstd(embs, (0, 1))
    # embs -= embs_mean
    # embs /= embs_std + 1e-12
    cnts = cnts.astype(np.float64)
    cnts_min = cnts.min(0)
    cnts_max = cnts.max(0)
    cnts -= cnts_min
    cnts /= (cnts_max - cnts_min) + 1e-12

    return cnts, (cnts_min, cnts_max)

def get_gene_counts(prefix, reorder_genes=False):
    cnts = load_tsv(f'{prefix}cnts.tsv')
    if reorder_genes:
        order = cnts.var().to_numpy().argsort()[::-1]
        cnts = cnts.iloc[:, order]
    return cnts

# ------------------
# 7. 主程序
# ------------------
if __name__ == "__main__":
    # 配置参数
    config = {
        "gene_numbers": 313,
        "hidden_dim": 579,
        "num_heads": 3,
        "num_layers": 2,
        "lr":1e-5,
        "batch_size": 128,
        "epochs": 400
    }

    #获取边界
    # locs = pd.read_csv('D:/download/datasets/Visium_human/outs/iStar/locs-raw.tsv', sep='\t')
    # x = locs['x'], y = locs['y']
    # min_x, min_y = min(x), min(y)
    # max_x, max_y = max(x), max(y)
    # bbox = (min_x, min_y, max_x, max_y)#tuple(bbox[0])

    # 初始化组件
    #cell level
    #img_data = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_embeds.npy')
    prefix = '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Xenium_55/'
    img_data = get_embeddings(prefix)
    #img_locs = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/output/fileshe.jpg/tile_coords.npy')
    locs = get_locs(prefix, target_shape=img_data.shape[:2])
    
    
    gene = get_gene_counts(prefix)#pd.read_csv(f'{prefix}cnts.tsv', sep='\t').drop(['spot'], axis=1)#.drop(['spot'], axis=1)
    cnts = gene.to_numpy()

    #pcc_matrix = pd.read_csv(f'{prefix}pcc_ori_100.tsv', sep='\t').drop(['Unnamed: 0'], axis=1).to_numpy()

    #normalize
    cnts, (cnts_min, cnts_max) = normalize(cnts)

    gene_name = gene.columns

    factor = 16
    radius = int(read_string(f'{prefix}'+'radius.txt'))
    radius = radius / factor
    
    neigh = 4
    dataset = MultiModalDataset(cnts, img_data, locs, radius, neigh)#gene_data[idx], self.image_data[idx], self.h_set[idx]
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

    mask_size = dataset.mask.sum()
    print(f"mask:{mask_size} mask size:{mask_size.shape}")#(11,11)
    # embs[~mask] = np.nan
    cnts_range = np.stack([cnts_min, cnts_max], -1)
    cnts_range /= mask_size
    

    model = LocalCLIP(config["hidden_dim"], config["num_heads"], config["num_layers"], config["gene_numbers"])
    model.to(device)

    #load pretrained
    localt_state_dict = torch.load(f'{prefix}outputs/localtransformer_HIPT_test.pth')
    localp_state_dict = torch.load(f'{prefix}outputs/pool_HIPT_test.pth')
    
    model.local_transformer.load_state_dict(localt_state_dict)
    model.pool.load_state_dict(localp_state_dict)

    #frozen pretrained
    for param in model.local_transformer.parameters():
        param.requires_grad = False
    for param in model.pool.parameters():
        param.requires_grad = False
    
    ##
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(f"Training Name: {name}, Shape: {param.shape}")
    #     else:
    #         print(f"Frozen Name: {name}, Shape: {param.shape}")

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config["lr"], weight_decay=1e-5)
    
    # Warm-up 调度器
    warmup_epochs = 10
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: (epoch + 1) / warmup_epochs)

    # Step Decay 调度器
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=400 - warmup_epochs, eta_min=1e-6)

    # 组合调度器
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, scheduler_cosine],
        milestones=[warmup_epochs]  # Warm-up 结束后切换到 Step Decay
    )

    loss_history = []

    # 训练循环
    with tqdm(total=config["epochs"]*len(dataloader)) as pbar:
        for epoch in range(config["epochs"]):
            epoch_loss = 0
            #train(model, dataloader, optimizer, epoch, config["epochs"])
            model.train()
            #loop = tqdm(total=len(dataloader), position=epoch)
            for gene_data, image_data, h_set in dataloader:
                optimizer.zero_grad()
                # if epoch == 0:
                #     print(model)
                loss = model(gene_data.to(device), image_data.to(device), h_set.to(device), neigh)
                loss.backward()

                for name, param in model.named_parameters():
                    if param.grad is not None:
                        print(f"{name}: {param.grad.norm().item()}")  # 计算梯度范数

                optimizer.step()
                pbar.set_description(f'Epoch [{epoch+1}/{config["epochs"]}]')
                pbar.set_postfix(loss=loss.item())
                pbar.update(1)
                
                # if loss.item() < 0.05:
                #     break

                epoch_loss += loss.item()
            scheduler.step()
            
            # 计算平均 loss 并记录
            avg_loss = epoch_loss / len(dataloader)
            loss_history.append(avg_loss)

    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig('training_loss_HIPT.png')
    #torch.save(model, '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/model.pth')

    #predict
    model.eval()
    torch.cuda.empty_cache()
    #cell load
    # cell_data = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_embeds_re.npy')
    # cell_locs = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_coords_re.npy')
    neigh_cell = 5
    batch_size_row = 10
    n_batches_row = img_data.shape[0] // batch_size_row + 1
    #gene_batches = np.array_split(cnts, n_batches_row)
    img_batches = np.array_split(img_data, n_batches_row)
    #locs_batches = np.array_split(img_locs, n_batches_row)

    # h_set = build_knn_set_cell(image_data, cell_locs, neigh_cell)
    h_set = neigh_for_cell(img_data, neigh_cell)
    h_set_batches = np.array_split(h_set, n_batches_row)
    
    print(f"img batches: {len(img_batches)}, {img_batches[0].shape}")
    print(f"h_set batches: {len(h_set_batches)}, {h_set_batches[0].shape}")
    print(cnts.shape, img_data.shape, h_set.shape)

    prefix_out = prefix + 'outputs/'
    with torch.no_grad():
        predict(model, img_batches, h_set_batches, gene_name, neigh_cell, cnts_range, prefix_out)

