import os
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import os
from torchsummary import summary
from os import makedirs
from os.path import join
from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt
import json
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys

from utils import get_locs, get_disk_mask, read_string, get_embeddings

import huggingface_hub
from gigapath.pipeline import tile_one_slide
from gigapath.preprocessing.data.slide_utils import find_level_for_target_mpp
from gigapath.pipeline import load_tile_slide_encoder
from gigapath.pipeline import run_inference_with_tile_encoder
from gigapath.pipeline import run_inference_with_slide_encoder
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
        self.gene_data = torch.tensor(gene_data, dtype=torch.float32) # 基因表达数据
        mask = get_disk_mask(radius)
        x, h_set = get_patches_flat(image_data, locs, mask, k_neighbors)
        self.image_data = x
        self.h_set = h_set
        

    def __len__(self):
        return len(self.gene_data)

    def __getitem__(self, idx):
        return self.gene_data[idx], self.image_data[idx], self.h_set[idx]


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

# ------------------
# 2. 编码器模块
# ------------------
class SpotGeneEmbeddingTransformer(nn.Module):
    def __init__(self, gene_dim, embed_dim, num_heads=5, num_layers=2):
        super(SpotGeneEmbeddingTransformer, self).__init__()
        self.fc1 = nn.Linear(gene_dim, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # print(f"x shape{x.shape}")
        # print(f"gene_data dtype: {x.dtype}, fc1 dtype: {self.fc1.weight.dtype}")
        
        x = self.fc1(x)  # 线性映射到 embed_dim
        x = self.transformer(x.unsqueeze(1)).squeeze(1)  # Transformer 处理
        return x

# 假设 gene_dim=1000, embed_dim=128
# model = SpotGeneEmbeddingTransformer(gene_dim=1000, embed_dim=128)
# embeddings = model(gene_matrix)  # 输出 (500, 128)
# print(embeddings.shape)


ImageEncoder = tile_encoder

class SelfAttentionPooling(nn.Module):
    def __init__(self, input_dim):
        super(SelfAttentionPooling, self).__init__()
        # 定义一个可学习的权重矩阵
        self.query = nn.Parameter(torch.randn(input_dim, input_dim))  # Query矩阵，大小为(embedding_dim, embedding_dim)
        self.key = nn.Parameter(torch.randn(input_dim, input_dim))  # Key矩阵，大小为(embedding_dim, embedding_dim)
        self.value = nn.Parameter(torch.randn(input_dim, input_dim))  # Value矩阵，大小为(embedding_dim, embedding_dim)

    def forward(self, x):
        # x.shape = (batch_size, num_cells, embedding_dim)
        batch_size, num_cells, embedding_dim = x.shape

        # 计算Q, K, V
        Q = torch.matmul(x, self.query)  # Q.shape = (batch_size, num_cells, embedding_dim)
        K = torch.matmul(x, self.key)    # K.shape = (batch_size, num_cells, embedding_dim)
        V = torch.matmul(x, self.value)  # V.shape = (batch_size, num_cells, embedding_dim)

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
class LocalTransformer1(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim=1536):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(hidden_dim, output_dim)#取最后一个时间步的输出

    def forward(self, hp, h_k):
        hp_expanded = hp.unsqueeze(1)
        sp = torch.cat((hp_expanded, h_k), dim=1)#(64,5,1536)
        sp = sp.permute(1, 0, 2)
        #print(sp.shape)#(5,64,1536)

        hcp = self.transformer(sp)
        output = self.output_layer(hcp[-1,:,:])
        #print(hcp[-1,:,:].shape)#(64,1536)
        # sp: (K+1, batch_size, hidden_dim)
        return output

class LocalTransformer(nn.Module):
    def __init__(self, image_input_dim, hidden_dim, num_heads, num_layers):
        super().__init__()
        #print(image_input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, image_input_dim)* 0.01)
        encoder_layer = nn.TransformerEncoderLayer(d_model=image_input_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        #self.output_layer = nn.Linear(hidden_dim, output_dim)#取最后一个时间步的输出
        self.layer_norm = nn.LayerNorm(image_input_dim)
        self.output_proj = nn.Linear(image_input_dim, hidden_dim)
        

    def forward(self, hp, h_k):#(5,128,512)

        hp_expanded = hp.unsqueeze(1)
        sp = torch.cat((hp_expanded, h_k), dim=1)#(128,5,579)
        sp = sp.permute(1, 0, 2)
        #print(f"sp shape:{sp.shape}, {hp.shape}")#(5,128,1536)
        # 添加可学习的[CLS]标记到序列开头
        cls_tokens = self.cls_token.expand(hp.size(0), -1, -1)#(batch_size, 1, hidden_dim)
        cls_tokens = cls_tokens.permute(1, 0, 2)
        #print(f"shape: {sp.shape}, {cls_tokens.shape}, {hp.shape}")
        x = torch.cat([cls_tokens, sp], dim=0)

        #print(torch.cuda.memory_allocated() / 1024**2, "MB before transformer")
        x = self.transformer(x)
        # print(torch.cuda.memory_allocated() / 1024**2, "MB after transformer")
        x = self.layer_norm(x)    

        cls_output = x[0, :, :]  # 取出 [CLS]，shape: (batch_size, hidden_dim)
        #cls_output = self.layer_norm(cls_output)
        out = self.output_proj(cls_output)  # shape: (batch_size, 200)
        #print(f"X shape:{x.shape}")#(6,64,1536)
        return out#x[0, :, :]
    
def get_pos_neg_indices(hg, expr_mean, alpha, n_pos=5, n_neg=5):
    """
    根据相似度从 hg 中为每个 anchor 选取最相似的 n_pos 个正对，
    最不相似的 n_neg 个负对（排除自身）。

    参数:
        hg: Tensor, shape [N, D]，每行是一个基因嵌入（已归一化）
        n_pos: int，正对数量
        n_neg: int，负对数量

    返回:
        pos_indices: list of lists，每个元素是该 anchor 的正对索引列表
        neg_indices: list of lists，每个元素是该 anchor 的负对索引列表
    """
    # 归一化（若未归一化）
    hg = F.normalize(hg, dim=-1, eps=1e-8)#, eps=1e-8

    if torch.isnan(hg).any():
        print("⚠️ 输入 hg 含有 NaN！")

    if (hg.norm(dim=1) == 0).any():
        print("⚠️ 存在全为零的行！")

    # 相似度矩阵 [N, N]
    sim_matrix = torch.mm(hg, hg.T)
    #print(sim_matrix.size())
    if torch.isnan(sim_matrix).any():
        print("sim-matrix 含有 NaN！")
    
    if torch.isinf(sim_matrix).any():
        print("⚠️ 相似度矩阵中含有 ±∞！")
    
    # 调制表达权重矩阵（广播）
    expr_matrix = expr_mean.unsqueeze(1).repeat(1, expr_mean.shape[0])  # [N, N]
    expr_diff = expr_matrix - expr_matrix.T  # [i,j] = expr[i] - expr[j]
    
    # 表达调制策略（正对提升表达高的；负对抑制表达低的）
    expr_boost = torch.sigmoid(alpha * expr_diff)  # 高表达相对高则值接近 1，否则接近 0.5
    adjusted_sim = sim_matrix * expr_boost  # 软调制相似度
    # print(f"表达差异 std: {expr_diff.std().item()}")
    # print(f"expr_boost range: min={expr_boost.min().item():.4f}, max={expr_boost.max().item():.4f}")
   
    N = hg.size(0)
    pos_indices = []
    neg_indices = []

    local_diff_list = []
    global_sims = []
    for i in range(N):
        sims = adjusted_sim[i].clone()#sim_matrix
        
        sims[i] = -float('inf')  # 排除自己作为对比对

        valid_sims = sims[sims != -float('inf')]

        if valid_sims.numel() == 0:
            continue  # 跳过无效情况

        valid_num = (sims != -float('inf')).sum().item()
        #print(valid_num)
        k_pos = min(n_pos, valid_num)
        k_neg = min(n_neg, valid_num)
        #last batch
        if k_pos == valid_num:
            #print(f'k_pos less, {valid_num}')
            k_pos = 3
            k_neg = 5

        if k_neg == valid_num:
            #print(f'k_neg less, {valid_num}') 
            #torch.save(sim_matrix.detach().cpu(), "sim_matrix.pt")
            k_pos = 3
            k_neg = 5

        # 正对：相似度最大
        top_pos = torch.topk(sims, k=k_pos, largest=True).indices.tolist()
        # 负对：相似度最小
        top_neg = torch.topk(sims, k=k_neg, largest=False).indices.tolist()

        pos_indices.append(top_pos)
        #pos_indices.append([i])
        neg_indices.append(top_neg)

    # all_sims = torch.cat(global_sims)
    # avg_diff = sum(local_diff_list) / len(local_diff_list)

    # print("\n=== 全体表达向量余弦相似度统计 ===")
    # print(f"Global max_sim: {all_sims.max().item():.4f}")
    # print(f"Global min_sim: {all_sims.min().item():.4f}")
    # print(f"Global mean:    {all_sims.mean().item():.4f}")
    # print(f"Global std:     {all_sims.std().item():.4f}")
    # print(f"平均差异度 (avg_diff): {avg_diff:.4f}")

    return pos_indices, neg_indices

def get_heg_mask(y_true, top_k=30):
    gene_mean = y_true.mean(dim=0)  # shape [G]
    #print(f'gene_mean, {gene_mean.shape}')
    topk = torch.topk(gene_mean, top_k)
    heg_mask = torch.zeros_like(gene_mean, dtype=torch.bool)
    heg_mask[topk.indices] = True
    #print(f'heg_mask, {heg_mask.shape}')
    return heg_mask

# ------------------
# 4. 对比学习损失模块
# ------------------
class ContrastiveLoss(nn.Module):  
    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, hg, hcp):
        """
        hg: gene embeddings [N, D]
        hcp: contextualized image embeddings [N, D]
        """
        # 归一化嵌入（余弦相似度需要）
        hg = F.normalize(hg, dim=-1)#range(-1,1)
        
        hcp = F.normalize(hcp, dim=-1)

        # 计算相似度矩阵 [N, N]
        sim_matrix = torch.mm(hg, hcp.T)  # (N, N)

        # 计算两个方向的对比损失
        labels = torch.arange(hg.size(0)).to(hg.device)  # 对角线是正样本对

        # Gene -> Path 方向损失 L_{gene|path}
        logits_g2p = sim_matrix / self.tau
        loss_g2p = F.cross_entropy(logits_g2p, labels)

        # Path -> Gene 方向损失 L_{path|gene}
        logits_p2g = sim_matrix.T / self.tau  # 转置矩阵
        loss_p2g = F.cross_entropy(logits_p2g, labels)

        # 总损失
        total_loss = loss_g2p + loss_p2g
        return total_loss
class MultiPairContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, hg, hcp, pos_indices, neg_indices, h_weight):
        """
        hg: [N, D] gene embeddings
        hcp: [N, D] image/contextual embeddings
        pos_indices: list of lists, e.g. [[1, 4], [0, 2], ...] — index of positives for each i
        neg_indices: list of lists — index of negatives for each i
        """
        hg = F.normalize(hg, dim=-1)
        hcp = F.normalize(hcp, dim=-1)

        loss = 0.0
        total_loss = 0.0
        N = hg.size(0)
        for i in range(N):
            # Gene -> Path 方向损失 L_{gene|path}
            anchor_g = hg[i]
            pos_hcp = hcp[pos_indices[i]]  # [n_pos, D]
            neg_hcp = hcp[neg_indices[i]]  # [n_neg, D]

            sim_pos = torch.matmul(pos_hcp, anchor_g) / self.tau  # [n_pos]
            sim_neg = torch.matmul(neg_hcp, anchor_g) / self.tau  # [n_neg]

            numerator = torch.exp(sim_pos).sum()
            denominator = numerator + torch.exp(sim_neg).sum()
            loss_g = -torch.log(numerator / denominator)
            

            # Path -> Gene 方向损失 L_{path|gene}
            anchor_c = hcp[i]
            pos_hg = hg[pos_indices[i]]
            neg_hg = hg[neg_indices[i]]

            sim_pos_c = torch.matmul(pos_hg, anchor_c) / self.tau  # [n_pos]
            sim_neg_c = torch.matmul(neg_hg, anchor_c) / self.tau  # [n_neg]

            numerator_c = torch.exp(sim_pos_c).sum()
            denominator_c = numerator_c + torch.exp(sim_neg_c).sum()
            loss_c = -torch.log(numerator_c / denominator_c)

            #loss += (loss_g + loss_c) / 2

            sample_loss = ((loss_g + loss_c) / 2) * h_weight[i]
            total_loss += sample_loss
        
        return total_loss / N  # mean loss
    
class MultiPairContrastiveLoss_onlyneg(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, hg, hcp, pos_indices, neg_indices):
        hg = F.normalize(hg, dim=-1)
        hcp = F.normalize(hcp, dim=-1)

        loss = 0.0
        N = hg.size(0)
        for i in range(N):
            anchor_g = hg[i]
            neg_hcp = hcp[neg_indices[i]]  # [n_neg, D]

            # Gene -> Path：只拉远负对
            sim_neg = torch.matmul(neg_hcp, anchor_g) / self.tau  # [n_neg]
            loss_g = torch.logsumexp(sim_neg, dim=0)  # log(∑ exp(sim_neg))

            anchor_c = hcp[i]
            neg_hg = hg[neg_indices[i]]

            # Path -> Gene：只拉远负对
            sim_neg_c = torch.matmul(neg_hg, anchor_c) / self.tau  # [n_neg]
            loss_c = torch.logsumexp(sim_neg_c, dim=0)

            # 取平均损失
            loss += (loss_g + loss_c) / 2

        return loss / N

def cross_entropy(preds, targets, reduction='none'):
    log_softmax = nn.LogSoftmax(dim=-1)
    loss = (-targets * log_softmax(preds)).sum(1)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()
class ContrastiveLoss_BLEEP(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, hg, hcp):
        logits = (hg @ hcp.T) / self.tau
        images_similarity = hcp @ hcp.T
        spots_similarity = hg @ hg.T
        targets = F.softmax(
            ((images_similarity + spots_similarity) / 2) / self.tau, dim=-1
        )
        spots_loss = cross_entropy(logits, targets, reduction='none')
        images_loss = cross_entropy(logits.T, targets.T, reduction='none')
        loss =  (images_loss + spots_loss) / 2.0 # shape: (batch_size)
        return loss.mean()
    
# ------------------
# 5. 主模型模块
# ------------------
class LocalCLIP(nn.Module):
    def __init__(self, gene_input_dim, image_input_dim, hidden_dim, num_heads, num_layers):
        super().__init__()
        self.gene_encoder = SpotGeneEmbeddingTransformer(gene_input_dim, hidden_dim)#frozen(gwt data)
        #self.image_encoder = ImageEncoder(image_input_dim, hidden_dim)
        self.pool = SelfAttentionPooling(image_input_dim)
        self.local_transformer = LocalTransformer(image_input_dim, hidden_dim, num_heads, num_layers)
        self.contrastive_loss = MultiPairContrastiveLoss()#ContrastiveLoss()/MultiPairContrastiveLoss/ContrastiveLoss_BLEEP

    def forward(self, gene_data, image_data, h_set):
        expr_mean = gene_data.mean(dim=1)
        expr_mean = (expr_mean - expr_mean.mean()) / expr_mean.std()
        expr_mean = expr_mean.sigmoid() 

        h_mask = get_heg_mask(gene_data)
        heg_expr = gene_data[:, h_mask]
        #print(f'heg_expr, {heg_expr.shape}')
        h_weight = heg_expr.mean(dim=1).clamp(min=1e-3)
        #print(f'h_weight, {h_weight.shape}')

        # 编码基因表达数据
        hg = self.gene_encoder(gene_data)#gene_data#
        #print(hg.shape)#(64,hidden_dim)
        # 编码病理图像数据
        hp = image_data

        # 构建 k-NN 邻居集
        h_k = h_set#self._build_knn_set(hp, image_loc, k_neighbors)
        #print(f"hp shape:{hp.shape}, hg shape:{hg.shape}")#(batch,cell,1536),(batch,4,cell,1536)
        hp = hp.permute(1, 0, 2)
        h_k = h_k.permute(2, 0, 1, 3)
        hcp_set = []
        for i in range(hp.shape[0]):
            hp_cell = hp[i]
            h_k_cell = h_k[i]
            #reducedim_x = self.reducedim(hp_cell, h_k_cell)
            hcp_set_cell = self.local_transformer(hp_cell, h_k_cell)
            #print(f"hcp_set_cell shape:{hcp_set_cell.shape}")#(128,512)
            hcp_set.append(hcp_set_cell)
        
        hcp_set_cat = torch.stack(hcp_set)
        #print(f"hcp_set shape:{hcp_set_cat.shape}")#(61,64,1536)
        hcp_set_cat = hcp_set_cat.permute(1, 0, 2)
        
        #hcp = self.pool(hcp_set_cat)
        hcp = hcp_set_cat.mean(1)

        #print(f"hcp shape:{hcp.shape}")#(64,579)


        alpha = 6
        pos_idx, neg_idx = get_pos_neg_indices(hg, expr_mean, alpha, n_pos=30, n_neg=50)

        # 计算对比损失
        loss = self.contrastive_loss(hg, hcp, pos_idx, neg_idx, h_weight)#
        return loss




# ------------------
# 7. 主程序
# ------------------
if __name__ == "__main__":
    # 配置参数
    config = {
        "gene_input_dim": 1000,
        "image_input_dim": 579,
        "hidden_dim": 50,
        "num_heads": 3,#embed_dim must be divisible by num_heads(3/8)
        "num_layers": 2,
        "lr": 1e-5,
        "batch_size": 1000,
        "epochs": 100
    }

    #获取边界
    # locs = pd.read_csv('D:/download/datasets/Visium_human/outs/iStar/locs-raw.tsv', sep='\t')
    # x = locs['x'], y = locs['y']
    # min_x, min_y = min(x), min(y)
    # max_x, max_y = max(x), max(y)
    # bbox = (min_x, min_y, max_x, max_y)#tuple(bbox[0])
    scaler = torch.cuda.amp.GradScaler()
    

    # 初始化组件
    prefix = sys.argv[1]
    img_data = get_embeddings(prefix)
    locs = get_locs(prefix, target_shape=img_data.shape[:2])
    
    #gene_data = np.load('/data/guobaiyun/pythonproject/scFoundation/Dataset/HBCHD_ultima/embedding_output/gene_embedding.npy')#(3996,3072(cell dim))a spot->a row
    gene_data = pd.read_csv(f'{prefix}cnts.tsv', sep='\t').drop(['spot'], axis=1).to_numpy()#Gene_Block
    neigh = 4

    factor = 16
    radius = int(read_string(f'{prefix}radius.txt'))
    radius = radius / factor
    
    dataset = MultiModalDataset(gene_data, img_data, locs, radius, neigh)#gene_data[idx], self.image_data[idx], self.h_set[idx]
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)
    print("data load\n")

    model = LocalCLIP(config["gene_input_dim"], config["image_input_dim"],
                      config["hidden_dim"], config["num_heads"], config["num_layers"])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=1e-5)
    # summary(model, input_size=[(1, 28, 28)], batch_size=config["batch_size"], device=device)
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
                with torch.cuda.amp.autocast():
                    loss = model(gene_data.to(device), image_data.to(device), h_set.to(device))
                # loss.backward()
                # # for name, param in model.named_parameters():
                # #     if param.grad is not None:
                # #         print(f"{name}: {param.grad.norm().item()}")
                # optimizer.step()

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                pbar.set_description(f'Epoch [{epoch+1}/{config["epochs"]}]')
                pbar.set_postfix(loss=loss.item())
                pbar.update(1)

                if loss.item() < 0.3:
                    break

                epoch_loss += loss.item()

            # 计算平均 loss 并记录
            avg_loss = epoch_loss / len(dataloader)
            loss_history.append(avg_loss)

    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig(f'{prefix}outputs/training_loss_align.png')

    localt_state_dict = model.local_transformer.state_dict()
    torch.save(localt_state_dict, f'{prefix}outputs/localtransformer_HIPT_testhexreducedimmultilarge_weightidx.pth')
    # localp_state_dict = model.pool.state_dict()
    # torch.save(localp_state_dict, f'{prefix}outputs/pool_HIPT_testhex.pth')

    # save_model = torch.load(f'{prefix}outputs/pool_HIPT_testhex.pth')
    # print(save_model)

    # #如果您想查看模型的参数，可以进一步打印
    # for name, param in save_model.named_parameters():
    #     print(f"Name: {name}, Shape: {param.shape}")

