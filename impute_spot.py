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
import huggingface_hub
from gigapath.pipeline import tile_one_slide
from gigapath.preprocessing.data.slide_utils import find_level_for_target_mpp
from gigapath.pipeline import load_tile_slide_encoder
from gigapath.pipeline import run_inference_with_tile_encoder
from gigapath.pipeline import run_inference_with_slide_encoder

from utils import get_embeddings, get_disk_mask, read_string, get_locs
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

class GeneEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        return self.fc(x)

# ------------------
# 1. 数据预处理模块
# ------------------
class MultiModalDataset(Dataset):
    def __init__(self, gene_data, image_data, image_locs, radius, k_neighbors):
        mask = get_disk_mask(radius)
        self.gene_data = gene_data  # 基因表达数据
        self.image_data = image_data  # 病理图像数据
        self.h_set = build_knn_set(image_data, image_locs, k_neighbors)
        self.mask = mask
        #print(f"x shape:{self.image_data.shape}, h_set shape:{self.h_set.shape}")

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
                FeedForward(input_size, 512),
                FeedForward(512, 512),
                FeedForward(512, 512),
                FeedForward(512, 512))
        self.net_out = FeedForward(
                512, output_size,
                activation=ELU(alpha=0.01, beta=0.01))
    
    def inp_to_lat(self, x):
        return self.net_lat.forward(x)

    def lat_to_out(self, x, indices=None):
        x = self.net_out.forward(x, indices)
        
        return x

    def forward(self, x, indices=None):
        # print(indices)
        x = self.inp_to_lat(x)
        x = self.lat_to_out(x, indices)
       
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

ImageEncoder = tile_encoder

# ------------------
# 3. LocalTransformer 模块
# ------------------
class LocalTransformer(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim=1536):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, hp, h_k, neigh):
        hp_expanded = hp.unsqueeze(1)
        sp = torch.cat((hp_expanded, h_k), dim=1)#(64,5,1536)
        sp = sp.permute(1, 0, 2)
        #print(sp.shape)#(5,64,1536)

        hcp = self.transformer(sp)

        # out_list = [None]*neigh
        # for i in range(neigh):
        #     out_list[i] = self.output_layer(hcp[i,:,:])
        # out_list = [self.output_layer(hcp[i, :, :]) for i in range(neigh + 1)]

        # out_tensor = torch.stack(out_list, dim=0)
        #print(out_list[0])#(64,1536)
        # sp: (K+1, batch_size, hidden_dim)
        #print(f"out_tensor: {out_tensor.shape}")#(51,128,1536)
        return hcp#out_tensor/hcp
    
class LocalTransformer_added(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim=1536):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(hidden_dim, output_dim)#取最后一个时间步的输出

    def forward(self, hp):
        hcp = self.transformer(hp)
        output = self.output_layer(hcp[-1,:,:])
        #print(hcp[-1,:,:].shape)#(64,1536)
        # sp: (K+1, batch_size, hidden_dim)
        return output

# ------------------
# 4. 对比学习损失模块
# ------------------
class ContrastiveLoss(nn.Module):
    # def __init__(self, temperature=0.1):
    #     super().__init__()
    #     self.temperature = temperature

    # def forward(self, hg, hcp):
    #     # hg: (batch_size, hidden_dim)
    #     # hcp: (batch_size, hidden_dim)
    #     sim_matrix = F.cosine_similarity(hg.unsqueeze(1), hcp.unsqueeze(0), dim=-1)
    #     labels = torch.arange(hg.size(0)).to(hg.device)
    #     loss = F.cross_entropy(sim_matrix / self.temperature, labels)
    #     return loss
    
    # def __init__(self, tau=0.07):
    #     super(ContrastiveLoss, self).__init__()
    #     self.tau = tau

    # def forward(self, H_G, H_CP):
    #     N = H_G.size(0)
        
    #     # Compute gene-to-path loss
    #     numerator_gene_to_path = torch.exp(torch.mm(H_G, H_CP.t()) / self.tau)
    #     denominator_gene_to_path = torch.sum(numerator_gene_to_path, dim=1)
    #     L_gene_to_path = -torch.mean(torch.log(denominator_gene_to_path))
        
    #     # Compute path-to-gene loss
    #     numerator_path_to_gene = torch.exp(torch.mm(H_CP, H_G.t()) / self.tau)
    #     denominator_path_to_gene = torch.sum(numerator_path_to_gene, dim=1)
    #     L_path_to_gene = -torch.mean(torch.log(denominator_path_to_gene))
        
    #     # Combine both losses
    #     LocalCLIP = L_gene_to_path + L_path_to_gene
        
    #     return LocalCLIP
    
    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, hg, hcp):
        """
        hg: gene embeddings [N, D]
        hcp: contextualized image embeddings [N, D]
        """
        # 归一化嵌入（余弦相似度需要）
        hg = F.normalize(hg, dim=-1)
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

# ------------------
# 5. 主模型模块
# ------------------
class LocalCLIP(nn.Module):
    def __init__(self, gene_input_dim, hidden_dim, num_heads, num_layers, output_dim):
        super().__init__()
        self.gene_encoder = GeneEncoder(gene_input_dim, hidden_dim)#frozen(gwt data)
        #self.image_encoder = ImageEncoder(image_input_dim, hidden_dim)
        self.local_transformer = LocalTransformer(hidden_dim, num_heads, num_layers)#pretrained
        self.local_transformer_added = LocalTransformer_added(hidden_dim, num_heads, num_layers)
        self.mlp = MLP(hidden_dim, 512, output_dim)
        
        
    def forward(self, gene_data, image_data, h_set, neigh, indices=None):
        #cell_level
        hp = image_data#self.image_encoder(image_data)
        hp = self.gene_encoder(hp)
        # 构建 k-NN 邻居集
        h_k = h_set#self._build_knn_set(hp, image_loc, k_neighbors)
        #print(hp.shape, h_k.shape)#(64,1536),(64,4,1536)
        # 局部上下文建模
        #hcp_set = self.local_transformer(hp, h_k, neigh)
        #print(f"hcp_set: {hcp_set.shape}")#(51, 128, 1536)

        #hcp_set_trans = self.local_transformer_added(hcp_set)
        #print(f"hcp_set_trans: {hcp_set_trans.shape}")#(128, 1536)
        #hcp_set_trans_norm = F.softplus(hcp_set_trans)
        #print(hcp_set_trans_norm)
        pred_gene = self.mlp(hp, indices)
        
        # pred_gene = pred_gene.mean(-2)
        # print(f"pred_gene: {pred_gene.shape}, {gene_data.shape}")#(128,313)
        #print(pred_gene)
        loss = ((pred_gene - gene_data)**2).mean()
        rmse = loss**0.5
        #print(f"loss: {loss}, {loss.shape}")

        return rmse, pred_gene


# ------------------
# 6. 训练流程模块
# ------------------
def train(model, dataloader, optimizer, epoch, num_epochs):
    model.train()
    #loop = tqdm(total=len(dataloader), position=epoch)
    for gene_data, image_data, h_set in dataloader:
        optimizer.zero_grad()
        loss = model(gene_data, image_data, h_set)
        loss.backward()
        optimizer.step()

def mkdir(path):
    dirname = os.path.dirname(path)
    if dirname != '':
        os.makedirs(dirname, exist_ok=True)

def save_pickle(x, filename):
    mkdir(filename)
    with open(filename, 'wb') as file:
        pickle.dump(x, file)
    print(filename)

def predict_single_out(model, gene_batch, img_batch, h_set_batch, idx_grp, name_grp, neigh, y_range):
    gene_batch = torch.tensor(gene_batch, device=device)
    img_batch = torch.tensor(img_batch, device=device)
    h_set_batch = torch.tensor(h_set_batch, device=device)

    img_batch = model.gene_encoder(img_batch)
    y = model.mlp(img_batch, idx_grp)

    #_, y = model(gene_batch, img_batch, h_set_batch, neigh, indices=idx_grp)
    y = y.cpu().detach().numpy()
    #print(f"y: {y.shape}")
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    # y[y < 0.01] = 0.0
    # y[y > 1.0] = 1.0
    return y

def predict(model, gene_batches, img_batches, h_set_batches, name_list, neigh, cnts_range):
    #gene较多，分批
    batch_size_outcome = 100
    idx_list = np.arange(len(name_list))
    n_groups_outcome = len(idx_list) // batch_size_outcome + 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)
    prefix = '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/'
    for idx_grp in idx_groups:
        name_grp = name_list[idx_grp]
        y_ran = cnts_range[idx_grp]
        y_grp = np.concatenate([predict_single_out(model, gene_batch, img_batch, h_set_batch, idx_grp, name_grp, neigh, y_ran) for gene_batch, img_batch, h_set_batch in zip(gene_batches, img_batches, h_set_batches)])
        for i, name in enumerate(name_grp):
            save_pickle(y_grp[..., i], f'{prefix}cnts/{name}.pickle')
    #loss, pred_gene = torch.cat([model(torch.tensor(gene_batch, device=device), torch.tensor(img_batch, device=device), torch.tensor(h_set_batch, device=device), neigh) for gene_batch, img_batch, h_set_batch in zip(gene_batches, img_batches, h_set_batches)], dim=0)
    #print(f"pred gene shape: {pred_gene.shape}")
    # pred_numpy = pred_gene.cpu().detach().numpy()
    # pred_numpy.to_csv('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/enhanced.tsv', sep='\t', index=False)

def normalize(cnts):

    cnts = cnts.copy()

    # TODO: check if adjsut_weights in extract_features can be skipped
    # embs_mean = np.nanmean(embs, (0, 1))
    # embs_std = np.nanstd(embs, (0, 1))
    # embs -= embs_mean
    # embs /= embs_std + 1e-12

    cnts_min = cnts.min(0)
    cnts_max = cnts.max(0)
    cnts -= cnts_min
    cnts /= (cnts_max - cnts_min) + 1e-12

    return cnts, (cnts_min, cnts_max)

# ------------------
# 7. 主程序
# ------------------
if __name__ == "__main__":
    # 配置参数
    config = {
        "gene_input_dim": 3072,
        "gene_numbers": 313,
        "hidden_dim": 1536,
        "num_heads": 8,
        "num_layers": 2,
        "lr": 2e-5,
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
    #img_data = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/output/fileshe.jpg/tile_embeds.npy')
    img_data = np.load('/data/guobaiyun/pythonproject/scFoundation/Dataset/Visium_human/embedding_output/gene_embedding.npy')
    img_locs = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/output/fileshe.jpg/tile_coords.npy')
    gene = pd.read_csv('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/cnts.tsv', sep='\t').drop(['spot'], axis=1)#.to_numpy()
    cnts = gene.to_numpy()
    gene_name = gene.columns

    cnts, (cnts_min, cnts_max) = normalize(cnts)

    factor = 16
    radius = int(read_string(f'/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/radius.txt'))
    radius = radius / factor

    neigh = 50
    dataset = MultiModalDataset(cnts, img_data, img_locs, radius, neigh)#gene_data[idx], self.image_data[idx], self.h_set[idx]
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

    

    mask_size = dataset.mask.sum()
    print(f"mask{mask_size} mask size{mask_size.shape}")#(11,11)
    # embs[~mask] = np.nan
    cnts_range = np.stack([cnts_min, cnts_max], -1)
    cnts_range /= mask_size    

    model = LocalCLIP(config["gene_input_dim"], config["hidden_dim"], config["num_heads"], config["num_layers"], config["gene_numbers"])
    model.to(device)
    #load pretrained
    localt_state_dict = torch.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/localtransformer.pth')
    localg_state_dict = torch.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/gene_encoder.pth')
    model.gene_encoder.load_state_dict(localg_state_dict)

    #frozen pretrained
    for param in model.local_transformer.parameters():
        param.requires_grad = False
    for param in model.gene_encoder.parameters():
        param.requires_grad = False
    
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(f"Training Name: {name}, Shape: {param.shape}")
    #     else:
    #         print(f"Frozen Name: {name}, Shape: {param.shape}")

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config["lr"], weight_decay=1e-5)
    
    # Warm-up 调度器
    # warmup_epochs = 10
    # warmup_scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: (epoch + 1) / warmup_epochs)

    # # Step Decay 调度器
    # step_scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

    # # 组合调度器
    # scheduler = SequentialLR(
    #     optimizer,
    #     schedulers=[warmup_scheduler, step_scheduler],
    #     milestones=[warmup_epochs]  # Warm-up 结束后切换到 Step Decay
    # )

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
                loss, _ = model(gene_data.to(device), image_data.to(device), h_set.to(device), neigh)
                loss.backward()
                optimizer.step()
                pbar.set_description(f'Epoch [{epoch+1}/{config["epochs"]}]')
                pbar.set_postfix(loss=loss.item())
                pbar.update(1)

                epoch_loss += loss.item()
            #scheduler.step()
            
            # 计算平均 loss 并记录
            avg_loss = epoch_loss / len(dataloader)
            loss_history.append(avg_loss)

    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig('training_spot_loss.png')
    #torch.save(model, '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/model.pth')

    #predict
    model.eval()
    torch.cuda.empty_cache()
    batch_size_row = 50
    n_batches_row = cnts.shape[0] // batch_size_row + 1
    gene_batches = np.array_split(cnts, n_batches_row)
    img_batches = np.array_split(img_data, n_batches_row)
    #locs_batches = np.array_split(img_locs, n_batches_row)

    h_set = build_knn_set(img_data, img_locs, neigh)
    h_set_batches = np.array_split(h_set, n_batches_row)
    # print(f"gene batches: {len(gene_batches)}, {gene_batches[0].shape}")
    # print(f"img batches: {len(img_batches)}, {img_batches[0].shape}")
    # print(f"h_set batches: {len(h_set_batches)}, {h_set_batches[0].shape}")
    # print(gene_data.shape, img_data.shape, h_set.shape)

    predict(model, gene_batches, img_batches, h_set_batches, gene_name, neigh, cnts_range)