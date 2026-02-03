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
    def __init__(self, gene_data, image_data, image_locs, k_neighbors):
        self.gene_data = gene_data  # 基因表达数据
        self.image_data = image_data  # 病理图像数据
        self.h_set = build_knn_set(image_data, image_locs, k_neighbors)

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

# ------------------
# 2. 编码器模块
# ------------------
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

ImageEncoder = tile_encoder

# ------------------
# 3. LocalTransformer 模块
# ------------------
class LocalTransformer(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim=1536):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim)* 0.01)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # self.output_layer = nn.Linear(hidden_dim, output_dim)#取最后一个时间步的输出
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, hp, h_k):
        hp_expanded = hp.unsqueeze(1)
        sp = torch.cat((hp_expanded, h_k), dim=1)#(64,5,1536)
        sp = sp.permute(1, 0, 2)
        #print(sp.shape)#(5,64,1536)
        
        batch_size = hp.size(0)
        # 添加可学习的[CLS]标记到序列开头
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        cls_tokens = cls_tokens.permute(1, 0, 2)
        x = torch.cat([cls_tokens, sp], dim=0)

        x = self.transformer(x)
        x = self.layer_norm(x)
        #print(hcp[-1,:,:].shape)#(64,1536)
        # sp: (K+1, batch_size, hidden_dim)
        return x[0, :, :]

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

# ------------------
# 5. 主模型模块
# ------------------
class LocalCLIP(nn.Module):
    def __init__(self, gene_input_dim, image_input_dim, hidden_dim, num_heads, num_layers):
        super().__init__()
        self.gene_encoder = GeneEncoder(gene_input_dim, hidden_dim)#frozen(gwt data)
        #self.image_encoder = ImageEncoder(image_input_dim, hidden_dim)
        self.local_transformer = LocalTransformer(hidden_dim, num_heads, num_layers)
        self.contrastive_loss = ContrastiveLoss()

    def forward(self, gene_data, image_data, h_set):
        # 编码基因表达数据
        hg = self.gene_encoder(gene_data)#gene_data
        #print(hg.shape)#(64,hidden_dim)
        # 编码病理图像数据
        hp = image_data#self.image_encoder(image_data)

        # 构建 k-NN 邻居集
        h_k = h_set#self._build_knn_set(hp, image_loc, k_neighbors)
        #print(hp.shape, h_k.shape)#(64,1536),(64,4,1536)
        # 局部上下文建模
        hcp = self.local_transformer(hp, h_k)
        #print(hcp.shape)#(64,1536)
        # 计算对比损失
        loss = self.contrastive_loss(hg, hcp)
        return loss


# ------------------
# 7. 主程序
# ------------------
if __name__ == "__main__":
    # 配置参数
    config = {
        "gene_input_dim": 3072,
        "image_input_dim": 1536,
        "hidden_dim": 1536,
        "num_heads": 8,#embed_dim must be divisible by num_heads
        "num_layers": 2,
        "lr": 2e-5,
        "batch_size": 64,
        "epochs": 400
    }

    #获取边界
    # locs = pd.read_csv('D:/download/datasets/Visium_human/outs/iStar/locs-raw.tsv', sep='\t')
    # x = locs['x'], y = locs['y']
    # min_x, min_y = min(x), min(y)
    # max_x, max_y = max(x), max(y)
    # bbox = (min_x, min_y, max_x, max_y)#tuple(bbox[0])

    

    # 初始化组件
    img_data = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/locs_200/output/fileshe.jpg/tile_embeds.npy')
    img_locs = np.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/preprocessing/locs_200/output/fileshe.jpg/tile_coords.npy')
    gene_data = np.load('/data/guobaiyun/pythonproject/scFoundation/Dataset/Visium_human/embedding_output/gene_embedding_200.npy')#(3996,3072(cell dim))a spot->a row
    neigh = 4

    #normalize
    # from sklearn.preprocessing import MinMaxScaler
    # scaler = MinMaxScaler()
    # img_data = scaler.fit_transform(img_data)
    # gene_data = scaler.fit_transform(gene_data)

    dataset = MultiModalDataset(gene_data, img_data, img_locs, neigh)#gene_data[idx], self.image_data[idx], self.h_set[idx]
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
                
                loss = model(gene_data.to(device), image_data.to(device), h_set.to(device))
                loss.backward()
                optimizer.step()
                # if loss.item() < 0.4:
                #     break
                pbar.set_description(f'Epoch [{epoch+1}/{config["epochs"]}]')
                pbar.set_postfix(loss=loss.item())
                pbar.update(1)

                epoch_loss += loss.item()

            # 计算平均 loss 并记录
            avg_loss = epoch_loss / len(dataloader)
            loss_history.append(avg_loss)

    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig('training_loss_align.png')

    localt_state_dict = model.local_transformer.state_dict()
    localg_state_dict = model.gene_encoder.state_dict()
    torch.save(localt_state_dict, '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/localtransformer_200.pth')
    torch.save(localg_state_dict, '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/gene_encoder_200.pth')

    # save_model = torch.load('/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/outputs/gene_encoder.pth')
    # print(save_model)

    # #如果您想查看模型的参数，可以进一步打印
    # for name, param in save_model.named_parameters():
    #     print(f"Name: {name}, Shape: {param.shape}")

