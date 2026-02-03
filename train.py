import os
from copy import deepcopy
from time import time
import torch.nn as nn
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from utils import load_pickle, save_pickle
from torch.optim.lr_scheduler import SequentialLR, StepLR, CosineAnnealingLR, LambdaLR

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
            #print("-------------forward by indices------------------\n")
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
                # FeedForward(input_size, 256),
                # FeedForward(256, 256),
                # FeedForward(256, 256),
                # FeedForward(256, 256)
                FeedForward(input_size, 512),
                FeedForward(512, 512),
                FeedForward(512, 512),
                FeedForward(512, 512)
                )
        self.net_out = FeedForward(
                512, output_size,
                activation=ELU(alpha=0.01, beta=0.01))
    
    def inp_to_lat(self, x):
        return self.net_lat.forward(x)

    def lat_to_out(self, x, indices=None):
        x = self.net_out.forward(x, indices)
        return x

    def forward(self, x, indices=None):
        x = self.inp_to_lat(x)
        x = self.lat_to_out(x, indices)
        return x
    
class MLP_reducedim(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP_reducedim, self).__init__()
        self.net_lat = nn.Sequential(
                FeedForward(input_size, 1024),
                FeedForward(1024, 512),
                FeedForward(512, 512),
                FeedForward(512, 512)
                )
        self.net_out = FeedForward(
                512, output_size,
                activation=ELU(alpha=0.01, beta=0.01))
    
    def inp_to_lat(self, x):
        return self.net_lat.forward(x)

    def lat_to_out(self, x, indices=None):
        x = self.net_out.forward(x, indices)
        return x

    def forward(self, hp, h_k, indices=None):
        hp_expanded = hp.unsqueeze(1)
        sp = torch.cat((hp_expanded, h_k), dim=1)#(128,5,579)
        sp = sp.permute(1, 0, 2)
        x = self.inp_to_lat(sp)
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

#ImageEncoder = tile_encoder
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
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim)* 0.1)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)#, dropout=0.1, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)#取最后一个时间步的输出

    def forward(self, sp):#hp, h_k/sp

        ##input: sp
        hcp = self.transformer(sp)#self.transformer(sp)
        hcp = self.layer_norm(hcp)
        ##output

        ##input: hp, h_k
        # hp_expanded = hp.unsqueeze(1)
        # sp = torch.cat((hp_expanded, h_k), dim=1)#(64,5,1536)
        # sp = sp.permute(1, 0, 2)
        #print(sp.shape)#(5,64,1536)
        
        # batch_size = sp.size(0)#hp/sp
        # # 添加可学习的[CLS]标记到序列开头
        # cls_tokens = self.cls_token.expand(batch_size, -1, -1)#(batch_size, 1, hidden_dim)
        # cls_tokens = cls_tokens.permute(1, 0, 2)
        # #print(f"shape: {sp.shape}, {cls_tokens.shape}")
        # x = torch.cat([cls_tokens, sp], dim=0)

        # x = self.transformer(x)
        # x = self.layer_norm(x)
        ##output
        
        return hcp#hcp[:, 0, :]/x[0, :, :]

class GraphConvolutionLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer, self).__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features)* 0.1)#C*C;torch.randn(1, 1, hidden_dim)* 0.1
        # self.weight = nn.Parameter(torch.empty(in_features, out_features))
        # nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, adj_matrix, input_features):#pcc_matrix, Fx.T
        # Perform GCN update: output = activation(I * input_features * Wg)
        # I is the co-expression intensity matrix, adj_matrix is used here
        # adj_matrix = torch.tensor(adj_matrix, device=device, dtype=torch.float32)

        support = torch.matmul(input_features, self.weight)  # FxWg
        output = torch.matmul(adj_matrix, support) + self.bias#  I * (FxWg)
        return output.T


# Co-expression Intensity-Based Gene-Correlation Graph (CIGC-Graph)
class CIGCGraphNetwork(nn.Module):
    def __init__(self, N, C):
        super(CIGCGraphNetwork, self).__init__()
        self.N = N  # Number of genes (nodes)
        self.C = C  # Number of channels/features(spot numbers)

        # Graph Convolution Layer
        self.gcn_layer = GraphConvolutionLayer(C, C)
        self.dropout = nn.Dropout(0.2)

        self.saved_I = False

    def normalize_adjacency(self, adj):
        adj = torch.tensor(adj, device='cuda', dtype=torch.float32)
        
        # 去除对角线（去掉自环权重，避免重复计算）
        adj.fill_diagonal_(0)
        #filter
        threshold = torch.quantile(adj, 0.9)  # 计算75分位
        adj = torch.where(adj >= threshold, adj, torch.zeros_like(adj))  # 过滤小值

        I = torch.eye(adj.shape[0], device='cuda')
        adj = adj + I  # Self-loop
        D = torch.diag(torch.sum(adj, dim=1))
        D_inv = torch.inverse(D)
        
        # adj.fill_diagonal_(1.0)
        # # 行归一化（保留负值符号）
        # row_sums = torch.sum(torch.abs(adj), dim=1, keepdim=True) + 1e-6
        # normalized_adj = adj / row_sums

        return torch.matmul(D_inv, adj)#torch.matmul(D_inv, adj)/normalized_adj

    def forward(self, Fx, I, a):#(batch_size, gene_num), pcc_matrix
        """
        Forward pass for the CIGC-Graph network.

        Parameters:
        Fx (Tensor): The encoded features of noised HR ST maps (N x C)
        I (Tensor): The co-expression intensity-based correlation matrix (N x N)

        Returns:
        F_out_x (Tensor): The output gene features after the graph convolution (N x C)
        """
        I = self.normalize_adjacency(I)#torch.tensor(I, device=device, dtype=torch.float32)
        if not self.saved_I:
            torch.save(I.cpu(), '/data/guobaiyun/pythonproject/prov-gigapath/I_normalize.pt')
            print("I_normalize write done\n")
            self.saved_I = True
        
        # Apply Graph Convolution
        F_mid_x = F.relu(self.gcn_layer(I, Fx.T))  # I * Fx * Wg and apply ReLU/leaky_relu
        F_mid_x = self.dropout(F_mid_x)
        #print(f"F_mid shape{F_mid_x.shape}, Fx shape{Fx.shape}")
        F_out = a * F_mid_x + (1 - a) * Fx
        return F_out

class PCCGCNEmbedding(nn.Module):
    def __init__(self, N, C):
        super(PCCGCNEmbedding, self).__init__()
        self.gcn = GraphConvolutionLayer(N, C)
        self.dropout = nn.Dropout(0.2)

    def normalize_adjacency(self, adj):
        # 标准对称归一化 D^(-1) A
        adj = torch.tensor(adj, device='cuda', dtype=torch.float32)
        adj = adj.clone()
        adj.fill_diagonal_(0)  # 移除自环
        threshold = torch.quantile(adj, 0.9)
        adj = torch.where(adj >= threshold, adj, torch.zeros_like(adj))  # 保留强关联
        I = torch.eye(adj.shape[0], device='cuda')
        adj = adj + I  # 添加自环

        ##D_inv = torch.diag(1.0 / (adj.sum(dim=1) + 1e-6))
        D = torch.diag(torch.sum(adj, dim=1))
        D_inv = torch.inverse(D)

        # deg = torch.sum(adj, dim=1)
        # deg_inv_sqrt = torch.pow(deg + 1e-6, -0.5)  # 防止除零
        # deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        # D_inv_sqrt = torch.diag(deg_inv_sqrt)
        # A_norm = D_inv_sqrt @ adj @ D_inv_sqrt

        return torch.matmul(D_inv, adj)#torch.matmul(D_inv, adj)/A_norm

    def forward(self, pcc_mat):
        """
        pcc_mat: PCC矩阵 (N x N)，作为图结构
        返回: 每个节点的 GCN embedding (N x out_dim)
        """
        A_norm = self.normalize_adjacency(pcc_mat)
        identity_input = torch.eye(pcc_mat.shape[0], device='cuda')  # N x N
        out = (self.gcn(A_norm, identity_input)).T  # (N x out_dim)
        out = F.relu(out)
        out = self.dropout(out)
        return out

# ------------------
# 5. 主模型模块
# ------------------
class LocalCLIP(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_layers, output_dim, batch_size):
        super().__init__()
        #self.gene_encoder = GeneEncoder(gene_input_dim, hidden_dim)#frozen(gwt data)
        #self.image_encoder = ImageEncoder(image_in
        # put_dim, hidden_dim)
        self.mlp_dim = 2 * hidden_dim
        self.pool = SelfAttentionPooling(hidden_dim)
        self.local_transformer = LocalTransformer(hidden_dim, num_heads, num_layers)#pretrained
        self.local_transformer_added = LocalTransformer_added(hidden_dim, num_heads, num_layers)
        self.mlp = MLP(self.mlp_dim, 512, batch_size)#batch_size/putput_dim
        self.cigc = PCCGCNEmbedding(output_dim, batch_size)#CIGCGraphNetwork
        self.mse_loss = nn.MSELoss()
        self.huber_loss = nn.HuberLoss(delta=20)
    
    def inp_to_lat(self, hp, h_k):
        hp = hp.permute(1, 0, 2)
        h_k = h_k.permute(2, 0, 1, 3)
        hcp_set = []
        for i in range(hp.shape[0]):
            hp_cell = hp[i]
            h_k_cell = h_k[i]
            #reducedim_x = self.reducedim(hp_cell, h_k_cell)
            hcp_set_cell = self.local_transformer(hp_cell, h_k_cell)
            # #hcp_set_cell_trans = self.local_transformer_added(hcp_set_cell)
            hcp_cat = torch.cat([hcp_set_cell, hp_cell], dim=1)
            #print(f"hcp_set_cell shape:{hcp_set_cell.shape}")#(128,512)
            hcp_set.append(hcp_cat)
        
        hcp_set_cat = torch.stack(hcp_set)
        #print(f"hcp_set shape:{hcp_set_cat.shape}")#(61,64,1536)
        hcp_set_cat = hcp_set_cat.permute(1, 0, 2)#(batch_size, num_cells, embedding_dim)
        #hcp = self.pool(hcp_set_cat)#(128,579)

        return hcp_set_cat#hcp/hcp_set_cat
    
    def lat_to_out(self, x, pcc_matrix, ratio, indices=None):
        y = self.mlp(x, indices)
        pcc_embs = self.cigc(pcc_matrix)#(1000,256)
        pred = torch.einsum("bcd,gd->bcg", y, pcc_embs)# + self.gene_bias
        pred = pred.mean(1)

        #self.l1_term = y.abs().mean()
        
        #print(f"y shape:{y.shape}")#cell(batch_size, cell_num, gene_dim)
        #y = y.mean(1)#spot level
        #f_mix = self.cigc(y, pcc_matrix, ratio)
        
        return pred#f_mix/y/pred
        
    def forward(self, gene_data, image_data, h_set, pcc_mat, ratio, indices=None):
        #cell_level
        hp = image_data#self.image_encoder(image_data)

        # 构建 k-NN 邻居集
        h_k = h_set#self._build_knn_set(hp, image_loc, k_neighbors)
        #print(f"hp shape:{hp.shape}, h_k shape:{h_k.shape}")#(64,1536),(64,4,1536)
        
        hcp_set_trans_norm = self.inp_to_lat(hp, h_k)#F.softplus(hcp_set_trans)
        #print(hcp_set_trans_norm.shape)
        pred_gene = self.lat_to_out(hcp_set_trans_norm, pcc_mat, ratio)
        
        y_mean_pred = pred_gene#pred_gene/pred_gene.mean(1)

        gene_mean = y_mean_pred.mean(dim=0)
        # gene_weights = 1.0 / (gene_mean + 1e-6)
        # gene_weights = gene_weights / gene_weights.mean()# optional normalize to mean 1

        # # 使用 softlog 函数构造温和的加权因子，表达低的略微提高
        weights = torch.log1p(gene_mean.max() / (gene_mean + 1e-6))
        alpha = 0.6  # 控制重心，越接近 1 越重视高表达
        final_weights = alpha + (1 - alpha) * weights
        final_weights = final_weights / final_weights.mean()
        #final_weights_expanded = final_weights.unsqueeze(1)
        

        #low expression factor
        # low_gene_bonus = torch.exp(-gene_mean)  # 表达低 → 值大
        # final_weights = 1.0 + 0.3 * low_gene_bonus

        # spot_mean = gene_data.mean(dim=1)  # shape: (batch,)
        # spot_weights = torch.log1p(spot_mean.max() / (spot_mean + 1e-6))
        # beta = 0.9  # 控制强度
        # spot_weights = beta + (1 - beta) * spot_weights
        # spot_weights = spot_weights / spot_weights.mean()
        # spotwise_weights = spot_weights.view(-1, 1)
        # genewise_weights = final_weights.view(1, -1)
        # combined_weights = spotwise_weights * genewise_weights

        #print(f"ypred:{y_mean_pred.shape}")#(128,313)
        
        # mask = (gene_data > 0).float()
        # weighted_diff = (((y_mean_pred - gene_data)**2 * final_weights_expanded))
        # masked_mse = weighted_diff * mask
        # mse_loss = masked_mse.sum() / mask.sum()

        mse_loss = (((y_mean_pred - gene_data)**2 * final_weights)).mean()
        rmse = mse_loss**0.5
        

        # lambda_l1 = 1e-5  # ← 可调超参数（建议从 1e-5 或更小开始试验）
        # l1_reg = lambda_l1 * y_mean_pred.abs().mean()#self.l1_term/y_mean_pred.abs().mean()  # 或 .sum()，不过 .mean() 更稳定

        #huberloss
        # huber_loss = self.huber_loss(y_mean_pred, gene_data)
        # rmse = huber_loss

        total_loss = mse_loss# + l1_reg

        return total_loss, rmse
    
def get_model(dataset, config, device, prefix, pcc_matrix):
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True)
    model = LocalCLIP(config["hidden_dim"], config["num_heads"], config["num_layers"], config["gene_numbers"], config["batch_size"])
    model.to(device)
    
    #pcc_matrix = pd.read_csv(f'{prefix}pcc_ori100_reorder.tsv', sep='\t').drop(['Unnamed: 0'], axis=1).to_numpy()#
    CIGC_ratio = config["ratio"]

    localt_state_dict = torch.load(f'{prefix}outputs/localtransformer_HIPT_testhex.pth')
    # localp_state_dict = torch.load(f'{prefix}outputs/pool_HIPT_testhex.pth')

    model.local_transformer.load_state_dict(localt_state_dict)
    #model.pool.load_state_dict(localp_state_dict)

    #frozen pretrained
    for param in model.local_transformer.parameters():
        param.requires_grad = False
    for param in model.pool.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=config["lr"], weight_decay=1e-3)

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
            for image_data, gene_data, h_set in dataloader:
                optimizer.zero_grad()
                loss, rmse = model(gene_data.to(device), image_data.to(device), h_set.to(device), pcc_matrix, CIGC_ratio)
                loss.backward()
                # if epoch % 100 == 0:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        print(f"{name}: {param.grad.norm().item()}")  # 计算梯度范数

                optimizer.step()
                pbar.set_description(f'Epoch [{epoch+1}/{config["epochs"]}]')
                pbar.set_postfix(loss=rmse.item())
                pbar.update(1)

                epoch_loss += rmse.item()
            scheduler.step()
            
            # 计算平均 loss 并记录
            avg_loss = epoch_loss / len(dataloader)
            loss_history.append(avg_loss)

    

    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig(f'{prefix}outputs/training_loss.png')

    return model