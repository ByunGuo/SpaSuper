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

# ------------------
# Spatial encoder
# ------------------
class LocalTransformer(nn.Module):
    def __init__(self, image_input_dim, hidden_dim, num_heads, num_layers):
        super().__init__()
        #print(image_input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, image_input_dim)* 0.01)
        encoder_layer = nn.TransformerEncoderLayer(d_model=image_input_dim, nhead=num_heads)#, dim_feedforward=feedforward_dim
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(image_input_dim)
        self.output_proj = nn.Linear(image_input_dim, hidden_dim)
        

    def forward(self, hp, h_k):#(5,128,512)

        hp_expanded = hp.unsqueeze(1)
        sp = torch.cat((hp_expanded, h_k), dim=1)
        sp = sp.permute(1, 0, 2)
        cls_tokens = self.cls_token.expand(hp.size(0), -1, -1)#(batch_size, 1, hidden_dim)
        cls_tokens = cls_tokens.permute(1, 0, 2)
        x = torch.cat([cls_tokens, sp], dim=0)

        x = self.transformer(x)
        x = self.layer_norm(x)    

        cls_output = x[0, :, :]
        out = self.output_proj(cls_output)
        return out

  

class GraphConvolutionLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer, self).__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features)* 0.1)#C*C;torch.randn(1, 1, hidden_dim)* 0.1
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, adj_matrix, input_features):#pcc_matrix, Fx.T
        support = torch.matmul(input_features, self.weight)  # FxWg
        output = torch.matmul(adj_matrix, support) + self.bias#  I * (FxWg)
        return output.T

class PCCGCNEmbedding(nn.Module):
    def __init__(self, N, C):
        super(PCCGCNEmbedding, self).__init__()
        self.gcn = GraphConvolutionLayer(N, C)
        self.dropout = nn.Dropout(0.2)

    def normalize_adjacency(self, adj):
        adj = torch.tensor(adj, device='cuda', dtype=torch.float32)
        adj = adj.clone()
        adj.fill_diagonal_(0)
        
        threshold = torch.quantile(adj, 0.9)
        adj = torch.where(adj >= threshold, adj, torch.zeros_like(adj))#threshold
        I = torch.eye(adj.shape[0], device='cuda')
        adj = adj + I

        D = torch.diag(torch.sum(adj, dim=1))
        D_inv = torch.inverse(D)

        return torch.matmul(D_inv, adj)

    def forward(self, pcc_mat):
        """
        pcc_mat: PCC matrix (genes x genes) used as the graph structure.
        Returns: GCN embeddings for each node (genes x out_dim).
        """
        A_norm = self.normalize_adjacency(pcc_mat)
        identity_input = torch.eye(pcc_mat.shape[0], device='cuda')  # N x N
        out = (self.gcn(A_norm, identity_input)).T  # (N x out_dim)
        out = F.relu(out)
        out = self.dropout(out)
        return out

# ------------------
# Main Model
# ------------------
class SpaSuper(nn.Module):
    def __init__(self, image_input_dim, hidden_dim, num_heads, num_layers, output_dim, batch_size, ratio):
        super().__init__()
        self.mlp_dim = image_input_dim + hidden_dim
        self.local_transformer = LocalTransformer(image_input_dim, hidden_dim, num_heads, num_layers)
        self.mlp = MLP(self.mlp_dim, 512, batch_size)#output_dim/batch_size
        self.cigc = PCCGCNEmbedding(output_dim, batch_size)
    
    def inp_to_lat(self, hp, h_k):
        hp = hp.permute(1, 0, 2)
        h_k = h_k.permute(2, 0, 1, 3)
        hcp_set = []
        for i in range(hp.shape[0]):
            hp_cell = hp[i]
            h_k_cell = h_k[i]

            hcp_set_cell = self.local_transformer(hp_cell, h_k_cell)
            hcp_cat = torch.cat([hcp_set_cell, hp_cell], dim=1)
            hcp_set.append(hcp_cat)
        
        hcp_set_cat = torch.stack(hcp_set)
        hcp_set_cat = hcp_set_cat.permute(1, 0, 2)#(batch_size, num_cells, embedding_dim)

        return hcp_set_cat
    
    def crossscale_fusion(self, x, pcc_matrix, ratio, indices=None):

        #pcc_embs, @
        y = self.mlp(x, indices)#(batch_size, cell_num, batch_size)
        pcc_embs = self.cigc(pcc_matrix)#(genes, batch_size)
        pred = torch.einsum("bcd,gd->bcg", y, pcc_embs)##(batch_size, cell_num, genes)

        dot_pred = pred.mean(1)

        return dot_pred
        
    def forward(self, gene_data, image_data, h_set, pcc_mat, ratio, indices=None, global_step=None, dist_loss_interval=100):
        #cell_level

        hp = image_data
        h_k = h_set
        
        hcp_set_trans_norm = self.inp_to_lat(hp, h_k)#F.softplus(hcp_set_trans)

        y_mean_pred = self.crossscale_fusion(hcp_set_trans_norm, pcc_mat, ratio)
        
        mse_loss = ((y_mean_pred - gene_data)**2).mean()# * final_weights
        rmse = mse_loss**0.5

        total_loss = mse_loss

        if global_step is not None and global_step % dist_loss_interval == 0:
            print("-------------------------------KL-----------------------------------\n")
            target_probs = torch.softmax(gene_data.T, dim=1)  # shape: (num_genes, batch_size)
            pred_log_probs = torch.log_softmax(y_mean_pred.T, dim=1)

            kl_loss = F.kl_div(pred_log_probs, target_probs, reduction='batchmean')
            total_loss = total_loss + 0.2 * kl_loss

        return total_loss, rmse
    
def get_model(dataset, config, device, prefix, pcc_matrix):
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True)
    model = SpaSuper(config["image_input_dim"], config["hidden_dim"], config["num_heads"], config["num_layers"], config["gene_numbers"], config["batch_size"], config["ratio"])
    model.to(device)
    
    CIGC_ratio = config["ratio"]
    localt_state_dict = torch.load(f'{prefix}outputs/crossmodal_alignment.pth')

    model.local_transformer.load_state_dict(localt_state_dict)

    #frozen pretrained
    for param in model.local_transformer.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=config["lr"])

    loss_history = []
    global_step = 0

    with tqdm(total=config["epochs"]*len(dataloader)) as pbar:
        for epoch in range(config["epochs"]):
            epoch_loss = 0
            model.train()
            for image_data, gene_data, h_set in dataloader:
                optimizer.zero_grad()
                loss, rmse = model(gene_data.to(device), image_data.to(device), h_set.to(device), pcc_matrix, CIGC_ratio, global_step=None)
                loss.backward()
                # if epoch % 100 == 0:
                # with torch.no_grad():
                #     for name, param in model.named_parameters():
                #         if param.grad is not None:
                #             print(f"{name}: {param.grad.norm().item()}")

                optimizer.step()
                pbar.set_description(f'Epoch [{epoch+1}/{config["epochs"]}]')
                pbar.set_postfix(loss=rmse.item())
                pbar.update(1)

                epoch_loss += rmse.item()
                global_step += 1
            #scheduler.step()
            
            avg_loss = epoch_loss / len(dataloader)
            loss_history.append(avg_loss)

    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig(f'{prefix}outputs/training_loss.png')

    return model