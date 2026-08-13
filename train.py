import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


TORCH_QUANTILE_MAX_ELEMENTS = 2 ** 24


def compatible_quantile(values, quantile):
    """Use NumPy for matrices too large for torch.quantile in torch 2.0."""
    if values.numel() <= TORCH_QUANTILE_MAX_ELEMENTS:
        return torch.quantile(values, quantile)
    value = np.quantile(values.detach().cpu().numpy(), quantile)
    return values.new_tensor(value)


class FeedForward(nn.Module):
    def __init__(self, n_inp, n_out, activation=None, residual=False):
        super().__init__()
        self.linear = nn.Linear(n_inp, n_out)
        if activation is None:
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
        super().__init__()
        self.net_lat = nn.Sequential(
            FeedForward(input_size, 512),
            FeedForward(512, 512),
            FeedForward(512, 512),
            FeedForward(512, 512),
        )
        self.net_out = FeedForward(
            512, output_size, activation=ELU(alpha=0.01, beta=0.01)
        )

    def inp_to_lat(self, x):
        return self.net_lat(x)

    def lat_to_out(self, x, indices=None):
        return self.net_out(x, indices)

    def forward(self, x, indices=None):
        return self.lat_to_out(self.inp_to_lat(x), indices)


LOCAL_NEIGHBOR_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),            (0, 1),
    (1, -1),  (1, 0),   (1, 1),
)

ALIGNMENT_VERSION = "same_spot_pixel_neighborhood_shared_covariance_50d_v3"
COMPATIBLE_ALIGNMENT_VERSIONS = (ALIGNMENT_VERSION,)
LOCAL_OUTPUT_NORMALIZATION = "l2_sqrt_hidden"


class LocalTransformer(nn.Module):
    def __init__(self, image_input_dim, hidden_dim, num_heads, num_layers):
        super().__init__()
        self.n_neighbors = len(LOCAL_NEIGHBOR_OFFSETS)
        context_dim = 128

        self.input_norm = nn.LayerNorm(image_input_dim)
        self.input_proj = nn.Linear(image_input_dim, context_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, context_dim) * 0.01)
        self.position_embedding = nn.Parameter(
            torch.randn(1, self.n_neighbors + 2, context_dim) * 0.01
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=context_dim,
            nhead=num_heads,
            dim_feedforward=context_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.output_norm = nn.LayerNorm(context_dim)
        self.output_proj = nn.Linear(context_dim, hidden_dim)
        self.output_scale = float(hidden_dim) ** 0.5

    def forward(self, hp, h_k):
        if h_k.ndim != 3 or h_k.shape[1] != self.n_neighbors:
            raise ValueError(
                "LocalTransformer expects exactly eight ordered 3x3 "
                f"neighbors, got shape {tuple(h_k.shape)}."
            )

        spatial_tokens = torch.cat([hp.unsqueeze(1), h_k], dim=1)
        spatial_tokens = self.input_proj(self.input_norm(spatial_tokens))
        cls_token = self.cls_token.expand(hp.shape[0], -1, -1)
        tokens = torch.cat([cls_token, spatial_tokens], dim=1)
        tokens = tokens + self.position_embedding
        tokens = self.transformer(tokens)
        output = self.output_proj(self.output_norm(tokens[:, 0]))
        return F.normalize(output, dim=-1, eps=1e-8) * self.output_scale


class GraphFeatureConvolutionLayer(nn.Module):
    def __init__(self, out_features, in_features=None):
        super().__init__()
        if in_features is None:
            self.linear = nn.LazyLinear(out_features)
        else:
            self.linear = nn.Linear(in_features, out_features)

    def forward(self, adj_matrix, input_features):
        support = self.linear(input_features)
        return torch.matmul(adj_matrix, support)


class PCCGCNEmbedding(nn.Module):
    def __init__(self, num_genes, output_dim):
        super().__init__()
        self.num_genes = num_genes
        self.gcn1 = GraphFeatureConvolutionLayer(output_dim)
        self.gcn2 = GraphFeatureConvolutionLayer(output_dim, output_dim)
        self.register_buffer(
            "cached_node_features", torch.empty(0), persistent=False
        )
        self.register_buffer(
            "cached_normalized_adjacency", torch.empty(0), persistent=False
        )

    def normalize_adjacency(self, adj):
        device = self.gcn2.linear.weight.device
        if (
            self.cached_normalized_adjacency.numel() > 0
            and self.cached_normalized_adjacency.shape == adj.shape
        ):
            return self.cached_normalized_adjacency

        adj = torch.as_tensor(adj, device=device, dtype=torch.float32).clone()
        adj.fill_diagonal_(0)
        threshold = compatible_quantile(adj, 0.95)
        adj = torch.where(adj >= threshold, adj, torch.zeros_like(adj))
        adj = adj + torch.eye(adj.shape[0], device=device)

        degree = adj.sum(dim=1).clamp_min(1e-6)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        normalized = (
            degree_inv_sqrt[:, None] * adj * degree_inv_sqrt[None, :]
        )
        self.cached_normalized_adjacency = normalized.detach()
        return normalized

    def build_node_features(self, gene_expression=None):
        device = self.gcn2.linear.weight.device
        if gene_expression is None:
            if (
                self.cached_node_features.numel() > 0
                and self.cached_node_features.shape[0] == self.num_genes
            ):
                return self.cached_node_features.to(device)
            raise RuntimeError(
                "PCCGCNEmbedding requires gene expression during training "
                "before prediction-time reuse."
            )

        expression = torch.as_tensor(
            gene_expression, device=device, dtype=torch.float32
        )
        if expression.ndim != 2:
            raise ValueError("gene_expression must be a 2D matrix.")
        if expression.shape[1] == self.num_genes:
            profiles = expression.T
        elif expression.shape[0] == self.num_genes:
            profiles = expression
        else:
            raise ValueError(
                "gene_expression shape does not match the number of genes: "
                f"{tuple(expression.shape)} vs {self.num_genes}."
            )
        self.cached_node_features = profiles.detach()
        return profiles

    def forward(self, pcc_mat, gene_expression=None):
        adjacency = self.normalize_adjacency(pcc_mat)
        node_features = self.build_node_features(gene_expression)
        hidden = F.relu(self.gcn1(adjacency, node_features))
        return F.relu(self.gcn2(adjacency, hidden))


class SpaSuper(nn.Module):
    def __init__(
        self, image_input_dim, hidden_dim, num_heads, num_layers,
        output_dim, batch_size,
    ):
        super().__init__()
        self.mlp_dim = image_input_dim + hidden_dim
        self.fusion_dim = 512
        self.local_transformer = LocalTransformer(
            image_input_dim, hidden_dim, num_heads, num_layers
        )
        self.mlp = MLP(self.mlp_dim, 512, self.fusion_dim)
        self.cigc = PCCGCNEmbedding(output_dim, self.fusion_dim)

    def inp_to_lat(self, hp, h_k):
        hp = hp.permute(1, 0, 2)
        h_k = h_k.permute(2, 0, 1, 3)
        latent_cells = []
        for i in range(hp.shape[0]):
            local = self.local_transformer(hp[i], h_k[i])
            latent_cells.append(torch.cat([local, hp[i]], dim=1))
        return torch.stack(latent_cells).permute(1, 0, 2)

    @staticmethod
    def bilinear_fusion(image_latent, gene_embeddings):
        return torch.einsum("bcd,gd->bcg", image_latent, gene_embeddings)

    def predict_from_latent(
        self, x, pcc_matrix, indices=None, gene_expression=None,
    ):
        image_fusion_latent = self.mlp(x)
        gene_embeddings = self.cigc(
            pcc_matrix, gene_expression=gene_expression
        )
        if indices is not None:
            gene_embeddings = gene_embeddings[indices]
        pred_cell = self.bilinear_fusion(
            image_fusion_latent, gene_embeddings
        )
        return {"pred": pred_cell.mean(1), "pred_cell": pred_cell}

    def crossscale_fusion(
        self, x, pcc_matrix, indices=None, gene_expression=None,
    ):
        return self.predict_from_latent(
            x,
            pcc_matrix,
            indices=indices,
            gene_expression=gene_expression,
        )["pred"]

    def forward(
        self, gene_data, image_data, h_set, pcc_mat, indices=None,
        node_gene_expression=None,
    ):
        latent = self.inp_to_lat(image_data, h_set)
        prediction = self.crossscale_fusion(
            latent,
            pcc_mat,
            indices=indices,
            gene_expression=node_gene_expression,
        )
        mse_loss = ((prediction - gene_data) ** 2).mean()
        return mse_loss, mse_loss ** 0.5


def get_model(dataset, config, device, prefix, pcc_matrix):
    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
    )
    model = SpaSuper(
        config["image_input_dim"],
        config["hidden_dim"],
        config["num_heads"],
        config["num_layers"],
        config["gene_numbers"],
        config["batch_size"],
    ).to(device)

    alignment_dir = config["alignment_dir"]
    checkpoint_path = os.path.join(
        alignment_dir, "crossmodal_alignment.pth"
    )
    metadata_path = os.path.join(alignment_dir, "alignment_metadata.json")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Alignment checkpoint is missing: {checkpoint_path}"
        )
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"Alignment metadata is missing: {metadata_path}"
        )

    with open(metadata_path) as handle:
        metadata = json.load(handle)
    version = metadata.get("alignment_version")
    if version not in COMPATIBLE_ALIGNMENT_VERSIONS:
        raise ValueError(
            "Alignment checkpoint version mismatch: expected "
            f"{ALIGNMENT_VERSION!r}, got {version!r}."
        )
    if metadata.get("neighbor_offsets") != [
        list(offset) for offset in LOCAL_NEIGHBOR_OFFSETS
    ]:
        raise ValueError(
            "Alignment checkpoint neighbor ordering does not match "
            "LOCAL_NEIGHBOR_OFFSETS."
        )
    if metadata.get("gene_names") != config["gene_names"]:
        raise ValueError(
            "Alignment checkpoint gene order does not match the active genes."
        )
    if metadata.get("image_input_dim") != config["image_input_dim"]:
        raise ValueError(
            "Alignment image feature dimension does not match the model."
        )
    if metadata.get("config", {}).get("hidden_dim") != config["hidden_dim"]:
        raise ValueError(
            "Alignment hidden dimension does not match the model."
        )

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.local_transformer.load_state_dict(state_dict)
    for parameter in model.local_transformer.parameters():
        parameter.requires_grad = False
    model.local_transformer.eval()
    print(
        f"[INFO] frozen alignment source={alignment_dir}, "
        f"version={version}, "
        f"local_output_normalization={LOCAL_OUTPUT_NORMALIZATION}"
    )

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config["lr"],
    )
    loss_history = []

    with tqdm(total=config["epochs"] * len(dataloader)) as progress:
        for epoch in range(config["epochs"]):
            epoch_loss = 0.0
            model.train()
            model.local_transformer.eval()
            for image_data, gene_data, h_set in dataloader:
                optimizer.zero_grad()
                loss, rmse = model(
                    gene_data.to(device),
                    image_data.to(device),
                    h_set.to(device),
                    pcc_matrix,
                    node_gene_expression=dataset.y,
                )
                loss.backward()
                optimizer.step()

                progress.set_description(
                    f'Epoch [{epoch + 1}/{config["epochs"]}]'
                )
                progress.set_postfix(loss=rmse.item())
                progress.update(1)
                epoch_loss += rmse.item()

            loss_history.append(epoch_loss / len(dataloader))

    output_dir = os.path.join(prefix, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig(os.path.join(output_dir, 'training_loss.png'))
    plt.close()
    return model
