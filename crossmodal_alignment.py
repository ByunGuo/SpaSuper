import json
import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from train import (
    ALIGNMENT_VERSION, LOCAL_NEIGHBOR_OFFSETS, LocalTransformer,
)
from utils import get_disk_mask, get_embeddings, get_locs, read_string


# A2 reason: dense inference consumes individual cell embeddings, so alignment
# includes a weak cell-level consistency term in addition to the spot objective.
# A4 retains this simple objective; the later A5 top-k and A6 gene-MIL branches
# are intentionally not part of the final model.
CELL_CONSISTENCY_WEIGHT = 0.10


def set_seed(seed):
    # A1 reason: the previous alignment checkpoint had no reproducible seed or
    # provenance. Alignment targets, split, and optimization must be repeatable.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_gene_names(path):
    with open(path) as handle:
        return [line.strip() for line in handle if line.strip()]


def spatial_validation_split(locs, validation_fraction, tile_size, seed):
    # A1 reason: checkpoint selection on the training loss cannot detect a
    # representation that memorizes local spots. Hold out complete spatial
    # tiles so validation measures transfer to unseen tissue regions.
    tile_coords = np.floor_divide(locs, tile_size)
    _, tile_ids = np.unique(tile_coords, axis=0, return_inverse=True)
    unique_tiles = np.unique(tile_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_tiles)
    n_validation_tiles = max(
            1, int(round(len(unique_tiles) * validation_fraction)))
    validation_tiles = unique_tiles[:n_validation_tiles]
    validation_mask = np.isin(tile_ids, validation_tiles)
    validation_indices = np.flatnonzero(validation_mask)
    training_indices = np.flatnonzero(~validation_mask)
    if len(training_indices) < 2 or len(validation_indices) < 2:
        raise ValueError(
                "Spatial alignment split produced too few train/validation "
                f"spots: train={len(training_indices)}, "
                f"validation={len(validation_indices)}.")
    return training_indices, validation_indices


def prepare_fixed_gene_targets(
        counts, morphology_summary, training_indices, output_dim,
        target_sum=1e4, image_components=128):
    # A1 reason: the previous jointly trained gene Transformer defined its own
    # positives and was discarded after alignment. A fixed expression target
    # forces every useful gradient into the image encoder.
    counts = np.asarray(counts, dtype=np.float32)
    library_size = counts.sum(axis=1, keepdims=True)
    normalized = counts / np.maximum(library_size, 1e-8) * target_sum
    log_expression = np.log1p(normalized)

    train_expression = log_expression[training_indices]
    gene_mean = train_expression.mean(axis=0, keepdims=True)
    gene_std = train_expression.std(axis=0, keepdims=True)
    standardized = (log_expression - gene_mean) / np.maximum(gene_std, 1e-6)

    # Shared-target reason: expression-only PCA selects directions with large
    # expression variance even when morphology cannot predict them. Fit a fixed
    # train-only morphology basis, then use the right singular vectors of the
    # image-expression cross-covariance as expression target directions.
    image_scaler = StandardScaler()
    train_morphology = image_scaler.fit_transform(
            morphology_summary[training_indices])
    image_components = min(
            image_components, train_morphology.shape[0] - 1,
            train_morphology.shape[1])
    if image_components < output_dim:
        raise ValueError(
                "Shared-target image PCA must retain at least output_dim "
                f"components, got {image_components} < {output_dim}.")
    image_pca = PCA(
            n_components=image_components, svd_solver="randomized",
            random_state=0)
    image_pca.fit(train_morphology)
    train_image = image_pca.transform(train_morphology)
    cross_covariance = (
            train_image.T @ standardized[training_indices]
            / max(1, len(training_indices) - 1))
    _, singular_values, expression_directions_t = np.linalg.svd(
            cross_covariance, full_matrices=False)
    expression_directions = expression_directions_t[:output_dim].T
    targets = (standardized @ expression_directions).astype(np.float32)
    targets /= np.maximum(np.linalg.norm(targets, axis=1, keepdims=True), 1e-8)
    metadata = {
        "method": "train_only_image_expression_cross_covariance_svd",
        "target_sum": target_sum,
        "target_components": output_dim,
        "morphology_summary": "center_disk_mean_plus_neighbor_minus_center",
        "morphology_summary_dim": int(morphology_summary.shape[1]),
        "image_pca_components": int(image_components),
        "image_pca_explained_variance_ratio_sum": float(
                image_pca.explained_variance_ratio_.sum()),
        "cross_covariance_singular_values": singular_values[:output_dim].tolist(),
        "gene_standardization_fit_on_training_spots_only": True,
        "shared_directions_fit_on_training_spots_only": True,
    }
    target_state = {
        "expression_directions": expression_directions.astype(np.float32),
        "image_scaler_mean": image_scaler.mean_.astype(np.float32),
        "image_scaler_scale": image_scaler.scale_.astype(np.float32),
        "image_pca_mean": image_pca.mean_.astype(np.float32),
        "image_pca_components": image_pca.components_.astype(np.float32),
        "cross_covariance_singular_values": singular_values.astype(np.float32),
    }
    return targets, metadata, target_state


def summarize_spot_morphology(image_patches, neighbor_patches):
    """Fixed spot summary used only to identify the shared target subspace."""

    center_mean = image_patches.mean(axis=1)
    neighbor_mean = neighbor_patches.mean(axis=(1, 2))
    return np.concatenate(
            [center_mean, neighbor_mean - center_mean], axis=1)


def build_spot_pixel_neighborhoods(image, locs, mask):
    # A1 reason: pretraining must consume the same local pixels, in the same
    # order, as SpaSuper spot training and dense inference. The old code used
    # KNN spots roughly eight pixels away and therefore trained another task.
    shape = np.asarray(mask.shape)
    center = shape // 2
    bounds = np.stack([-center, shape - center], axis=-1)
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n_cells = int(mask.sum()) if not mask.all() else int(mask.size)
    center_patches = np.empty(
            (len(locs), n_cells, image.shape[-1]), dtype=np.float32)
    neighbor_patches = np.empty(
            (len(locs), len(LOCAL_NEIGHBOR_OFFSETS), n_cells,
             image.shape[-1]), dtype=np.float32)

    for spot_index, location in enumerate(locs):
        row, col = int(location[0]) + 1, int(location[1]) + 1
        patch = padded[
                row+bounds[0, 0]:row+bounds[0, 1],
                col+bounds[1, 0]:col+bounds[1, 1]]
        center_patches[spot_index] = (
                patch.reshape(-1, patch.shape[-1])
                if mask.all() else patch[mask])

        for neighbor_index, (d_row, d_col) in enumerate(LOCAL_NEIGHBOR_OFFSETS):
            neighbor_patch = padded[
                    row+bounds[0, 0]+d_row:row+bounds[0, 1]+d_row,
                    col+bounds[1, 0]+d_col:col+bounds[1, 1]+d_col]
            neighbor_patches[spot_index, neighbor_index] = (
                    neighbor_patch.reshape(-1, neighbor_patch.shape[-1])
                    if mask.all() else neighbor_patch[mask])

    return center_patches, neighbor_patches


class MultiModalDataset(Dataset):
    def __init__(self, gene_targets, image_data, h_set):
        self.gene_targets = torch.as_tensor(gene_targets, dtype=torch.float32)
        self.image_data = image_data
        self.h_set = h_set

    def __len__(self):
        return len(self.gene_targets)

    def __getitem__(self, index):
        return (
            self.gene_targets[index],
            self.image_data[index],
            self.h_set[index],
        )


def encode_spot_histology(local_transformer, image_data, h_set):
    return encode_spot_histology_cells(
            local_transformer, image_data, h_set).mean(dim=1)


def encode_spot_histology_cells(local_transformer, image_data, h_set):
    # A3 reason: downstream dense prediction consumes each cell embedding
    # separately. Expose those embeddings inside alignment training so they can
    # receive a weak direct constraint instead of being supervised only through
    # a spot mean in which arbitrary cell errors can cancel.
    image_data = image_data.permute(1, 0, 2)
    h_set = h_set.permute(2, 0, 1, 3)
    cell_embeddings = []
    for cell_index in range(image_data.shape[0]):
        cell_embeddings.append(local_transformer(
                image_data[cell_index], h_set[cell_index]))
    return torch.stack(cell_embeddings, dim=1)


def same_spot_contrastive_loss(image_embedding, gene_target, temperature):
    # A1 reason: the diagonal is the only biologically certain positive pair.
    # The old loss excluded the same spot and used positives selected by the
    # jointly changing gene encoder itself.
    image_embedding = F.normalize(image_embedding, dim=-1, eps=1e-8)
    gene_target = F.normalize(gene_target, dim=-1, eps=1e-8)
    logits = image_embedding @ gene_target.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels))


def cell_consistency_loss(cell_embedding, gene_target):
    # A2 reason: every cell inside a Visium spot shares only a weak spot-level
    # label. Cosine consistency constrains direction without forcing each cell
    # to reproduce the spot's expression magnitude.
    cell_embedding = F.normalize(cell_embedding, dim=-1, eps=1e-8)
    gene_target = F.normalize(gene_target, dim=-1, eps=1e-8)
    matched_cosine = torch.einsum(
            "bcd,bd->bc", cell_embedding, gene_target)
    return 1.0 - matched_cosine.mean()


class CrossAlignment(nn.Module):
    def __init__(
            self, image_input_dim, hidden_dim, num_heads, num_layers,
            temperature):
        super().__init__()
        self.local_transformer = LocalTransformer(
                image_input_dim, hidden_dim, num_heads, num_layers)
        self.temperature = float(temperature)
        self.cell_consistency_weight = CELL_CONSISTENCY_WEIGHT

    def encode_image(self, image_data, h_set):
        return encode_spot_histology(
                self.local_transformer, image_data, h_set)

    def forward(self, gene_target, image_data, h_set):
        cell_embedding = encode_spot_histology_cells(
                self.local_transformer, image_data, h_set)
        image_embedding = cell_embedding.mean(dim=1)
        spot_loss = same_spot_contrastive_loss(
                image_embedding, gene_target, self.temperature)
        cell_loss = cell_consistency_loss(cell_embedding, gene_target)
        return spot_loss + self.cell_consistency_weight * cell_loss


def evaluate_alignment(model, loader, device):
    model.eval()
    image_embeddings = []
    gene_targets = []
    cell_consistency_sum = 0.0
    n_validation_spots = 0
    with torch.no_grad():
        for gene_target, image_data, h_set in loader:
            cell_embedding = encode_spot_histology_cells(
                    model.local_transformer, image_data.to(device),
                    h_set.to(device))
            image_embeddings.append(cell_embedding.mean(dim=1).cpu())
            gene_targets.append(gene_target.cpu())
            batch_size = len(gene_target)
            cell_consistency_sum += float(
                    cell_consistency_loss(
                            cell_embedding,
                            gene_target.to(device)).item()) * batch_size
            n_validation_spots += batch_size

    image_embedding = F.normalize(torch.cat(image_embeddings), dim=-1)
    gene_target = F.normalize(torch.cat(gene_targets), dim=-1)
    logits = image_embedding @ gene_target.T / model.temperature
    labels = torch.arange(logits.shape[0])
    loss = 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels)).item()
    ranking = torch.argsort(logits, dim=1, descending=True)
    top1 = float((ranking[:, 0] == labels).float().mean().item())
    top5 = float((ranking[:, :5] == labels[:, None]).any(dim=1).float().mean().item())
    matched_cosine = float((image_embedding * gene_target).sum(dim=1).mean().item())
    cell_consistency = (
            cell_consistency_sum / max(1, n_validation_spots))
    return {
        "loss": loss,
        "objective": (
                loss
                + model.cell_consistency_weight * cell_consistency),
        "cell_consistency": cell_consistency,
        "top1": top1,
        "top5": top5,
        "matched_cosine": matched_cosine,
    }


def main():
    config = {
        # Keep A4's original capacity; only target construction changes.
        "hidden_dim": 50,
        "num_heads": 4,
        "num_layers": 2,
        "temperature": 0.1,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "batch_size": 256,
        "epochs": 100,
        "patience": 15,
        "validation_fraction": 0.10,
        "validation_tile_size": 64,
        "seed": 0,
    }
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python crossmodal_alignment.py DATASET_PREFIX")

    prefix = sys.argv[1].rstrip(os.sep) + os.sep
    output_dir = os.path.join(prefix, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[alignment] device={device}")

    image = np.asarray(get_embeddings(prefix), dtype=np.float32)
    locs = get_locs(prefix, target_shape=image.shape[:2])
    counts = pd.read_csv(
            os.path.join(prefix, "cnts.tsv"), sep="\t", index_col=0)
    gene_names = read_gene_names(os.path.join(prefix, "gene-names.txt"))

    # A1 reason: the expression matrix entering PCA must satisfy the exact
    # gene-order contract. Validate that no genes are missing/extra, explicitly
    # align in memory, and then assert the required equality. The source TSV is
    # not modified.
    if len(counts.columns) != len(gene_names) or set(counts.columns) != set(gene_names):
        raise ValueError(
                "cnts.tsv and gene-names.txt must contain exactly the same "
                "genes before cross-modal alignment.")
    counts = counts.loc[:, gene_names]
    if list(counts.columns) != gene_names:
        raise RuntimeError(
                "Failed to satisfy list(cnts.columns) == gene_names before "
                "cross-modal alignment.")
    if len(counts) != len(locs):
        raise ValueError(
                "Spot count mismatch between cnts.tsv and locs.tsv: "
                f"{len(counts)} vs {len(locs)}.")

    training_indices, validation_indices = spatial_validation_split(
            locs, config["validation_fraction"],
            config["validation_tile_size"], config["seed"])
    radius = float(read_string(os.path.join(prefix, "radius.txt"))) / 16.0
    mask = get_disk_mask(radius)
    image_patches, h_set = build_spot_pixel_neighborhoods(
            image, locs, mask)
    morphology_summary = summarize_spot_morphology(image_patches, h_set)
    counts_array = counts.to_numpy(dtype=np.float32)
    gene_targets, target_metadata, target_state = prepare_fixed_gene_targets(
            counts_array, morphology_summary, training_indices,
            config["hidden_dim"])
    dataset = MultiModalDataset(gene_targets, image_patches, h_set)
    generator = torch.Generator().manual_seed(config["seed"])
    training_loader = DataLoader(
            Subset(dataset, training_indices.tolist()),
            batch_size=config["batch_size"], shuffle=True,
            drop_last=False, generator=generator)
    validation_loader = DataLoader(
            Subset(dataset, validation_indices.tolist()),
            batch_size=config["batch_size"], shuffle=False,
            drop_last=False)

    model = CrossAlignment(
            image.shape[-1], config["hidden_dim"], config["num_heads"],
            config["num_layers"], config["temperature"]).to(device)
    optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["lr"],
            weight_decay=config["weight_decay"])

    history = []
    best_state = None
    best_metrics = None
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    with tqdm(total=config["epochs"] * len(training_loader)) as progress:
        for epoch in range(config["epochs"]):
            model.train()
            total_loss = 0.0
            for gene_target, image_data, neighbor_data in training_loader:
                optimizer.zero_grad()
                loss = model(
                        gene_target.to(device),
                        image_data.to(device),
                        neighbor_data.to(device))
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                progress.update(1)
                progress.set_description(
                        f"Alignment epoch {epoch + 1}/{config['epochs']}")
                progress.set_postfix(loss=float(loss.item()))

            train_loss = total_loss / max(1, len(training_loader))
            validation_metrics = evaluate_alignment(
                    model, validation_loader, device)
            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_metrics["loss"],
                "validation_objective": validation_metrics["objective"],
                "validation_cell_consistency": (
                        validation_metrics["cell_consistency"]),
                "validation_top1": validation_metrics["top1"],
                "validation_top5": validation_metrics["top5"],
                "validation_matched_cosine": validation_metrics["matched_cosine"],
            })
            print(
                    f"[alignment] epoch={epoch + 1} "
                    f"train_loss={train_loss:.6f} "
                    f"val_loss={validation_metrics['loss']:.6f} "
                    f"top1={validation_metrics['top1']:.4f} "
                    f"top5={validation_metrics['top5']:.4f}")

            # A2 reason: checkpoint selection includes the weak cell-consistency
            # term because individual embeddings are consumed by dense inference.
            if validation_metrics["objective"] < best_validation_loss - 1e-4:
                best_validation_loss = validation_metrics["objective"]
                best_metrics = validation_metrics
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.local_transformer.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= config["patience"]:
                print(
                        f"[alignment] early stop after {epoch + 1} epochs; "
                        "validation loss did not improve.")
                break

    if best_state is None:
        raise RuntimeError("Alignment training did not produce a valid checkpoint.")

    checkpoint_path = os.path.join(output_dir, "crossmodal_alignment.pth")
    torch.save(best_state, checkpoint_path)
    target_state_path = os.path.join(
            output_dir, "crossmodal_target_state.npz")
    np.savez_compressed(target_state_path, **target_state)
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(
            os.path.join(output_dir, "alignment_history.tsv"),
            sep="\t", index=False)
    plt.plot(history_frame["epoch"], history_frame["train_loss"], label="train")
    plt.plot(
            history_frame["epoch"], history_frame["validation_loss"],
            label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Same-spot contrastive loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_loss_align.png"))
    plt.close()

    metadata = {
        "alignment_version": ALIGNMENT_VERSION,
        "config": config,
        "n_spots": len(dataset),
        "n_training_spots": len(training_indices),
        "n_validation_spots": len(validation_indices),
        "n_genes": len(gene_names),
        "gene_order_exact_match_required": True,
        "gene_names": gene_names,
        "image_input_dim": int(image.shape[-1]),
        "spot_mask_cells": int(mask.sum()),
        "neighbor_offsets": [list(offset) for offset in LOCAL_NEIGHBOR_OFFSETS],
        "fixed_gene_target": target_metadata,
        "target_state": target_state_path,
        "cell_consistency_weight": model.cell_consistency_weight,
        "best_validation_metrics": best_metrics,
        "checkpoint": checkpoint_path,
    }
    with open(
            os.path.join(output_dir, "alignment_metadata.json"), "w") as handle:
        json.dump(metadata, handle, indent=2)
    print(
            f"[alignment] saved {checkpoint_path}; "
            f"best_val_loss={best_metrics['loss']:.6f}; "
            f"top1={best_metrics['top1']:.4f}; "
            f"top5={best_metrics['top5']:.4f}")


if __name__ == "__main__":
    main()
