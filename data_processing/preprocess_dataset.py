"""Prepare Visium HD or Xenium data for SpaSuper.

Platform-specific code is limited to loading the raw expression matrix and
pixel coordinates. Filtering, HVG selection, file generation, and aggregation
into synthetic spots are shared by both platforms.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from scipy.spatial import KDTree


def load_visium_hd_data(input_dir, bin_size=8):
    """Load a Space Ranger Visium HD bin as AnnData and image-pixel locations."""
    import scanpy as sc

    bin_name = f"square_{bin_size:03d}um"
    bin_dir = Path(input_dir) / "binned_outputs" / bin_name
    matrix_file = bin_dir / "filtered_feature_bc_matrix.h5"
    positions_file = bin_dir / "spatial" / "tissue_positions.parquet"

    adata = sc.read_10x_h5(matrix_file)
    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    positions = pd.read_parquet(positions_file).set_index("barcode")
    positions = positions.loc[adata.obs_names]
    locs = pd.DataFrame(
        {
            "array_x": positions["array_col"].to_numpy(),
            "array_y": positions["array_row"].to_numpy(),
            "x": positions["pxl_col_in_fullres"].to_numpy(),
            "y": positions["pxl_row_in_fullres"].to_numpy(),
        },
        index=adata.obs_names,
    )
    return adata, locs


def transform_xenium_coordinates(coords, alignment_matrix, morphology_resolution):
    """Convert Xenium morphology coordinates to aligned H&E pixel coordinates."""
    from cv2 import perspectiveTransform

    matrix = pd.read_csv(alignment_matrix, header=None).to_numpy(dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 alignment matrix, found {matrix.shape}")

    pixel_coords = np.asarray(coords, dtype=np.float32) / morphology_resolution
    pixel_coords = pixel_coords.reshape(-1, 1, 2)
    return perspectiveTransform(pixel_coords, np.linalg.inv(matrix))[:, 0, :]


def load_xenium_data(input_dir, alignment_matrix, morphology_resolution=0.2125):
    """Load a Xenium run as AnnData and transform its coordinates to H&E pixels."""
    import scanpy as sc

    input_dir = Path(input_dir)
    matrix_file = input_dir / "cell_feature_matrix.h5"
    adata = sc.read_10x_h5(matrix_file)
    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    parquet_file = input_dir / "cells.parquet"
    csv_file = input_dir / "cells.csv.gz"
    if parquet_file.exists():
        cells = pd.read_parquet(parquet_file)
    elif csv_file.exists():
        cells = pd.read_csv(csv_file)
    else:
        raise FileNotFoundError(
            f"Neither {parquet_file.name} nor {csv_file.name} was found"
        )
    id_column = "cell_id" if "cell_id" in cells.columns else "barcode"
    required = {id_column, "x_centroid", "y_centroid"}
    missing = required.difference(cells.columns)
    if missing:
        raise ValueError(f"Xenium cell table is missing columns: {sorted(missing)}")
    cells = cells.set_index(id_column).loc[adata.obs_names]
    morphology_coords = cells[["x_centroid", "y_centroid"]].to_numpy()
    pixel_coords = transform_xenium_coordinates(
        morphology_coords, alignment_matrix, morphology_resolution
    )
    locs = pd.DataFrame(
        {
            "array_x": morphology_coords[:, 0],
            "array_y": morphology_coords[:, 1],
            "x": pixel_coords[:, 0],
            "y": pixel_coords[:, 1],
        },
        index=adata.obs_names,
    )
    return adata, locs


def filter_and_select_genes(
    adata,
    locs,
    n_genes,
    min_genes=200,
    min_cells=200,
    quantile_min=0.05,
    quantile_max=0.95,
    max_mito_percent=30.0,
):
    """Apply the shared QC procedure and select highly variable genes."""
    import scanpy as sc

    adata = adata.copy()
    print(f"Before filtering: {adata.n_obs} observations, {adata.n_vars} genes")
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("No observations or genes remain after basic filtering")

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )
    total_counts = adata.obs["total_counts"].to_numpy()
    n_detected = adata.obs["n_genes_by_counts"].to_numpy()
    complexity = np.divide(
        np.log10(np.maximum(n_detected, 1)),
        np.log10(np.maximum(total_counts, 2)),
    )
    adata.obs["log10GenesPerUMI"] = complexity

    complexity_mask = (complexity > 0.9) & (complexity < 0.99)
    if not complexity_mask.any():
        raise ValueError("No observations remain after library-complexity filtering")
    eligible_counts = total_counts[complexity_mask]
    lower = np.quantile(eligible_counts, quantile_min)
    upper = np.quantile(eligible_counts, quantile_max)
    keep = (
        complexity_mask
        & (total_counts > lower)
        & (total_counts < upper)
        & (adata.obs["pct_counts_mt"].to_numpy() < max_mito_percent)
    )
    adata = adata[keep].copy()
    locs = locs.loc[adata.obs_names].copy()
    if adata.n_obs == 0:
        raise ValueError("No observations remain after quantile filtering")

    if n_genes > adata.n_vars:
        raise ValueError(
            f"Requested {n_genes} genes, but only {adata.n_vars} remain after QC"
        )
    sc.pp.highly_variable_genes(
        adata, flavor="seurat_v3", n_top_genes=n_genes
    )
    adata = adata[:, adata.var["highly_variable"]].copy()
    if adata.n_vars != n_genes:
        raise ValueError(f"Expected {n_genes} HVGs, selected {adata.n_vars}")

    print(f"After filtering: {adata.n_obs} observations, {adata.n_vars} genes")
    return adata, locs


def expression_dataframe(adata):
    matrix = adata.X.toarray() if issparse(adata.X) else np.asarray(adata.X)
    counts = pd.DataFrame(matrix, index=adata.obs_names, columns=adata.var_names)
    counts.index.name = "cell"
    return counts


def aggregate_hexagonal_spots(counts, locs, diameter=200.0, distance=380.0):
    """Sum high-resolution observations inside a hexagonal grid of circles."""
    positions = locs[["x", "y"]].to_numpy(dtype=float)
    expression = counts.to_numpy()
    valid = np.isfinite(positions).all(axis=1) & (positions >= 0).all(axis=1)
    positions = positions[valid]
    expression = expression[valid]
    if not len(positions):
        raise ValueError("No valid non-negative pixel coordinates were found")

    radius = diameter / 2.0
    min_x, min_y = positions.min(axis=0)
    max_x, max_y = positions.max(axis=0)
    centers = []
    array_coords = []
    row = 0
    y = min_y + radius
    while y <= max_y - radius:
        x = min_x + radius + (distance / 2.0 if row % 2 else 0.0)
        column = 0
        while x <= max_x - radius:
            centers.append((x, y))
            array_coords.append((column, row))
            x += distance
            column += 1
        y += radius * np.sqrt(3.0)
        row += 1
    if not centers:
        raise ValueError("No spot centers fit inside the coordinate extent")

    neighbors = KDTree(positions).query_ball_point(np.asarray(centers), r=radius)
    spot_counts = []
    spot_locs = []
    spot_names = []
    for center, array_coord, indices in zip(centers, array_coords, neighbors):
        if not indices:
            continue
        spot_names.append(f"Block_{len(spot_names) + 1}")
        spot_counts.append(expression[indices].sum(axis=0))
        spot_locs.append((*center, *array_coord))

    counts_out = pd.DataFrame(spot_counts, index=spot_names, columns=counts.columns)
    counts_out.index.name = "Gene_Block"
    locs_out = pd.DataFrame(
        spot_locs,
        index=spot_names,
        columns=["Position_X", "Position_Y", "Array_X", "Array_Y"],
    )
    locs_out.index.name = "Gene_Block"
    print(f"Generated {len(counts_out)} non-empty synthetic spots")
    return counts_out, locs_out


def process_dataset(args):
    """Run the common processing path after platform-specific data loading."""
    if args.platform == "visium-hd":
        adata, locs = load_visium_hd_data(args.input_dir, args.bin_size)
    else:
        if args.alignment_matrix is None:
            raise ValueError("--alignment-matrix is required for Xenium data")
        adata, locs = load_xenium_data(
            args.input_dir, args.alignment_matrix, args.morphology_resolution
        )

    adata, locs = filter_and_select_genes(
        adata,
        locs,
        n_genes=args.n_genes,
        min_genes=args.min_genes,
        min_cells=args.min_cells,
        quantile_min=args.quantile_min,
        quantile_max=args.quantile_max,
        max_mito_percent=args.max_mito_percent,
    )
    counts = expression_dataframe(adata)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts.to_csv(output_dir / "cnts-ori.tsv", sep="\t")
    locs.to_csv(output_dir / "locs-ori.tsv", sep="\t", index=False)
    (output_dir / "gene-names.txt").write_text(
        "\n".join(adata.var_names) + "\n", encoding="utf-8"
    )
    adata.write_h5ad(output_dir / "ori.h5ad")

    spot_counts, spot_locs = aggregate_hexagonal_spots(
        counts, locs, diameter=args.diameter, distance=args.distance
    )
    spot_counts.to_csv(output_dir / "cnts.tsv", sep="\t")
    spot_locs.to_csv(output_dir / "locs-raw.tsv", sep="\t")
    (output_dir / "radius-raw.txt").write_text(
        f"{args.diameter / 2.0:g}\n", encoding="utf-8"
    )


def get_args():
    parser = argparse.ArgumentParser(
        description="Prepare Visium HD or Xenium data for SpaSuper"
    )
    parser.add_argument("--platform", choices=("visium-hd", "xenium"), required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-genes", type=int, default=1000)
    parser.add_argument("--diameter", type=float, default=200.0)
    parser.add_argument("--distance", type=float, default=380.0)
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--min-cells", type=int, default=200)
    parser.add_argument("--quantile-min", type=float, default=0.05)
    parser.add_argument("--quantile-max", type=float, default=0.95)
    parser.add_argument("--max-mito-percent", type=float, default=30.0)
    parser.add_argument("--bin-size", type=int, default=8, help="Visium HD bin size")
    parser.add_argument(
        "--alignment-matrix",
        type=Path,
        help="Xenium-to-H&E 3x3 image alignment CSV",
    )
    parser.add_argument(
        "--morphology-resolution",
        type=float,
        default=0.2125,
        help="Xenium morphology image resolution in micrometers per pixel",
    )
    args = parser.parse_args()
    if not 0 <= args.quantile_min < args.quantile_max <= 1:
        parser.error("quantiles must satisfy 0 <= min < max <= 1")
    return args


if __name__ == "__main__":
    process_dataset(get_args())
