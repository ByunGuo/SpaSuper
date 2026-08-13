#!/usr/bin/env python3
"""Plot reviewer-response metrics from scripts/evaluation.py outputs."""

import argparse
import math
import pickle
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

try:
    from sklearn.metrics import average_precision_score, precision_recall_curve
except ImportError:  # pragma: no cover - depends on the local environment.
    average_precision_score = None
    precision_recall_curve = None


PANEL_DPI = 300
PR_CURVE_GENE_COUNT = 20
PR_CURVE_MAX_PIXELS_PER_GENE = 50000


def sanitize_name(value):
    keep = []
    for char in str(value):
        if char.isalnum() or char in ("-", "_", "."):
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep)


def load_pickle_array(filename):
    with open(filename, "rb") as handle:
        value = pickle.load(handle)
    return np.asarray(value, dtype=np.float64)


@lru_cache(maxsize=None)
def prediction_pickle_casefold_index(pred_dir):
    pred_dir = Path(pred_dir)
    index = {}
    ambiguous = set()
    for pred_path in pred_dir.glob("*.pickle"):
        key = pred_path.name.casefold()
        if key in index and index[key] != pred_path:
            ambiguous.add(key)
        else:
            index[key] = pred_path
    if ambiguous:
        names = ", ".join(sorted(ambiguous))
        raise ValueError(
            f"Ambiguous case-insensitive prediction filenames in {pred_dir}: {names}"
        )
    return index


def resolve_prediction_path(pred_dir, gene):
    pred_dir = Path(pred_dir)
    pred_path = pred_dir / f"{gene}.pickle"
    if pred_path.exists():
        return pred_path
    return prediction_pickle_casefold_index(str(pred_dir)).get(
        f"{gene}.pickle".casefold()
    )


def load_eval_table(filename):
    if not filename.exists():
        raise FileNotFoundError(f"Evaluation TSV not found: {filename}")
    df = pd.read_csv(filename, sep="\t")
    numeric_columns = [
        "masked_pcc",
        "unmasked_pcc",
        "masked_rmse",
        "unmasked_rmse",
        "precision",
        "recall",
        "false_positive_rate",
        "background_leakage_ratio",
        "auprc",
        "gt_threshold",
        "positive_threshold",
    ]
    numeric_columns.extend(
        column
        for column in df.columns
        if column.startswith(("gt_expr_", "pred_expr_"))
    )
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def load_csv_if_exists(filename):
    if not filename.exists():
        print(f"Skipping missing table: {filename}")
        return None
    df = pd.read_csv(filename)
    for column in df.columns:
        if column not in ("dataset", "method", "masked_style", "bin_type", "bin_label", "gene", "morans_i_status"):
            try:
                df[column] = pd.to_numeric(df[column])
            except (TypeError, ValueError):
                pass
    return df


def save_figure(fig, output_dir, stem):
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    fig.savefig(png, dpi=PANEL_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")


def method_colors(methods):
    cmap = plt.get_cmap("tab10")
    return {method: cmap(index % 10) for index, method in enumerate(methods)}


def boxplot_by_method(ax, df, value_columns, ylabel, title):
    methods = sorted(df["method"].dropna().unique())
    colors = method_colors(methods)
    metric_palette = {
        label: plt.get_cmap("Set2")(index % 8)
        for index, (label, _) in enumerate(value_columns)
    }
    positions = []
    labels = []
    values = []
    box_colors = []
    position = 1
    for method in methods:
        method_df = df[df["method"] == method]
        for label, column in value_columns:
            if column not in method_df.columns:
                continue
            series = method_df[column].dropna().to_numpy(dtype=float)
            if series.size == 0:
                continue
            values.append(series)
            positions.append(position)
            labels.append(label)
            if len(value_columns) > 1:
                box_colors.append(metric_palette[label])
            else:
                box_colors.append(colors[method])
            position += 1
        position += 0.8

    if not values:
        ax.text(0.5, 0.5, "No finite values", ha="center", va="center")
        ax.set_axis_off()
        return

    boxes = ax.boxplot(
        values,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(boxes["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(color)
    for median in boxes["medians"]:
        median.set_color("black")
        median.set_linewidth(1.2)

    rng = np.random.default_rng(0)
    for pos, series, color in zip(positions, values, box_colors):
        if series.size > 300:
            series = rng.choice(series, size=300, replace=False)
        jitter = rng.normal(0.0, 0.045, size=series.size)
        ax.scatter(
            np.full(series.size, pos) + jitter,
            series,
            s=8,
            alpha=0.35,
            color=color,
            linewidths=0,
        )

    centers = []
    method_labels = []
    cursor = 0
    for method in methods:
        count = sum(
            1
            for _, column in value_columns
            if column in df.columns
            and df.loc[df["method"] == method, column].dropna().size > 0
        )
        if count:
            centers.append(np.mean(positions[cursor : cursor + count]))
            method_labels.append(method)
            cursor += count

    ax.set_xticks(centers)
    ax.set_xticklabels(method_labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)

    if len(value_columns) > 1:
        handles = [
            Patch(facecolor=metric_palette[label], alpha=0.55, label=label)
            for label, _ in value_columns
        ]
        ax.legend(handles=handles, loc="best", frameon=False, title="Metric")


def plot_masked_unmasked(eval_df, output_dir):
    fig, ax = plt.subplots(figsize=(max(6, eval_df["method"].nunique() * 1.4), 4.2))
    boxplot_by_method(
        ax,
        eval_df,
        [("Masked", "masked_pcc"), ("Unmasked", "unmasked_pcc")],
        ylabel="PCC",
        title="Masked vs Unmasked PCC",
    )
    save_figure(fig, output_dir, "masked_unmasked_pcc")

    fig, ax = plt.subplots(figsize=(max(6, eval_df["method"].nunique() * 1.4), 4.2))
    boxplot_by_method(
        ax,
        eval_df,
        [("Masked", "masked_rmse"), ("Unmasked", "unmasked_rmse")],
        ylabel="RMSE",
        title="Masked vs Unmasked RMSE",
    )
    save_figure(fig, output_dir, "masked_unmasked_rmse")


def plot_expression_bin_pcc(summary_df, output_dir):
    if summary_df is None:
        return
    methods = sorted(summary_df["method"].dropna().unique())
    colors = method_colors(methods)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    for ax, metric, title in [
        (axes[0], "mean_masked_pcc", "Masked PCC"),
        (axes[1], "mean_unmasked_pcc", "Unmasked PCC"),
    ]:
        for method in methods:
            sub = summary_df[summary_df["method"] == method].sort_values("bin")
            if metric not in sub.columns:
                continue
            ax.plot(
                sub["bin"],
                sub[metric],
                marker="o",
                label=method,
                color=colors[method],
            )
        ax.set_title(title)
        ax.set_xlabel("Expression bin")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean PCC")
    axes[1].legend(frameon=False, loc="best")
    save_figure(fig, output_dir, "expression_bin_pcc")


def plot_detection_rate_tradeoff(summary_df, output_dir):
    if summary_df is None:
        return
    methods = sorted(summary_df["method"].dropna().unique())
    colors = method_colors(methods)
    metrics = [
        ("mean_recall", "Recall"),
        ("mean_precision", "Precision"),
        ("mean_fpr", "FPR"),
        ("mean_auprc", "AUPRC"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (column, title) in zip(axes.ravel(), metrics):
        for method in methods:
            sub = summary_df[summary_df["method"] == method].sort_values("bin")
            if column not in sub.columns:
                continue
            ax.plot(
                sub["bin"],
                sub[column],
                marker="o",
                label=method,
                color=colors[method],
            )
        ax.set_title(title)
        ax.set_xlabel("Detection-rate bin")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Mean value")
    axes[1, 0].set_ylabel("Mean value")
    axes[0, 1].legend(frameon=False, loc="best")
    save_figure(fig, output_dir, "detection_rate_bin_tradeoff")


def plot_false_positive_analysis(eval_df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    boxplot_by_method(
        axes[0],
        eval_df,
        [("FPR", "false_positive_rate")],
        ylabel="FPR",
        title="False Positive Rate",
    )
    boxplot_by_method(
        axes[1],
        eval_df,
        [("Leakage", "background_leakage_ratio")],
        ylabel="Background leakage ratio",
        title="Background Leakage",
    )
    save_figure(fig, output_dir, "false_positive_analysis")

    if {"precision", "recall"}.issubset(eval_df.columns):
        methods = sorted(eval_df["method"].dropna().unique())
        colors = method_colors(methods)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        for method in methods:
            sub = eval_df[eval_df["method"] == method]
            ax.scatter(
                sub["recall"],
                sub["precision"],
                s=16,
                alpha=0.45,
                color=colors[method],
                label=method,
            )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Per-gene Precision vs Recall")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="best")
        save_figure(fig, output_dir, "precision_recall_gene_scatter")


def plot_expression_value_statistics(eval_df, output_dir):
    if not {"gt_expr_zero_fraction", "pred_expr_zero_fraction"}.issubset(
        eval_df.columns
    ):
        print("Skipping expression-value statistics plots: no gt_expr/pred_expr columns.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    boxplot_by_method(
        axes[0],
        eval_df,
        [("GT", "gt_expr_zero_fraction"), ("Prediction", "pred_expr_zero_fraction")],
        ylabel="Zero fraction",
        title="Zero-value Fraction",
    )
    boxplot_by_method(
        axes[1],
        eval_df,
        [
            ("GT nonzero", "gt_expr_nonzero_mean"),
            ("Prediction nonzero", "pred_expr_nonzero_mean"),
        ],
        ylabel="Nonzero mean expression",
        title="Nonzero Expression Mean",
    )
    save_figure(fig, output_dir, "expression_value_zero_and_nonzero_mean")

    distribution_columns = [
        ("GT median", "gt_expr_q50"),
        ("Prediction median", "pred_expr_q50"),
        ("GT 95th", "gt_expr_q95"),
        ("Prediction 95th", "pred_expr_q95"),
    ]
    if all(column in eval_df.columns for _, column in distribution_columns):
        fig, ax = plt.subplots(
            figsize=(max(7, eval_df["method"].nunique() * 2.0), 4.4)
        )
        boxplot_by_method(
            ax,
            eval_df,
            distribution_columns,
            ylabel="Expression value",
            title="Expression-value Distribution Quantiles",
        )
        save_figure(fig, output_dir, "expression_value_distribution_quantiles")


def select_pr_genes(eval_df):
    metric = "auprc" if "auprc" in eval_df.columns else "masked_pcc"
    gene_scores = (
        eval_df[["gene", metric]]
        .dropna()
        .groupby("gene", as_index=False)[metric]
        .mean()
        .sort_values(metric)
    )
    if gene_scores.empty:
        return sorted(eval_df["gene"].dropna().unique())[:PR_CURVE_GENE_COUNT]
    indices = np.linspace(0, len(gene_scores) - 1, min(PR_CURVE_GENE_COUNT, len(gene_scores)))
    indices = np.unique(np.round(indices).astype(int))
    return gene_scores.iloc[indices]["gene"].tolist()


def plot_precision_recall_curves(eval_df, method_dirs, gt_dir, output_dir, gt_threshold):
    if precision_recall_curve is None or average_precision_score is None:
        print("Skipping raw precision-recall curves: sklearn is unavailable.")
        return
    if not method_dirs:
        print("Skipping raw precision-recall curves: no prediction directories.")
        return

    genes = select_pr_genes(eval_df)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    methods = [method for method in sorted(eval_df["method"].unique()) if method in method_dirs]
    colors = method_colors(methods)
    for method in methods:
        labels_all = []
        scores_all = []
        pred_dir = method_dirs[method]
        for gene in genes:
            gt_path = gt_dir / f"{gene}.pickle"
            pred_path = resolve_prediction_path(pred_dir, gene)
            if not gt_path.exists() or pred_path is None:
                continue
            gt = load_pickle_array(gt_path)
            pred = load_pickle_array(pred_path)
            valid = np.isfinite(gt) & np.isfinite(pred)
            if not valid.any():
                continue
            labels = (gt[valid] > gt_threshold).astype(np.uint8)
            scores = pred[valid].astype(np.float64)
            if labels.size > PR_CURVE_MAX_PIXELS_PER_GENE:
                step = int(math.ceil(labels.size / PR_CURVE_MAX_PIXELS_PER_GENE))
                labels = labels[::step]
                scores = scores[::step]
            labels_all.append(labels)
            scores_all.append(scores)
        if not labels_all:
            continue
        labels = np.concatenate(labels_all)
        scores = np.concatenate(scores_all)
        if labels.size == 0 or labels.min() == labels.max():
            continue
        precision, recall, _ = precision_recall_curve(labels, scores)
        auprc = average_precision_score(labels, scores)
        ax.plot(
            recall,
            precision,
            color=colors[method],
            label=f"{method} AUPRC={auprc:.3f}",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Raw Precision-Recall Curves ({len(genes)} genes)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")
    save_figure(fig, output_dir, "precision_recall_curve")


def zscore(series):
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(skipna=True)
    if not np.isfinite(std) or std == 0:
        return values * 0.0
    return (values - values.mean(skipna=True)) / std


def pick_first_unique(candidates, used):
    for gene in candidates:
        if gene not in used and isinstance(gene, str):
            used.add(gene)
            return gene
    return None


def select_representative_genes(eval_df, gene_meta):
    if gene_meta is None or gene_meta.empty:
        return []
    ref = eval_df[eval_df["method"] == "SpaSuper"].copy()
    if ref.empty:
        return []
    used = set()
    selected = []

    low_genes = set(
        gene_meta.loc[gene_meta["expression_bin"] == 1, "gene"].dropna().astype(str)
    )
    low_ref = ref[ref["gene"].isin(low_genes)].copy()
    if not low_ref.empty:
        low_ref["selection_score"] = low_ref["masked_pcc"]
        low_ref = low_ref.sort_values("selection_score", ascending=False)
        gene = pick_first_unique(low_ref["gene"].tolist(), used)
        if gene is not None:
            selected.append(
                {
                    "criterion": "low_expression_spasuper_masked_pcc",
                    "gene": gene,
                }
            )

    drop_df = ref.copy()
    drop_df["masked_to_unmasked_drop"] = (
        drop_df["masked_pcc"] - drop_df["unmasked_pcc"]
    )
    drop_df["selection_score"] = (
        zscore(drop_df["masked_to_unmasked_drop"])
        + zscore(drop_df["false_positive_rate"])
    )
    drop_df = drop_df.sort_values("selection_score", ascending=False)
    gene = pick_first_unique(drop_df["gene"].tolist(), used)
    if gene is not None:
        selected.append(
            {
                "criterion": "large_nomask_drop_high_fpr",
                "gene": gene,
            }
        )

    metric_columns = [
        column
        for column in (
            "masked_pcc",
            "unmasked_pcc",
            "recall",
            "precision",
            "false_positive_rate",
            "auprc",
        )
        if column in eval_df.columns
    ]
    if metric_columns:
        gene_means = eval_df.groupby("gene")[metric_columns].mean(numeric_only=True)
        medians = gene_means.median(numeric_only=True)
        closeness = (gene_means - medians).abs().mean(axis=1)
        gene = pick_first_unique(closeness.sort_values().index.tolist(), used)
        if gene is not None:
            selected.append({"criterion": "all_methods_near_median", "gene": gene})

    return selected


def load_pseudo_visium(gene, cnts_file, locs_file, target_shape):
    if not cnts_file.exists() or not locs_file.exists():
        return None
    cnts = pd.read_csv(cnts_file, sep="\t", index_col=0)
    if gene not in cnts.columns:
        return None
    locs = pd.read_csv(locs_file, sep="\t")
    if not {"spot", "x", "y"}.issubset(locs.columns):
        return None
    merged = locs.set_index("spot").join(cnts[[gene]], how="inner")
    if merged.empty:
        return None
    height, width = target_shape
    x = merged["x"].to_numpy(dtype=float)
    y = merged["y"].to_numpy(dtype=float)
    values = merged[gene].to_numpy(dtype=float)
    if x.max() == x.min() or y.max() == y.min():
        return None
    xi = np.round((x - x.min()) / (x.max() - x.min()) * (width - 1)).astype(int)
    yi = np.round((y - y.min()) / (y.max() - y.min()) * (height - 1)).astype(int)
    image_sum = np.zeros(target_shape, dtype=np.float64)
    image_count = np.zeros(target_shape, dtype=np.float64)
    np.add.at(image_sum, (yi, xi), values)
    np.add.at(image_count, (yi, xi), 1.0)
    image = np.full(target_shape, np.nan, dtype=np.float64)
    observed = image_count > 0
    image[observed] = image_sum[observed] / image_count[observed]
    return image


def finite_percentile(arrays, percentile, absolute=False):
    values = []
    for array in arrays:
        if array is None:
            continue
        finite = array[np.isfinite(array)]
        if finite.size:
            values.append(np.abs(finite) if absolute else finite)
    if not values:
        return np.nan
    return float(np.nanpercentile(np.concatenate(values), percentile))


def plot_representative_gene(gene, criterion, method_dirs, gt_dir, cnts_file, locs_file, output_dir):
    gt_path = gt_dir / f"{gene}.pickle"
    if not gt_path.exists():
        print(f"Skipping representative gene {gene}: missing GT {gt_path}")
        return
    gt = load_pickle_array(gt_path)
    pseudo = load_pseudo_visium(gene, cnts_file, locs_file, gt.shape)

    predictions = {}
    errors = {}
    for method, pred_dir in method_dirs.items():
        pred_path = resolve_prediction_path(pred_dir, gene)
        if pred_path is None:
            continue
        pred = load_pickle_array(pred_path)
        if pred.shape != gt.shape:
            print(f"Skipping {method} {gene}: shape mismatch {pred.shape} vs {gt.shape}")
            continue
        predictions[method] = pred
        errors[method] = pred - gt

    if not predictions:
        print(f"Skipping representative gene {gene}: no prediction arrays found.")
        return

    expression_arrays = [gt, pseudo, *predictions.values()]
    vmax = finite_percentile(expression_arrays, 99.5)
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    residual_limit = finite_percentile(errors.values(), 99.5, absolute=True)
    if not np.isfinite(residual_limit) or residual_limit <= 0:
        residual_limit = 1.0

    methods = list(predictions.keys())
    ncols = 2 + len(methods)
    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=(max(8, ncols * 2.6), 5.4),
        constrained_layout=True,
    )
    expr_cmap = plt.get_cmap("magma").copy()
    expr_cmap.set_bad("white")
    err_cmap = plt.get_cmap("coolwarm").copy()
    err_cmap.set_bad("white")

    top_images = [("Ground truth", gt), ("Pseudo-Visium input", pseudo)]
    top_images.extend((method, predictions[method]) for method in methods)
    for ax, (title, array) in zip(axes[0], top_images):
        ax.set_title(title)
        if array is None:
            ax.text(0.5, 0.5, "Not available", ha="center", va="center")
            ax.set_axis_off()
            continue
        image = ax.imshow(array, cmap=expr_cmap, vmin=0.0, vmax=vmax)
        ax.set_axis_off()

    axes[1, 0].set_axis_off()
    axes[1, 1].set_axis_off()
    for index, method in enumerate(methods, start=2):
        ax = axes[1, index]
        ax.set_title(f"{method} error")
        err_image = ax.imshow(
            errors[method],
            cmap=err_cmap,
            vmin=-residual_limit,
            vmax=residual_limit,
        )
        ax.set_axis_off()

    fig.suptitle(f"{gene} ({criterion})", fontsize=12)
    fig.colorbar(image, ax=axes[0, :], fraction=0.018, pad=0.02, label="Expression")
    fig.colorbar(
        err_image,
        ax=axes[1, 2:],
        fraction=0.018,
        pad=0.02,
        label="Prediction - GT",
    )
    stem = f"representative_{sanitize_name(criterion)}_{sanitize_name(gene)}"
    save_figure(fig, output_dir, stem)


def plot_representative_genes(
    eval_df, gene_meta, method_dirs, gt_dir, cnts_file, locs_file, output_dir
):
    if not method_dirs:
        print("Skipping representative gene maps: no prediction directories.")
        return
    selected = select_representative_genes(eval_df, gene_meta)
    if not selected:
        print("Skipping representative gene maps: no representative genes selected.")
        return
    pd.DataFrame(selected).to_csv(output_dir / "representative_genes.csv", index=False)
    print(f"Wrote {output_dir / 'representative_genes.csv'}")
    for item in selected:
        plot_representative_gene(
            gene=item["gene"],
            criterion=item["criterion"],
            method_dirs=method_dirs,
            gt_dir=gt_dir,
            cnts_file=cnts_file,
            locs_file=locs_file,
            output_dir=output_dir,
        )


def get_args():
    parser = argparse.ArgumentParser(
        description="Plot reviewer-response metric figures from evaluation outputs."
    )
    parser.add_argument(
        "--prefix",
        type=Path,
        required=True,
        help="SpaSuper dataset directory containing counts and locations.",
    )
    parser.add_argument(
        "--eval_file",
        type=Path,
        default=None,
        help="Per-gene evaluation TSV. Default: --prefix/outputs/evaluation.tsv.",
    )
    parser.add_argument(
        "--bin_dir",
        type=Path,
        default=None,
        help="Bin-analysis directory. Default: dirname(--eval_file)/bin_analysis.",
    )
    parser.add_argument(
        "--gt_dir",
        type=Path,
        required=True,
        help="Ground-truth directory containing one pickle file per gene.",
    )
    parser.add_argument(
        "--cnts_file",
        type=Path,
        default=None,
        help="Pseudo-Visium count TSV. Default: --prefix/cnts.tsv.",
    )
    parser.add_argument(
        "--locs_file",
        type=Path,
        default=None,
        help="Pseudo-Visium location TSV. Default: --prefix/locs.tsv.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Figure output directory. Default: dirname(--eval_file)/figures.",
    )
    parser.add_argument(
        "--prediction_dir",
        type=Path,
        default=None,
        help="SpaSuper per-gene pickle directory. Default: --prefix/outputs/cnts_super_HIPT.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    prefix = args.prefix
    eval_file = args.eval_file or (prefix / "outputs" / "evaluation.tsv")
    outputs_dir = eval_file.parent
    bin_dir = args.bin_dir or (outputs_dir / "bin_analysis")
    gt_dir = args.gt_dir
    cnts_file = args.cnts_file or (prefix / "cnts.tsv")
    locs_file = args.locs_file or (prefix / "locs.tsv")
    output_dir = args.output_dir or (outputs_dir / "figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_df = load_eval_table(eval_file)
    expression_summary = load_csv_if_exists(bin_dir / "bin_summary_expression.csv")
    detection_summary = load_csv_if_exists(
        bin_dir / "bin_summary_detection_rate.csv"
    )
    gene_meta = load_csv_if_exists(bin_dir / "gene_bin_metadata.csv")

    methods = set(eval_df["method"].dropna().unique())
    if methods != {"SpaSuper"}:
        raise ValueError("The evaluation table must contain only SpaSuper results.")
    prediction_dir = args.prediction_dir or (outputs_dir / "cnts_super_HIPT")
    method_dirs = {"SpaSuper": prediction_dir} if prediction_dir.exists() else {}

    if "gt_threshold" in eval_df.columns and eval_df["gt_threshold"].notna().any():
        gt_threshold = float(eval_df["gt_threshold"].dropna().iloc[0])
    elif "positive_threshold" in eval_df.columns and eval_df["positive_threshold"].notna().any():
        gt_threshold = float(eval_df["positive_threshold"].dropna().iloc[0])
    else:
        gt_threshold = 0.0

    plot_masked_unmasked(eval_df, output_dir)
    plot_expression_bin_pcc(expression_summary, output_dir)
    plot_detection_rate_tradeoff(detection_summary, output_dir)
    plot_false_positive_analysis(eval_df, output_dir)
    plot_expression_value_statistics(eval_df, output_dir)
    plot_precision_recall_curves(
        eval_df,
        method_dirs=method_dirs,
        gt_dir=gt_dir,
        output_dir=output_dir,
        gt_threshold=gt_threshold,
    )
    plot_representative_genes(
        eval_df,
        gene_meta=gene_meta,
        method_dirs=method_dirs,
        gt_dir=gt_dir,
        cnts_file=cnts_file,
        locs_file=locs_file,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
