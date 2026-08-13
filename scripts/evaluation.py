#!/usr/bin/env python3
"""Evaluate SpaSuper predictions with positive masks and without masks.

The script keeps the existing all_criteria() data contract: per-gene pickle
arrays for ground truth and predictions, plus a gene-names.txt file.

File layout by reviewer-response task:
1. Existing data/result wiring: paths, method discovery, pickle/gene loading.
2. Masked vs unmasked metrics: PCC/cosine/RMSE/MAE/SSIM and mask styles.
3. Detection-level metrics: TP/FN/FP/TN, precision/recall/FPR/AUPRC.
4. Expression/detection-rate bins: gene metadata and SpaSuper summaries.
"""

import argparse
import csv
import math
import multiprocessing as mp
import pickle
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np


# Optional metric/statistics backends.
try:
    from skimage.metrics import structural_similarity as skimage_ssim
except ImportError:  # pragma: no cover - depends on the local environment.
    skimage_ssim = None

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:  # pragma: no cover - depends on the local environment.
    average_precision_score = None
    roc_auc_score = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover - depends on the local environment.
    Image = None


# 1. Existing data/result wiring.
AUTO_PRED_THRESHOLD = "auto"
GT_TRANSFORM_NONE = "none"
GT_TRANSFORM_NORMALIZE_TOTAL_LOG1P = "normalize_total_log1p"
GT_TRANSFORM_TARGET_SUM_DEFAULT = 1e4
DEFAULT_LOG_NAME = "postprocess_after_cnts_super_HIPT.log"


# 2. Reconstruction metric output columns.
RECONSTRUCTION_STYLES = ("zero_background", "positive_only", "unmasked")
RECONSTRUCTION_METRICS = ("pcc", "cosine", "rmse", "mae", "ssim")
FAST_RECONSTRUCTION_METRICS = ("pcc", "cosine", "rmse", "mae")
SPOT_LEVEL_METRICS = ("pcc", "cosine", "rmse", "mae")
RECONSTRUCTION_COLUMNS = [
    f"{style}_{metric}"
    for style in RECONSTRUCTION_STYLES
    for metric in RECONSTRUCTION_METRICS
]
RECONSTRUCTION_N_COLUMNS = [
    f"{style}_n_positions" for style in RECONSTRUCTION_STYLES
]

# Reviewer-facing display order. These are the metrics used in the current
# analysis contract: primary OBC reconstruction, continuous error diagnostics,
# then supplementary unmasked structure.
ANALYSIS_POSITION_COLUMNS = [
    "zero_background_n_positions",
    "unmasked_n_positions",
    "positive_support_n_positions",
    "observed_zero_n_positions",
    "positive_only_n_positions",
]
ANALYSIS_TIER_COLUMNS = [
    "zero_background_pcc",
    "zero_background_ssim",
    "unmasked_rmse",
    "unmasked_mae",
    "positive_support_rmse",
    "positive_support_mae",
    "observed_zero_rmse",
    "observed_zero_mae",
    "unmasked_pcc",
    "unmasked_ssim",
]
REMAINING_RECONSTRUCTION_COLUMNS = [
    column for column in RECONSTRUCTION_COLUMNS if column not in ANALYSIS_TIER_COLUMNS
]

# Backward-compatible aliases used by plot_reviewer_metrics.py and older tables.
METRIC_COLUMNS = [
    "masked_pcc",
    "masked_cosine",
    "masked_rmse",
    "masked_mae",
    "masked_ssim",
    "unmasked_pcc",
    "unmasked_cosine",
    "unmasked_rmse",
    "unmasked_mae",
    "unmasked_ssim",
    *RECONSTRUCTION_COLUMNS,
]


# 3. Detection-level output columns.
DETECTION_COLUMNS = [
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
    "background_mean_prediction",
    "background_mae",
    "background_sum_ratio",
    "false_positive_mean_intensity",
    "background_leakage_ratio",
    "auprc",
    "auroc",
]


# Raw expression-value distribution output columns.
VALUE_DISTRIBUTION_QUANTILES = [
    ("q01", 0.01),
    ("q05", 0.05),
    ("q10", 0.10),
    ("q25", 0.25),
    ("q50", 0.50),
    ("q75", 0.75),
    ("q90", 0.90),
    ("q95", 0.95),
    ("q99", 0.99),
]
NONZERO_DISTRIBUTION_QUANTILES = [
    ("nonzero_q50", 0.50),
    ("nonzero_q90", 0.90),
    ("nonzero_q95", 0.95),
]
EXPRESSION_STAT_PREFIXES = ("gt_expr", "pred_expr")
EXPRESSION_STAT_BASE_COLUMNS = [
    "total_pixels",
    "finite_pixels",
    "nan_pixels",
    "nan_fraction",
    "zero_pixels",
    "zero_fraction",
    "nonzero_pixels",
    "nonzero_fraction",
    "positive_pixels",
    "positive_fraction",
    "negative_pixels",
    "negative_fraction",
    "mean",
    "std",
    "min",
    *(name for name, _ in VALUE_DISTRIBUTION_QUANTILES),
    "max",
    "nonzero_mean",
    *(name for name, _ in NONZERO_DISTRIBUTION_QUANTILES),
    "nonzero_max",
]
EXPRESSION_OUTPUT_STAT_BASE_COLUMNS = [
    "zero_fraction",
    "nonzero_fraction",
    "mean",
    "std",
    "q50",
    "q90",
    "q95",
    "q99",
    "max",
    "nonzero_mean",
    "nonzero_q50",
    "nonzero_q95",
]
EXPRESSION_STAT_COLUMNS = [
    f"{prefix}_{column}"
    for prefix in EXPRESSION_STAT_PREFIXES
    for column in EXPRESSION_OUTPUT_STAT_BASE_COLUMNS
]
EXPRESSION_SUMMARY_BASE_COLUMNS = [
    "micro_zero_fraction",
    "mean_gene_mean",
    "mean_gene_q50",
    "mean_gene_q95",
    "mean_gene_nonzero_mean",
    "mean_gene_max",
]
EXPRESSION_SUMMARY_COLUMNS = [
    f"{prefix}_{column}"
    for prefix in EXPRESSION_STAT_PREFIXES
    for column in EXPRESSION_SUMMARY_BASE_COLUMNS
]


# 4. Expression-bin / detection-rate-bin output settings.
BIN_LABELS = {
    1: "Bin1_lowest_0_20",
    2: "Bin2_20_40",
    3: "Bin3_40_60",
    4: "Bin4_60_80",
    5: "Bin5_highest_80_100",
}

BIN_METRICS = [
    # 1. Primary oracle-background-controlled reconstruction.
    ("zero_background_pcc", "obc_pcc"),
    ("zero_background_ssim", "obc_ssim"),
    # 2. Continuous full-map/support/background error assessment.
    ("unmasked_rmse", "unmasked_rmse"),
    ("unmasked_mae", "unmasked_mae"),
    ("positive_support_rmse", "positive_support_rmse"),
    ("positive_support_mae", "positive_support_mae"),
    ("observed_zero_rmse", "observed_zero_rmse"),
    ("observed_zero_mae", "observed_zero_mae"),
    # 3. Supplementary complete-map structure.
    ("unmasked_pcc", "unmasked_pcc"),
    ("unmasked_ssim", "unmasked_ssim"),
    # Remaining reconstruction/detection diagnostics.
    ("positive_only_pcc", "positive_only_pcc"),
    ("masked_pcc", "masked_pcc"),
    ("zero_background_pcc", "zero_background_pcc"),
    ("zero_background_ssim", "zero_background_ssim"),
    ("zero_background_cosine", "zero_background_cosine"),
    ("unmasked_cosine", "unmasked_cosine"),
    ("positive_only_cosine", "positive_only_cosine"),
    ("masked_cosine", "masked_cosine"),
    ("zero_background_rmse", "zero_background_rmse"),
    ("zero_background_mae", "zero_background_mae"),
    ("positive_only_rmse", "positive_only_rmse"),
    ("positive_only_mae", "positive_only_mae"),
    ("masked_rmse", "masked_rmse"),
    ("recall", "recall"),
    ("precision", "precision"),
    ("false_positive_rate", "fpr"),
    ("auprc", "auprc"),
    ("background_mean_prediction", "background_mean_prediction"),
    ("background_mae", "background_mae"),
    ("background_sum_ratio", "background_sum_ratio"),
]


# 1. Existing data/result wiring helpers.
def read_lines(filename):
    with open(filename, "r") as handle:
        return [line.rstrip() for line in handle]


def load_pickle_array(filename):
    with open(filename, "rb") as handle:
        value = pickle.load(handle)
    return np.asarray(value, dtype=np.float64)


def load_support_mask(filename):
    if filename is None:
        return None
    if Image is None:
        raise ImportError("Pillow is required to read --support_mask images.")
    with Image.open(filename) as image:
        mask = np.asarray(image.convert("L"))
    return mask > 0


def resolve_support_mask(mask_file, prefix, gt_dir):
    candidates = []
    if mask_file is not None:
        candidates.append(mask_file)
    candidates.extend(
        [
            prefix / "mask-small.png",
            gt_dir.parent / "mask-small.png",
        ]
    )
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


def apply_support_mask(values, support_mask):
    values = np.asarray(values, dtype=np.float64)
    if support_mask is None:
        return values
    if values.shape != support_mask.shape:
        raise ValueError(
            f"Support mask shape mismatch: values {values.shape}, "
            f"mask {support_mask.shape}"
        )
    masked = values.astype(np.float64, copy=True)
    masked[~support_mask] = np.nan
    return masked


def parse_pred_threshold(value):
    if isinstance(value, str) and value.strip().lower() == AUTO_PRED_THRESHOLD:
        return AUTO_PRED_THRESHOLD
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "Expected a numeric prediction threshold or 'auto'."
        ) from exc


def infer_dataset_name(prefix):
    prefix = prefix.resolve()
    if prefix.name:
        return prefix.name
    return prefix.parent.name


def resolve_gene_names(gene_names_file, prefix, gt_dir):
    candidates = [
        gene_names_file,
        prefix / "gene-names.txt",
        gt_dir.parent / "gene-names.txt",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return read_lines(candidate)

    genes = sorted(path.stem for path in gt_dir.glob("*.pickle"))
    if not genes:
        raise FileNotFoundError(
            "No gene-names.txt found and no GT pickle files were found."
        )
    return genes


def compute_gt_total(gene_names, gt_dir, missing, support_mask=None):
    gt_total = None
    expected_shape = None
    used_genes = 0
    for gene in gene_names:
        gt_path = gt_dir / f"{gene}.pickle"
        if not gt_path.exists():
            if missing == "skip":
                continue
            raise FileNotFoundError(f"Missing GT pickle for gene {gene}: {gt_path}")

        gt = apply_support_mask(load_pickle_array(gt_path), support_mask)
        if gt_total is None:
            gt_total = np.zeros_like(gt, dtype=np.float64)
            expected_shape = gt.shape
        elif gt.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch while computing GT totals, gene {gene}: "
                f"expected {expected_shape}, got {gt.shape}"
            )

        finite = np.isfinite(gt)
        gt_total[finite] += gt[finite]
        used_genes += 1

    if gt_total is None or used_genes == 0:
        raise ValueError("No GT arrays available to compute normalize_total totals.")
    return gt_total


def transform_gt_array(gt, gt_total, mode, target_sum):
    if mode == GT_TRANSFORM_NONE:
        return gt
    if mode != GT_TRANSFORM_NORMALIZE_TOTAL_LOG1P:
        raise ValueError(f"Unsupported GT transform mode: {mode}")
    if gt_total is None:
        raise ValueError("GT total is required for normalize_total_log1p.")
    if gt.shape != gt_total.shape:
        raise ValueError(
            f"Shape mismatch for GT transform: gt {gt.shape}, total {gt_total.shape}"
        )

    transformed = np.full_like(gt, np.nan, dtype=np.float64)
    finite_gene = np.isfinite(gt)
    valid_total = np.isfinite(gt_total) & (gt_total > 0)
    scaled = finite_gene & valid_total
    transformed[scaled] = np.log1p(gt[scaled] * (float(target_sum) / gt_total[scaled]))
    transformed[finite_gene & ~valid_total] = 0.0
    return transformed


# 2. Masked vs unmasked metric helpers.
def finite_region(gt, pred, region_mask=None):
    mask = np.isfinite(gt) & np.isfinite(pred)
    if region_mask is not None:
        mask &= region_mask
    return gt[mask], pred[mask], int(mask.sum())


def safe_pcc(gt_values, pred_values):
    if gt_values.size < 2 or pred_values.size < 2:
        return np.nan
    gt_delta = gt_values - np.mean(gt_values)
    pred_delta = pred_values - np.mean(pred_values)
    denom = math.sqrt(float(np.dot(gt_delta, gt_delta) * np.dot(pred_delta, pred_delta)))
    if denom == 0:
        return np.nan
    return float(np.dot(gt_delta, pred_delta) / denom)


def safe_cosine(gt_values, pred_values):
    if gt_values.size == 0:
        return np.nan
    denom = np.linalg.norm(gt_values) * np.linalg.norm(pred_values)
    if denom == 0:
        return np.nan
    return float(np.dot(gt_values, pred_values) / denom)


def safe_rmse(gt_values, pred_values):
    if gt_values.size == 0:
        return np.nan
    return float(np.sqrt(np.mean((pred_values - gt_values) ** 2)))


def safe_mae(gt_values, pred_values):
    if gt_values.size == 0:
        return np.nan
    return float(np.mean(np.abs(pred_values - gt_values)))


def safe_divide(numerator, denominator):
    if denominator == 0:
        return np.nan
    return float(numerator / denominator)


def safe_f1(precision, recall):
    if not np.isfinite(precision) or not np.isfinite(recall):
        return np.nan
    denom = precision + recall
    if denom == 0:
        return 0.0
    return float(2 * precision * recall / denom)


def safe_auprc(labels, scores):
    if average_precision_score is None:
        return np.nan
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0 or not labels.any() or labels.all():
        return np.nan
    try:
        return float(average_precision_score(labels.astype(int), scores))
    except ValueError:
        return np.nan


def safe_auroc(labels, scores):
    if roc_auc_score is None:
        return np.nan
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0 or not labels.any() or labels.all():
        return np.nan
    try:
        return float(roc_auc_score(labels.astype(int), scores))
    except ValueError:
        return np.nan


def minmax_normalize(x):
    x = x.copy()
    finite = np.isfinite(x)
    if not finite.any():
        return x
    min_value = np.nanmin(x[finite])
    max_value = np.nanmax(x[finite])
    denom = max_value - min_value
    if denom == 0:
        x[finite] = 0.0
    else:
        x[finite] = (x[finite] - min_value) / (denom + 1e-12)
    return x


def prepare_arrays_for_metrics(gt, pred, normalization):
    if normalization == "none":
        return gt.astype(np.float64, copy=True), pred.astype(np.float64, copy=True)
    if normalization == "minmax":
        return minmax_normalize(gt), minmax_normalize(pred)
    raise ValueError(f"Unsupported normalization mode: {normalization}")


def minmax_normalize_columns(x):
    x = x.astype(np.float64, copy=True)
    finite = np.isfinite(x)
    for col in range(x.shape[1]):
        col_finite = finite[:, col]
        if not col_finite.any():
            continue
        min_value = np.nanmin(x[col_finite, col])
        max_value = np.nanmax(x[col_finite, col])
        denom = max_value - min_value
        if denom == 0:
            x[col_finite, col] = 0.0
        else:
            x[col_finite, col] = (x[col_finite, col] - min_value) / (denom + 1e-12)
    return x


def prepare_spot_arrays_for_metrics(gt, pred, normalization):
    if normalization == "none":
        return gt.astype(np.float64, copy=True), pred.astype(np.float64, copy=True)
    if normalization == "minmax":
        return minmax_normalize_columns(gt), minmax_normalize_columns(pred)
    raise ValueError(f"Unsupported normalization mode: {normalization}")


def safe_ssim(gt, pred, region_mask=None, data_range_source="combined"):
    if skimage_ssim is None:
        return np.nan

    gt_img = gt.copy()
    pred_img = pred.copy()
    finite = np.isfinite(gt_img) & np.isfinite(pred_img)
    if region_mask is not None:
        finite &= region_mask
        if not finite.any():
            return np.nan

    if not finite.any():
        return np.nan

    gt_img[~np.isfinite(gt_img)] = 0.0
    pred_img[~np.isfinite(pred_img)] = 0.0
    if data_range_source == "prediction":
        data_range = float(np.max(pred_img) - np.min(pred_img))
    else:
        low = min(float(np.min(gt_img)), float(np.min(pred_img)))
        high = max(float(np.max(gt_img)), float(np.max(pred_img)))
        data_range = high - low
    if data_range == 0:
        return np.nan

    try:
        if region_mask is None:
            return float(skimage_ssim(gt_img, pred_img, data_range=data_range))
        _, ssim_map = skimage_ssim(
            gt_img,
            pred_img,
            data_range=data_range,
            full=True,
        )
        values = ssim_map[finite]
        if values.size == 0:
            return np.nan
        return float(np.mean(values))
    except ValueError:
        return np.nan


def evaluate_mode(
    gt_norm,
    pred_norm,
    region_mask,
    ssim_mask,
    ssim_data_range="combined",
    compute_ssim=True,
):
    gt_values, pred_values, n_positions = finite_region(gt_norm, pred_norm, region_mask)
    return {
        "n_positions": n_positions,
        "pcc": safe_pcc(gt_values, pred_values),
        "cosine": safe_cosine(gt_values, pred_values),
        "rmse": safe_rmse(gt_values, pred_values),
        "mae": safe_mae(gt_values, pred_values),
        "ssim": (
            safe_ssim(
                gt_norm,
                pred_norm,
                region_mask=ssim_mask,
                data_range_source=ssim_data_range,
            )
            if compute_ssim
            else np.nan
        ),
    }


def empty_metrics():
    values = {column: 0 for column in RECONSTRUCTION_N_COLUMNS}
    values.update(
        {
            "masked_n_positions": 0,
            "unmasked_n_positions": 0,
            "positive_support_n_positions": 0,
            "observed_zero_n_positions": 0,
        }
    )
    for column in METRIC_COLUMNS:
        values[column] = np.nan
    for column in ANALYSIS_TIER_COLUMNS:
        values[column] = np.nan
    return values


def zero_background_arrays(gt, pred, positive_mask):
    gt_masked = gt.astype(np.float64, copy=True)
    pred_masked = pred.astype(np.float64, copy=True)
    background = np.isfinite(gt_masked) & ~positive_mask
    gt_masked[background] = 0.0
    pred_masked[background] = 0.0
    return gt_masked, pred_masked


def evaluate_gene(
    gt,
    pred,
    positive_mask,
    support_mask,
    mask_mode,
    normalization,
    masked_style,
    compute_ssim=True,
):
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape}, prediction {pred.shape}")

    values = empty_metrics()
    gt = apply_support_mask(gt, support_mask)
    pred = apply_support_mask(pred, support_mask)

    gt_full_norm, pred_full_norm = prepare_arrays_for_metrics(
        gt,
        pred,
        normalization,
    )
    positive_only = evaluate_mode(
        gt_norm=gt_full_norm,
        pred_norm=pred_full_norm,
        region_mask=positive_mask,
        ssim_mask=positive_mask,
        compute_ssim=compute_ssim,
    )

    gt_zero_background, pred_zero_background = zero_background_arrays(
        gt,
        pred,
        positive_mask,
    )
    gt_zero_norm, pred_zero_norm = prepare_arrays_for_metrics(
        gt_zero_background,
        pred_zero_background,
        normalization,
    )
    pred_zero_norm = np.nan_to_num(pred_zero_norm, nan=0.0)
    zero_background = evaluate_mode(
        gt_norm=gt_zero_norm,
        pred_norm=pred_zero_norm,
        region_mask=None,
        ssim_mask=support_mask,
        ssim_data_range="prediction",
        compute_ssim=compute_ssim,
    )
    unmasked = evaluate_mode(
        gt_norm=gt_full_norm,
        pred_norm=pred_full_norm,
        region_mask=None,
        ssim_mask=support_mask,
        compute_ssim=compute_ssim,
    )
    observed_zero_mask = (
        np.isfinite(gt_full_norm)
        & np.isfinite(pred_full_norm)
        & ~positive_mask
    )
    observed_zero = evaluate_mode(
        gt_norm=gt_full_norm,
        pred_norm=pred_full_norm,
        region_mask=observed_zero_mask,
        ssim_mask=None,
        compute_ssim=False,
    )

    for style, result in [
        ("zero_background", zero_background),
        ("positive_only", positive_only),
        ("unmasked", unmasked),
    ]:
        values[f"{style}_n_positions"] = result["n_positions"]
        for metric in RECONSTRUCTION_METRICS:
            values[f"{style}_{metric}"] = result[metric]

    # Backward-compatible aliases: "masked" keeps the historical zero-background style.
    values.update(
        {
            # Current analysis terminology. Positive-support is the same
            # continuous GT-positive region historically named positive_only.
            "positive_support_n_positions": positive_only["n_positions"],
            "positive_support_rmse": positive_only["rmse"],
            "positive_support_mae": positive_only["mae"],
            "observed_zero_n_positions": observed_zero["n_positions"],
            "observed_zero_rmse": observed_zero["rmse"],
            "observed_zero_mae": observed_zero["mae"],
            "masked_n_positions": zero_background["n_positions"],
            "masked_pcc": zero_background["pcc"],
            "masked_cosine": zero_background["cosine"],
            "masked_rmse": zero_background["rmse"],
            "masked_mae": zero_background["mae"],
            "masked_ssim": zero_background["ssim"],
            "unmasked_n_positions": unmasked["n_positions"],
            "unmasked_pcc": unmasked["pcc"],
            "unmasked_cosine": unmasked["cosine"],
            "unmasked_rmse": unmasked["rmse"],
            "unmasked_mae": unmasked["mae"],
            "unmasked_ssim": unmasked["ssim"],
        }
        )

    return values


# 3. Detection-level / false-positive helpers.
def evaluate_detection(
    gt,
    pred,
    gt_threshold,
    pred_threshold,
    support_mask=None,
    compute_rank_metrics=True,
):
    gt = apply_support_mask(gt, support_mask)
    pred = apply_support_mask(pred, support_mask)
    valid = np.isfinite(gt) & np.isfinite(pred)
    gt_positive = valid & (gt > gt_threshold)
    gt_zero = valid & (gt <= gt_threshold)
    pred_positive = valid & (pred > pred_threshold)
    pred_zero = valid & (pred <= pred_threshold)

    tp = int(np.count_nonzero(gt_positive & pred_positive))
    fn = int(np.count_nonzero(gt_positive & pred_zero))
    fp = int(np.count_nonzero(gt_zero & pred_positive))
    tn = int(np.count_nonzero(gt_zero & pred_zero))

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    false_positive_rate = safe_divide(fp, fp + tn)
    specificity = safe_divide(tn, tn + fp)
    f1 = safe_f1(precision, recall)

    gt_zero_pred_values = pred[gt_zero]
    if gt_zero_pred_values.size == 0:
        false_positive_mean_intensity = np.nan
        gt_zero_prediction_sum = 0.0
        background_absolute_error_sum = 0.0
    else:
        background_mean_prediction = float(np.mean(gt_zero_pred_values))
        gt_zero_prediction_sum = float(np.sum(gt_zero_pred_values))
        background_abs_errors = np.abs(gt_zero_pred_values - gt[gt_zero])
        background_mae = float(np.mean(background_abs_errors))
        background_absolute_error_sum = float(np.sum(background_abs_errors))
    if gt_zero_pred_values.size == 0:
        background_mean_prediction = np.nan
        background_mae = np.nan

    false_positive_values = pred[gt_zero & pred_positive]
    false_positive_mean_intensity = (
        float(np.mean(false_positive_values))
        if false_positive_values.size
        else np.nan
    )

    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        total_prediction_sum = 0.0
    else:
        total_prediction_sum = float(np.sum(pred[valid]))

    if compute_rank_metrics and valid_count > 0:
        labels = gt[valid] > gt_threshold
        scores = pred[valid]
        auprc = safe_auprc(labels, scores)
        auroc = safe_auroc(labels, scores)
    else:
        auprc = np.nan
        auroc = np.nan

    return {
        "detection_n_positions": valid_count,
        "gt_positive_pixels_detection": int(np.count_nonzero(gt_positive)),
        "gt_zero_pixels_detection": int(np.count_nonzero(gt_zero)),
        "pred_positive_pixels_detection": int(np.count_nonzero(pred_positive)),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": false_positive_rate,
        "specificity": specificity,
        "background_mean_prediction": background_mean_prediction,
        "background_mae": background_mae,
        "false_positive_mean_intensity": false_positive_mean_intensity,
        "background_sum_ratio": safe_divide(
            gt_zero_prediction_sum,
            total_prediction_sum,
        ),
        "background_leakage_ratio": safe_divide(
            gt_zero_prediction_sum, total_prediction_sum),
        "gt_zero_prediction_sum": gt_zero_prediction_sum,
        "background_absolute_error_sum": background_absolute_error_sum,
        "total_prediction_sum": total_prediction_sum,
        "auprc": auprc,
        "auroc": auroc,
    }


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


def resolve_prediction_path(pred_dir, gene, missing):
    pred_dir = Path(pred_dir)
    pred_path = pred_dir / f"{gene}.pickle"
    if pred_path.exists():
        return pred_path
    pred_path = prediction_pickle_casefold_index(str(pred_dir)).get(
        f"{gene}.pickle".casefold()
    )
    if pred_path is not None:
        return pred_path
    if missing == "skip":
        return None
    raise FileNotFoundError(
        f"Missing prediction pickle for gene {gene}, method directory {pred_dir}: {pred_path}"
    )


def calibrate_auto_pred_thresholds(
    methods,
    gene_names,
    gt_dir,
    gt_threshold,
    missing,
    n_bins,
    min_threshold=None,
    max_threshold=None,
    gt_total=None,
    gt_transform=GT_TRANSFORM_NONE,
    gt_transform_target_sum=GT_TRANSFORM_TARGET_SUM_DEFAULT,
    support_mask=None,
):
    """Choose per-method thresholds matching the GT detection rate.

    The calculation is streaming and approximate: first pass collects valid
    pixel counts and prediction ranges, second pass builds a histogram over all
    finite prediction values for each method. The selected threshold minimizes
    the absolute difference between predicted positive rate and GT positive
    rate on the same valid pixels.
    """

    if n_bins < 2:
        raise ValueError("--auto_pred_threshold_bins must be at least 2.")

    stats = {
        method_name: {
            "valid_pixels": 0,
            "gt_positive_pixels": 0,
            "pred_min": np.inf,
            "pred_max": -np.inf,
        }
        for method_name, _ in methods
    }

    for gene in gene_names:
        gt_path = gt_dir / f"{gene}.pickle"
        if not gt_path.exists():
            if missing == "skip":
                continue
            raise FileNotFoundError(f"Missing GT pickle for gene {gene}: {gt_path}")
        gt = transform_gt_array(
            load_pickle_array(gt_path),
            gt_total,
            gt_transform,
            gt_transform_target_sum,
        )
        gt = apply_support_mask(gt, support_mask)
        for method_name, pred_dir in methods:
            pred_path = resolve_prediction_path(pred_dir, gene, missing)
            if pred_path is None:
                continue
            pred = load_pickle_array(pred_path)
            pred = apply_support_mask(pred, support_mask)
            if gt.shape != pred.shape:
                raise ValueError(
                    f"Shape mismatch for threshold calibration, gene {gene}, "
                    f"method {method_name}: gt {gt.shape}, prediction {pred.shape}"
                )
            valid = np.isfinite(gt) & np.isfinite(pred)
            pred_values = pred[valid]
            if pred_values.size == 0:
                continue
            stats[method_name]["valid_pixels"] += int(pred_values.size)
            stats[method_name]["gt_positive_pixels"] += int(
                np.count_nonzero(gt[valid] > gt_threshold)
            )
            stats[method_name]["pred_min"] = min(
                stats[method_name]["pred_min"], float(np.min(pred_values))
            )
            stats[method_name]["pred_max"] = max(
                stats[method_name]["pred_max"], float(np.max(pred_values))
            )

    histograms = {}
    edges_by_method = {}
    above_max_by_method = {}
    for method_name, stat in stats.items():
        if stat["valid_pixels"] == 0:
            raise ValueError(
                f"No valid pixels available for automatic threshold calibration: {method_name}"
            )
        low = stat["pred_min"] if min_threshold is None else float(min_threshold)
        high = stat["pred_max"] if max_threshold is None else float(max_threshold)
        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError(f"Non-finite prediction range for method {method_name}.")
        if high <= low:
            high = np.nextafter(low, np.inf)
        histograms[method_name] = np.zeros(int(n_bins), dtype=np.int64)
        edges_by_method[method_name] = np.linspace(low, high, int(n_bins) + 1)
        above_max_by_method[method_name] = 0

    for gene in gene_names:
        gt_path = gt_dir / f"{gene}.pickle"
        if not gt_path.exists():
            if missing == "skip":
                continue
            raise FileNotFoundError(f"Missing GT pickle for gene {gene}: {gt_path}")
        gt = transform_gt_array(
            load_pickle_array(gt_path),
            gt_total,
            gt_transform,
            gt_transform_target_sum,
        )
        gt = apply_support_mask(gt, support_mask)
        for method_name, pred_dir in methods:
            pred_path = resolve_prediction_path(pred_dir, gene, missing)
            if pred_path is None:
                continue
            pred = load_pickle_array(pred_path)
            pred = apply_support_mask(pred, support_mask)
            valid = np.isfinite(gt) & np.isfinite(pred)
            pred_values = pred[valid]
            if pred_values.size == 0:
                continue
            edges = edges_by_method[method_name]
            above_max_by_method[method_name] += int(np.count_nonzero(pred_values > edges[-1]))
            in_range = pred_values[
                (pred_values >= edges[0]) & (pred_values <= edges[-1])
            ]
            if in_range.size:
                histograms[method_name] += np.histogram(in_range, bins=edges)[0]

    thresholds = {}
    for method_name, stat in stats.items():
        edges = edges_by_method[method_name]
        hist = histograms[method_name]
        target_count = stat["gt_positive_pixels"]
        valid_pixels = stat["valid_pixels"]
        counts_above_edges = np.empty(edges.size, dtype=np.int64)
        counts_above_edges[:-1] = above_max_by_method[method_name] + np.r_[hist[::-1].cumsum()[::-1]]
        counts_above_edges[-1] = above_max_by_method[method_name]
        best_index = int(np.argmin(np.abs(counts_above_edges - target_count)))
        threshold = float(edges[best_index])
        matched_count = int(counts_above_edges[best_index])
        thresholds[method_name] = threshold
        print(
            f"[auto pred_threshold] {method_name}: threshold={threshold:.8g}, "
            f"target_rate={safe_divide(target_count, valid_pixels):.6g}, "
            f"matched_pred_rate={safe_divide(matched_count, valid_pixels):.6g}, "
            f"valid_pixels={valid_pixels}"
        )

    return thresholds


def nanmean(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.mean(values))


def nanmedian(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.median(values))


def safe_quantile(values, quantile):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.quantile(values, quantile))


def expression_value_stats(values, prefix, support_mask=None):
    values = np.asarray(values, dtype=np.float64)
    if support_mask is not None:
        if values.shape != support_mask.shape:
            raise ValueError(
                f"Support mask shape mismatch for expression stats: "
                f"values {values.shape}, mask {support_mask.shape}"
            )
        values = values[support_mask]
    stats = {
        f"{prefix}_{column}": np.nan for column in EXPRESSION_STAT_BASE_COLUMNS
    }

    total_pixels = int(values.size)
    finite = np.isfinite(values)
    finite_values = values[finite]
    finite_pixels = int(finite_values.size)
    nan_pixels = total_pixels - finite_pixels

    stats[f"{prefix}_total_pixels"] = total_pixels
    stats[f"{prefix}_finite_pixels"] = finite_pixels
    stats[f"{prefix}_nan_pixels"] = nan_pixels
    stats[f"{prefix}_nan_fraction"] = safe_divide(nan_pixels, total_pixels)

    if finite_pixels == 0:
        stats[f"{prefix}_zero_pixels"] = 0
        stats[f"{prefix}_nonzero_pixels"] = 0
        stats[f"{prefix}_positive_pixels"] = 0
        stats[f"{prefix}_negative_pixels"] = 0
        return stats

    zero_pixels = int(np.count_nonzero(finite_values == 0.0))
    nonzero_values = finite_values[finite_values != 0.0]
    nonzero_pixels = int(nonzero_values.size)
    positive_pixels = int(np.count_nonzero(finite_values > 0.0))
    negative_pixels = int(np.count_nonzero(finite_values < 0.0))

    stats.update(
        {
            f"{prefix}_zero_pixels": zero_pixels,
            f"{prefix}_zero_fraction": safe_divide(zero_pixels, finite_pixels),
            f"{prefix}_nonzero_pixels": nonzero_pixels,
            f"{prefix}_nonzero_fraction": safe_divide(nonzero_pixels, finite_pixels),
            f"{prefix}_positive_pixels": positive_pixels,
            f"{prefix}_positive_fraction": safe_divide(positive_pixels, finite_pixels),
            f"{prefix}_negative_pixels": negative_pixels,
            f"{prefix}_negative_fraction": safe_divide(negative_pixels, finite_pixels),
            f"{prefix}_mean": float(np.mean(finite_values)),
            f"{prefix}_std": float(np.std(finite_values)),
            f"{prefix}_min": float(np.min(finite_values)),
            f"{prefix}_max": float(np.max(finite_values)),
        }
    )
    quantile_values = np.quantile(
        finite_values,
        [quantile for _, quantile in VALUE_DISTRIBUTION_QUANTILES],
    )
    for (name, _), value in zip(VALUE_DISTRIBUTION_QUANTILES, quantile_values):
        stats[f"{prefix}_{name}"] = float(value)

    if nonzero_pixels > 0:
        stats[f"{prefix}_nonzero_mean"] = float(np.mean(nonzero_values))
        stats[f"{prefix}_nonzero_max"] = float(np.max(nonzero_values))
        nonzero_quantile_values = np.quantile(
            nonzero_values,
            [quantile for _, quantile in NONZERO_DISTRIBUTION_QUANTILES],
        )
        for (name, _), value in zip(
            NONZERO_DISTRIBUTION_QUANTILES,
            nonzero_quantile_values,
        ):
            stats[f"{prefix}_{name}"] = float(value)

    return stats


def add_expression_summary(out, group_rows, prefix):
    total_pixels = sum(row[f"{prefix}_total_pixels"] for row in group_rows)
    finite_pixels = sum(row[f"{prefix}_finite_pixels"] for row in group_rows)
    nan_pixels = sum(row[f"{prefix}_nan_pixels"] for row in group_rows)
    zero_pixels = sum(row[f"{prefix}_zero_pixels"] for row in group_rows)
    nonzero_pixels = sum(row[f"{prefix}_nonzero_pixels"] for row in group_rows)
    positive_pixels = sum(row[f"{prefix}_positive_pixels"] for row in group_rows)
    negative_pixels = sum(row[f"{prefix}_negative_pixels"] for row in group_rows)

    out.update(
        {
            f"{prefix}_total_pixels": total_pixels,
            f"{prefix}_finite_pixels": finite_pixels,
            f"{prefix}_nan_pixels": nan_pixels,
            f"{prefix}_zero_pixels": zero_pixels,
            f"{prefix}_nonzero_pixels": nonzero_pixels,
            f"{prefix}_positive_pixels": positive_pixels,
            f"{prefix}_negative_pixels": negative_pixels,
            f"{prefix}_micro_nan_fraction": safe_divide(nan_pixels, total_pixels),
            f"{prefix}_micro_zero_fraction": safe_divide(zero_pixels, finite_pixels),
            f"{prefix}_micro_nonzero_fraction": safe_divide(nonzero_pixels, finite_pixels),
            f"{prefix}_micro_positive_fraction": safe_divide(positive_pixels, finite_pixels),
            f"{prefix}_micro_negative_fraction": safe_divide(negative_pixels, finite_pixels),
        }
    )

    for source_column, output_suffix in [
        ("zero_fraction", "gene_zero_fraction"),
        ("positive_fraction", "gene_positive_fraction"),
        ("mean", "gene_mean"),
        ("q50", "gene_q50"),
        ("q95", "gene_q95"),
        ("nonzero_mean", "gene_nonzero_mean"),
        ("nonzero_q50", "gene_nonzero_q50"),
        ("nonzero_q95", "gene_nonzero_q95"),
        ("max", "gene_max"),
    ]:
        values = [row[f"{prefix}_{source_column}"] for row in group_rows]
        out[f"{prefix}_mean_{output_suffix}"] = nanmean(values)
        out[f"{prefix}_median_{output_suffix}"] = nanmedian(values)


# 4. Expression-bin / detection-rate-bin helpers.
def gene_gt_metadata(
    dataset,
    gene,
    gt,
    gt_threshold,
    gt_expression_stats=None,
    support_mask=None,
):
    if gt_expression_stats is None:
        gt_expression_stats = expression_value_stats(
            gt,
            "gt_expr",
            support_mask=support_mask,
        )
    gt = apply_support_mask(gt, support_mask)
    finite = np.isfinite(gt)
    finite_gt_pixels = int(np.count_nonzero(finite))
    if finite_gt_pixels == 0:
        mean_expression = np.nan
        gt_positive_pixels = 0
        detection_rate = np.nan
    else:
        finite_gt = gt[finite]
        mean_expression = float(np.mean(finite_gt))
        gt_positive_pixels = int(np.count_nonzero(finite_gt > gt_threshold))
        detection_rate = safe_divide(gt_positive_pixels, finite_gt_pixels)

    row = {
        "dataset": dataset,
        "gene": gene,
        "gt_threshold": gt_threshold,
        "finite_gt_pixels": finite_gt_pixels,
        "gt_positive_pixels": gt_positive_pixels,
        "mean_expression": mean_expression,
        "detection_rate": detection_rate,
    }
    row.update(gt_expression_stats)
    return row


def assign_rank_bins(rows, value_key, rank_key, percentile_key, bin_key, label_key):
    finite_indices = [
        index
        for index, row in enumerate(rows)
        if np.isfinite(float(row.get(value_key, np.nan)))
    ]
    finite_indices = sorted(
        finite_indices,
        key=lambda index: (float(rows[index][value_key]), rows[index]["gene"]),
    )
    n_finite = len(finite_indices)
    for row in rows:
        row[rank_key] = np.nan
        row[percentile_key] = np.nan
        row[bin_key] = np.nan
        row[label_key] = ""

    if n_finite == 0:
        return

    for rank, index in enumerate(finite_indices, start=1):
        bin_index = min(int((rank - 1) * 5 / n_finite) + 1, 5)
        rows[index][rank_key] = rank
        rows[index][percentile_key] = float((rank - 0.5) / n_finite)
        rows[index][bin_key] = bin_index
        rows[index][label_key] = BIN_LABELS[bin_index]


def build_gene_bin_metadata(gene_stats):
    rows = [dict(row) for row in gene_stats]
    assign_rank_bins(
        rows,
        value_key="mean_expression",
        rank_key="expression_rank",
        percentile_key="expression_percentile",
        bin_key="expression_bin",
        label_key="expression_bin_label",
    )
    assign_rank_bins(
        rows,
        value_key="detection_rate",
        rank_key="detection_rate_rank",
        percentile_key="detection_rate_percentile",
        bin_key="detection_rate_bin",
        label_key="detection_rate_bin_label",
    )
    return rows


def bin_summary(rows, gene_metadata, bin_type, bin_key):
    groups = {}
    for row in rows:
        metadata = gene_metadata.get((row["dataset"], row["gene"]))
        if metadata is None:
            continue
        bin_value = metadata.get(bin_key, np.nan)
        if not np.isfinite(float(bin_value)):
            continue
        key = (
            row["dataset"],
            row["method"],
            row["masked_style"],
            int(bin_value),
        )
        groups.setdefault(key, []).append(row)

    summary_rows = []
    for (dataset, method, masked_style, bin_index), group_rows in sorted(groups.items()):
        genes = sorted({row["gene"] for row in group_rows})
        metadata_rows = [gene_metadata[(dataset, gene)] for gene in genes]
        out = {
            "dataset": dataset,
            "method": method,
            "masked_style": masked_style,
            "bin_type": bin_type,
            "bin": bin_index,
            "bin_label": BIN_LABELS[bin_index],
            "gene_number": len(genes),
            "mean_detection_rate": nanmean(
                [row["detection_rate"] for row in metadata_rows]
            ),
        }
        for source_key, output_key in BIN_METRICS:
            values = [row[source_key] for row in group_rows]
            valid = [value for value in values if np.isfinite(value)]
            out[f"valid_{output_key}_genes"] = len(valid)
            out[f"mean_{output_key}"] = nanmean(values)
            out[f"median_{output_key}"] = nanmedian(values)
        summary_rows.append(out)
    return summary_rows


# Cross-task summary helpers.
def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["dataset"], row["method"])
        groups.setdefault(key, []).append(row)

    summary_rows = []
    summary_modes = (*RECONSTRUCTION_STYLES[:-1], "observed_zero", "unmasked")
    for (dataset, method), group_rows in sorted(groups.items()):
        for mode in summary_modes:
            out = {
                "dataset": dataset,
                "method": method,
                "masked_style": "all",
                "mode": mode,
                "n_genes": len(group_rows),
            }
            for prefix in EXPRESSION_STAT_PREFIXES:
                add_expression_summary(out, group_rows, prefix)
            for metric in RECONSTRUCTION_METRICS:
                if mode == "observed_zero" and metric not in ("rmse", "mae"):
                    vals = [np.nan] * len(group_rows)
                else:
                    key = f"{mode}_{metric}"
                    vals = [row[key] for row in group_rows]
                valid = [value for value in vals if np.isfinite(value)]
                out[f"valid_{metric}_genes"] = len(valid)
                out[f"mean_{metric}"] = nanmean(vals)
                out[f"median_{metric}"] = nanmedian(vals)
            tp = sum(row["tp"] for row in group_rows)
            fn = sum(row["fn"] for row in group_rows)
            fp = sum(row["fp"] for row in group_rows)
            tn = sum(row["tn"] for row in group_rows)
            precision = safe_divide(tp, tp + fp)
            recall = safe_divide(tp, tp + fn)
            false_positive_rate = safe_divide(fp, fp + tn)
            specificity = safe_divide(tn, tn + fp)
            f1 = safe_f1(precision, recall)
            gt_zero_prediction_sum = sum(
                row["gt_zero_prediction_sum"] for row in group_rows
            )
            background_absolute_error_sum = sum(
                row["background_absolute_error_sum"] for row in group_rows
            )
            total_prediction_sum = sum(
                row["total_prediction_sum"] for row in group_rows
            )
            gt_zero_pixels = sum(
                row["gt_zero_pixels_detection"] for row in group_rows
            )
            out.update(
                {
                    "tp": tp,
                    "fn": fn,
                    "fp": fp,
                    "tn": tn,
                    "micro_precision": precision,
                    "micro_recall": recall,
                    "micro_f1": f1,
                    "micro_false_positive_rate": false_positive_rate,
                    "micro_specificity": specificity,
                    "micro_false_positive_mean_intensity": safe_divide(
                        gt_zero_prediction_sum,
                        gt_zero_pixels,
                    ),
                    "micro_background_mean_prediction": safe_divide(
                        gt_zero_prediction_sum,
                        gt_zero_pixels,
                    ),
                    "micro_background_mae": safe_divide(
                        background_absolute_error_sum,
                        gt_zero_pixels,
                    ),
                    "micro_background_leakage_ratio": safe_divide(
                        gt_zero_prediction_sum,
                        total_prediction_sum,
                    ),
                }
            )
            for metric in (
                "precision",
                "recall",
                "f1",
                "false_positive_rate",
                "specificity",
                "false_positive_mean_intensity",
                "background_mean_prediction",
                "background_mae",
                "background_sum_ratio",
                "background_leakage_ratio",
                "auprc",
                "auroc",
            ):
                vals = [row[metric] for row in group_rows]
                valid = [value for value in vals if np.isfinite(value)]
                out[f"valid_{metric}_genes"] = len(valid)
                out[f"mean_{metric}"] = nanmean(vals)
                out[f"median_{metric}"] = nanmedian(vals)
            summary_rows.append(out)
    return summary_rows


def evaluate_gene_task(task):
    gene = task["gene"]
    dataset = task["dataset"]
    gt_dir = task["gt_dir"]
    methods = task["methods"]
    pred_thresholds = task["pred_thresholds"]
    positive_threshold = task["positive_threshold"]
    gt_threshold = task["gt_threshold"]
    mask_mode = task["mask_mode"]
    normalization = task["normalization"]
    masked_style = task["masked_style"]
    missing = task["missing"]
    compute_ssim = task["compute_ssim"]
    compute_rank_metrics = task["compute_rank_metrics"]
    need_gene_stats = task["need_gene_stats"]
    gt_total = task["gt_total"]
    gt_transform = task["gt_transform"]
    gt_transform_target_sum = task["gt_transform_target_sum"]
    support_mask = task["support_mask"]

    gt_path = gt_dir / f"{gene}.pickle"
    if not gt_path.exists():
        if missing == "skip":
            return gene, [], None
        raise FileNotFoundError(f"Missing GT pickle for gene {gene}: {gt_path}")

    gt = transform_gt_array(
        load_pickle_array(gt_path),
        gt_total,
        gt_transform,
        gt_transform_target_sum,
    )
    gt_expression_stats = expression_value_stats(
        gt,
        "gt_expr",
        support_mask=support_mask,
    )
    gt_eval = apply_support_mask(gt, support_mask)
    positive_mask = np.isfinite(gt_eval) & (gt_eval > positive_threshold)
    positive_pixels = int(positive_mask.sum())
    finite_gt_pixels = int(np.isfinite(gt_eval).sum())

    gene_stat = None
    if need_gene_stats:
        gene_stat = gene_gt_metadata(
            dataset,
            gene,
            gt,
            gt_threshold,
            gt_expression_stats=gt_expression_stats,
            support_mask=support_mask,
        )

    rows = []
    for method_name, pred_dir in methods:
        pred_path = resolve_prediction_path(pred_dir, gene, missing)
        if pred_path is None:
            continue

        pred = load_pickle_array(pred_path)
        pred_threshold = pred_thresholds[method_name]
        pred_expression_stats = expression_value_stats(
            pred,
            "pred_expr",
            support_mask=support_mask,
        )
        metrics = evaluate_gene(
            gt=gt,
            pred=pred,
            positive_mask=positive_mask,
            support_mask=support_mask,
            mask_mode=mask_mode,
            normalization=normalization,
            masked_style=masked_style,
            compute_ssim=compute_ssim,
        )
        detection = evaluate_detection(
            gt=gt,
            pred=pred,
            gt_threshold=gt_threshold,
            pred_threshold=pred_threshold,
            support_mask=support_mask,
            compute_rank_metrics=compute_rank_metrics,
        )
        row = {
            "dataset": dataset,
            "method": method_name,
            "gene": gene,
            "masked_style": "all",
            "positive_threshold": positive_threshold,
            "gt_threshold": gt_threshold,
            "pred_threshold": pred_threshold,
            "normalization": normalization,
            "gt_transform": gt_transform,
            "gt_transform_target_sum": gt_transform_target_sum,
            "positive_pixels": positive_pixels,
            "finite_gt_pixels": finite_gt_pixels,
        }
        row.update(gt_expression_stats)
        row.update(pred_expression_stats)
        row.update(metrics)
        row.update(detection)
        rows.append(row)

    return gene, rows, gene_stat


def iter_gene_task_results(tasks, jobs):
    if jobs == 1:
        for task in tasks:
            yield evaluate_gene_task(task)
        return

    chunksize = max(1, len(tasks) // (jobs * 4))
    with mp.Pool(processes=jobs) as pool:
        yield from pool.imap(evaluate_gene_task, tasks, chunksize=chunksize)


def collect_gene_task_results(tasks, jobs, progress_template=None):
    rows = []
    gene_stats = []
    for index, (gene, gene_rows, gene_stat) in enumerate(
        iter_gene_task_results(tasks, jobs),
        start=1,
    ):
        if progress_template is not None:
            print(
                progress_template.format(
                    index=index,
                    total=len(tasks),
                    gene=gene,
                )
            )
        rows.extend(gene_rows)
        if gene_stat is not None:
            gene_stats.append(gene_stat)
    return rows, gene_stats


def fast_metric_tasks(tasks):
    fast_tasks = []
    for task in tasks:
        fast_task = task.copy()
        fast_task["compute_ssim"] = False
        fast_task["compute_rank_metrics"] = False
        fast_task["need_gene_stats"] = False
        fast_tasks.append(fast_task)
    return fast_tasks


def print_fast_reconstruction_summary(summary_rows):
    print(
        "Fast reconstruction metrics completed "
        "(PCC/cosine/RMSE/MAE; SSIM and rank metrics pending):"
    )
    for row in summary_rows:
        metric_parts = [
            f"valid {metric} genes "
            f"{row[f'valid_{metric}_genes']}/{row['n_genes']}, "
            f"mean {metric.upper() if metric != 'cosine' else 'cosine'} "
            f"{format_value(row[f'mean_{metric}'])}"
            for metric in FAST_RECONSTRUCTION_METRICS
        ]
        print(
            f"{row['dataset']} {row['method']} {row['mode']}: "
            + ", ".join(metric_parts)
        )


def read_spot_matrix_tsv(filename):
    with open(filename, "r", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        if len(header) < 2:
            raise ValueError(f"Spot matrix TSV has no gene columns: {filename}")
        genes = header[1:]
        spot_names = []
        rows = []
        for row in reader:
            if not row:
                continue
            spot_names.append(row[0])
            rows.append([
                float(value) if value not in ("", "NaN", "nan") else np.nan
                for value in row[1:]
            ])
    return spot_names, genes, np.asarray(rows, dtype=np.float64)


def transform_spot_gt_matrix(gt, mode, target_sum):
    if mode == GT_TRANSFORM_NONE:
        return gt
    if mode != GT_TRANSFORM_NORMALIZE_TOTAL_LOG1P:
        raise ValueError(f"Unsupported GT transform mode: {mode}")
    totals = np.nansum(gt, axis=1, keepdims=True)
    transformed = np.zeros_like(gt, dtype=np.float64)
    valid_rows = (np.isfinite(totals) & (totals > 0))[:, 0]
    finite = np.isfinite(gt)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = gt * (float(target_sum) / totals)
    transformed[finite & valid_rows[:, None]] = np.log1p(
        scaled[finite & valid_rows[:, None]]
    )
    transformed[finite & ~valid_rows[:, None]] = 0.0
    transformed[~finite] = np.nan
    return transformed


def resolve_spot_prediction_path(pred_dir):
    candidates = [
        pred_dir / "predictions.npz",
        pred_dir.parent / "predictions.npz",
        pred_dir / "cnts_completion_2D.tsv",
        pred_dir.parent / "cnts_completion_2D.tsv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_spot_prediction_matrix(pred_path):
    if pred_path.suffix == ".npz":
        with np.load(pred_path, allow_pickle=True) as data:
            if "pred_expr" not in data or "genes" not in data:
                raise ValueError(
                    f"{pred_path} must contain pred_expr and genes arrays."
                )
            pred_matrix = np.asarray(data["pred_expr"], dtype=np.float64)
            pred_genes = [str(gene) for gene in data["genes"]]
        return pred_genes, pred_matrix
    if pred_path.suffix == ".tsv":
        _, pred_genes, pred_matrix = read_spot_matrix_tsv(pred_path)
        return pred_genes, pred_matrix
    raise ValueError(f"Unsupported spot prediction file: {pred_path}")


def align_matrix_columns(matrix, source_genes, target_genes, label):
    index = {gene: i for i, gene in enumerate(source_genes)}
    missing = [gene for gene in target_genes if gene not in index]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{label} is missing {len(missing)} requested genes; "
            f"first missing genes: {preview}"
        )
    return matrix[:, [index[gene] for gene in target_genes]]


def spot_level_metrics(gt, pred):
    values = {metric: [] for metric in SPOT_LEVEL_METRICS}
    n_positions = []
    for row_index in range(gt.shape[0]):
        gt_values, pred_values, n_valid = finite_region(
            gt[row_index],
            pred[row_index],
            region_mask=None,
        )
        n_positions.append(n_valid)
        values["pcc"].append(safe_pcc(gt_values, pred_values))
        values["cosine"].append(safe_cosine(gt_values, pred_values))
        values["rmse"].append(safe_rmse(gt_values, pred_values))
        values["mae"].append(safe_mae(gt_values, pred_values))

    row = {
        "n_spots": gt.shape[0],
        "n_genes": gt.shape[1],
        "mean_valid_genes_per_spot": nanmean(n_positions),
    }
    for metric in SPOT_LEVEL_METRICS:
        metric_values = values[metric]
        valid = [value for value in metric_values if np.isfinite(value)]
        row[f"valid_{metric}_spots"] = len(valid)
        row[f"mean_{metric}"] = nanmean(metric_values)
        row[f"median_{metric}"] = nanmedian(metric_values)
    return row


def compute_spot_level_summary(
        prefix, dataset, methods, gene_names, normalization,
        gt_transform, gt_transform_target_sum):
    cnts_path = prefix / "cnts.tsv"
    if not cnts_path.exists():
        print(f"Skipping spot-level metrics: GT spot matrix not found: {cnts_path}")
        return []

    _, gt_genes, gt_matrix = read_spot_matrix_tsv(cnts_path)
    gt_gene_set = set(gt_genes)
    target_genes = [gene for gene in gene_names if gene in gt_gene_set]
    if not target_genes:
        print("Skipping spot-level metrics: no requested genes overlap cnts.tsv.")
        return []
    if len(target_genes) != len(gene_names):
        print(
            "Spot-level metrics using "
            f"{len(target_genes)}/{len(gene_names)} genes present in cnts.tsv."
        )
    gt_matrix = align_matrix_columns(gt_matrix, gt_genes, target_genes, "cnts.tsv")
    gt_matrix = transform_spot_gt_matrix(
        gt_matrix,
        gt_transform,
        gt_transform_target_sum,
    )

    rows = []
    for method_name, pred_dir in methods:
        pred_path = resolve_spot_prediction_path(pred_dir)
        if pred_path is None:
            print(
                f"Skipping spot-level metrics for {method_name}: "
                "predictions.npz or cnts_completion_2D.tsv not found next "
                f"to {pred_dir}."
            )
            continue

        pred_genes, pred_matrix = load_spot_prediction_matrix(pred_path)
        if pred_matrix.shape[0] != gt_matrix.shape[0]:
            raise ValueError(
                f"Spot count mismatch for {method_name}: "
                f"GT has {gt_matrix.shape[0]} spots, "
                f"{pred_path} has {pred_matrix.shape[0]} spots."
            )

        pred_matrix = align_matrix_columns(
            pred_matrix,
            pred_genes,
            target_genes,
            str(pred_path),
        )
        gt_norm, pred_norm = prepare_spot_arrays_for_metrics(
            gt_matrix,
            pred_matrix,
            normalization,
        )
        row = {
            "dataset": dataset,
            "method": method_name,
            "normalization": normalization,
            "gt_transform": gt_transform,
            "gt_transform_target_sum": gt_transform_target_sum,
            "prediction_path": pred_path,
        }
        row.update(spot_level_metrics(gt_norm, pred_norm))
        rows.append(row)
    return rows


def print_spot_level_summary(rows):
    if not rows:
        print(
            "Spot-level metrics: no methods with predictions.npz or "
            "cnts_completion_2D.tsv were evaluated."
        )
        return
    print("Spot-level metrics completed (per spot across genes):")
    for row in rows:
        metric_parts = [
            f"valid {metric} spots "
            f"{row[f'valid_{metric}_spots']}/{row['n_spots']}, "
            f"mean {metric.upper() if metric != 'cosine' else 'cosine'} "
            f"{format_value(row[f'mean_{metric}'])}"
            for metric in SPOT_LEVEL_METRICS
        ]
        print(
            f"{row['dataset']} {row['method']}: "
            f"genes {row['n_genes']}, "
            + ", ".join(metric_parts)
        )


# Output serialization helpers.
def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        return repr(value)
    if isinstance(value, np.floating):
        value = float(value)
        if math.isnan(value):
            return "NaN"
        return repr(value)
    return str(value)


def write_delimited(rows, filename, fieldnames, delimiter):
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter=delimiter,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_value(row.get(key)) for key in fieldnames})


def write_tsv(rows, filename, fieldnames):
    write_delimited(rows, filename, fieldnames, delimiter="\t")


def write_csv(rows, filename, fieldnames):
    write_delimited(rows, filename, fieldnames, delimiter=",")


def plot_expression_bin_positive_only_pcc(expression_summary_rows, output):
    if not expression_summary_rows:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Skipping expression-bin positive-only PCC figure: matplotlib not available.")
        return None

    methods = []
    for row in expression_summary_rows:
        method = row.get("method")
        if method and method not in methods:
            methods.append(method)
    if not methods:
        return None

    cmap = plt.get_cmap("tab10")
    colors = {method: cmap(index % 10) for index, method in enumerate(methods)}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    plotted = False
    for method in methods:
        method_rows = [
            row
            for row in expression_summary_rows
            if row.get("method") == method
            and np.isfinite(float(row.get("mean_positive_only_pcc", np.nan)))
        ]
        method_rows = sorted(method_rows, key=lambda row: int(row["bin"]))
        if not method_rows:
            continue
        ax.plot(
            [int(row["bin"]) for row in method_rows],
            [float(row["mean_positive_only_pcc"]) for row in method_rows],
            marker="o",
            label=method,
            color=colors[method],
        )
        plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.set_title("Expression-bin positive-only PCC")
    ax.set_xlabel("Expression bin")
    ax.set_ylabel("Mean positive-only PCC")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_expression_bin_positive_only_pcc_boxplot(rows, gene_metadata, output):
    if not rows or not gene_metadata:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print(
            "Skipping expression-bin positive-only PCC boxplot: "
            "matplotlib not available."
        )
        return None

    methods = []
    values_by_method_bin = {}
    for row in rows:
        value = row.get("positive_only_pcc", np.nan)
        if not np.isfinite(float(value)):
            continue
        metadata = gene_metadata.get((row["dataset"], row["gene"]))
        if metadata is None:
            continue
        bin_value = metadata.get("expression_bin", np.nan)
        if not np.isfinite(float(bin_value)):
            continue
        method = row.get("method")
        if method not in methods:
            methods.append(method)
        key = (method, int(bin_value))
        values_by_method_bin.setdefault(key, []).append(float(value))

    if not values_by_method_bin:
        return None

    cmap = plt.get_cmap("tab10")
    colors = {method: cmap(index % 10) for index, method in enumerate(methods)}
    n_methods = max(1, len(methods))
    width = min(0.16, 0.72 / n_methods)
    offsets = (
        np.arange(n_methods, dtype=np.float64) - (n_methods - 1) / 2.0
    ) * (width * 1.25)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    plotted = False
    for method_index, method in enumerate(methods):
        data = []
        positions = []
        for bin_index in range(1, 6):
            values = values_by_method_bin.get((method, bin_index), [])
            if values:
                data.append(values)
                positions.append(bin_index + offsets[method_index])
        if not data:
            continue
        boxes = ax.boxplot(
            data,
            positions=positions,
            widths=width,
            patch_artist=True,
            showfliers=False,
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(colors[method])
            patch.set_alpha(0.45)
            patch.set_edgecolor(colors[method])
        for median in boxes["medians"]:
            median.set_color("black")
            median.set_linewidth(1.1)
        for whisker in boxes["whiskers"]:
            whisker.set_color(colors[method])
        for cap in boxes["caps"]:
            cap.set_color(colors[method])
        plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.set_title("Expression-bin positive-only PCC distribution")
    ax.set_xlabel("Expression bin")
    ax.set_ylabel("Per-gene positive-only PCC")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(axis="y", alpha=0.25)
    handles = [
        Patch(facecolor=colors[method], edgecolor=colors[method], alpha=0.45, label=method)
        for method in methods
    ]
    ax.legend(handles=handles, frameon=False, loc="best")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


# Command-line interface and pipeline entry point.
class TeeWriter:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


class EvaluationLogger:
    def __init__(self, log_output, enabled=True):
        self.log_output = log_output
        self.enabled = enabled
        self.handle = None
        self.old_stdout = None
        self.old_stderr = None

    def __enter__(self):
        if not self.enabled:
            return self
        self.log_output.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.log_output, "a", buffering=1)
        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr
        sys.stdout = TeeWriter(self.old_stdout, self.handle)
        sys.stderr = TeeWriter(self.old_stderr, self.handle)
        print(f"[evaluation start] {datetime.now().isoformat(timespec='seconds')}")
        print(f"[evaluation log] {self.log_output}")
        print(" ".join(sys.argv))
        return self

    def __exit__(self, exc_type, exc, traceback):
        if not self.enabled:
            return False
        if exc_type is None:
            print(f"[evaluation done] {datetime.now().isoformat(timespec='seconds')}")
        else:
            print(f"[evaluation failed] {datetime.now().isoformat(timespec='seconds')}")
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = self.old_stdout
        sys.stderr = self.old_stderr
        self.handle.close()
        return False


def get_args():
    parser = argparse.ArgumentParser(
        description="Evaluate masked and unmasked metrics for per-gene pickle predictions."
    )
    parser.add_argument(
        "--prefix",
        type=Path,
        required=True,
        help="SpaSuper dataset directory containing gene-names.txt and mask-small.png.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name written to outputs. Default: basename of --prefix.",
    )
    parser.add_argument(
        "--gt_dir",
        type=Path,
        required=True,
        help="Ground-truth directory containing one pickle file per gene.",
    )
    parser.add_argument(
        "--gene_names",
        type=Path,
        default=None,
        help="Gene list file. Default: --prefix/gene-names.txt, then GT parent/gene-names.txt.",
    )
    parser.add_argument(
        "--support_mask",
        type=Path,
        default=None,
        help=(
            "Tissue/image support mask. Default: --prefix/mask-small.png, "
            "then the parent directory of --gt_dir. All pixel-level metrics are "
            "computed only inside this mask."
        ),
    )
    parser.add_argument(
        "--prediction_dir",
        type=Path,
        default=None,
        help="SpaSuper per-gene pickle directory. Default: --prefix/outputs/cnts_super_HIPT.",
    )
    parser.add_argument(
        "--mask_mode",
        choices=("positive", "none", "both"),
        default="both",
        help=(
            "Legacy option kept for old commands. Reconstruction metrics are "
            "now always computed for zero_background, positive-support, "
            "observed-zero continuous errors, and unmasked regions."
        ),
    )
    parser.add_argument(
        "--masked_style",
        choices=("positive_only", "zero_background"),
        default="zero_background",
        help=(
            "Legacy option kept for old commands. The output table now includes "
            "both positive_only_* and zero_background_* columns."
        ),
    )
    parser.add_argument(
        "--positive_threshold",
        type=float,
        default=0.0,
        help=(
            "GT threshold for positive-expression mask; mask is gt > threshold. "
            "Default: 0."
        ),
    )
    parser.add_argument(
        "--gt_threshold",
        type=float,
        default=None,
        help=(
            "GT threshold for detection-level TP/FN/FP/TN. "
            "Default: same as --positive_threshold."
        ),
    )
    parser.add_argument(
        "--pred_threshold",
        type=parse_pred_threshold,
        default=AUTO_PRED_THRESHOLD,
        help=(
            "Prediction threshold for detection-level TP/FN/FP/TN. "
            "Default: auto, matching predicted positive rate to GT detection rate."
        ),
    )
    parser.add_argument(
        "--auto_pred_threshold_bins",
        type=int,
        default=10000,
        help="Number of histogram bins used when --pred_threshold auto.",
    )
    parser.add_argument(
        "--auto_pred_threshold_min",
        type=float,
        default=None,
        help="Optional lower bound for automatic prediction threshold.",
    )
    parser.add_argument(
        "--auto_pred_threshold_max",
        type=float,
        default=None,
        help="Optional upper bound for automatic prediction threshold.",
    )
    parser.add_argument(
        "--normalization",
        choices=("minmax", "none"),
        default=None,
        help=(
            "Per-gene normalization before metrics. Default: minmax for raw GT, "
            "none when --gt_transform is used."
        ),
    )
    parser.add_argument(
        "--gt_transform",
        choices=(GT_TRANSFORM_NONE, GT_TRANSFORM_NORMALIZE_TOTAL_LOG1P),
        default=GT_TRANSFORM_NONE,
        help=(
            "Optional transform applied to GT before evaluation. "
            "normalize_total_log1p matches sc.pp.normalize_total(..., target_sum) "
            "followed by sc.pp.log1p."
        ),
    )
    parser.add_argument(
        "--gt_transform_target_sum",
        type=float,
        default=GT_TRANSFORM_TARGET_SUM_DEFAULT,
        help="Target sum used by --gt_transform normalize_total_log1p.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Per-gene output TSV. Default: --prefix/outputs/evaluation.tsv.",
    )
    parser.add_argument(
        "--summary_output",
        type=Path,
        default=None,
        help="Summary output TSV. Default: per-gene output with _summary suffix.",
    )
    parser.add_argument(
        "--spot_summary_output",
        type=Path,
        default=None,
        help=(
            "Spot-level summary TSV. Default: per-gene output with "
            "_spot_summary suffix."
        ),
    )
    parser.add_argument(
        "--bin_output_dir",
        type=Path,
        default=None,
        help="Directory for expression/detection-rate bin analysis CSV files. Default: dirname(--output)/bin_analysis.",
    )
    parser.add_argument(
        "--skip_bin_analysis",
        action="store_true",
        help="Skip gene-bin metadata and bin summaries.",
    )
    parser.add_argument(
        "--skip_ssim",
        action="store_true",
        help="Skip SSIM computation and write NaN to SSIM columns.",
    )
    parser.add_argument(
        "--skip_rank_metrics",
        action="store_true",
        help="Skip AUPRC/AUROC computation and write NaN to those columns.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=(
            "Fast iteration mode: skip SSIM, AUPRC/AUROC, and bin analysis. "
            "PCC/cosine/RMSE/MAE and thresholded detection metrics are still computed."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of worker processes for per-gene evaluation. Default: 1.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-gene progress messages while retaining final outputs.",
    )
    parser.add_argument(
        "--log_output",
        type=Path,
        default=None,
        help=(
            "Evaluation log file. Default: dirname(--output)/"
            f"{DEFAULT_LOG_NAME}."
        ),
    )
    parser.add_argument(
        "--no_log",
        action="store_true",
        help="Disable the default evaluation log file.",
    )
    parser.add_argument(
        "--missing",
        choices=("error", "skip"),
        default="error",
        help="How to handle missing GT or prediction gene pickle files.",
    )
    parser.add_argument(
        "--max_genes",
        type=int,
        default=None,
        help="Optional smoke-test limit on number of genes.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    default_output = args.output or (args.prefix / "outputs" / "evaluation.tsv")
    log_output = args.log_output or (default_output.parent / DEFAULT_LOG_NAME)
    with EvaluationLogger(log_output, enabled=not args.no_log):
        run_evaluation(args)


def run_evaluation(args):
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1.")
    if args.gt_transform_target_sum <= 0:
        raise ValueError("--gt_transform_target_sum must be positive.")
    if args.fast:
        args.skip_ssim = True
        args.skip_rank_metrics = True
        args.skip_bin_analysis = True
    if args.normalization is None:
        args.normalization = (
            "none" if args.gt_transform != GT_TRANSFORM_NONE else "minmax"
        )
    if args.gt_transform != GT_TRANSFORM_NONE and args.jobs > 1:
        if not args.quiet:
            print(
                "[gt_transform] Using --jobs 1 to avoid repeatedly copying "
                "the full GT total array to worker processes."
            )
        args.jobs = 1

    prefix = args.prefix
    dataset = args.dataset or infer_dataset_name(prefix)
    gt_dir = args.gt_dir
    support_mask_path = resolve_support_mask(args.support_mask, prefix, gt_dir)
    support_mask = load_support_mask(support_mask_path)
    gt_threshold = (
        args.positive_threshold if args.gt_threshold is None else args.gt_threshold
    )
    output = args.output or (prefix / "outputs" / "evaluation.tsv")
    summary_output = args.summary_output or output.with_name(
        output.stem + "_summary" + output.suffix
    )
    spot_summary_output = args.spot_summary_output or output.with_name(
        output.stem + "_spot_summary" + output.suffix
    )
    bin_output_dir = args.bin_output_dir or (output.parent / "bin_analysis")

    if not gt_dir.exists():
        raise FileNotFoundError(f"GT directory not found: {gt_dir}")
    if support_mask is None:
        print(
            "[support_mask] No mask-small.png found; evaluating all finite pixels."
        )
    else:
        print(
            f"[support_mask] Using {support_mask_path} "
            f"({int(np.count_nonzero(support_mask))} valid pixels)."
        )

    # 1. Resolve SpaSuper predictions and ground-truth genes.
    prediction_dir = args.prediction_dir or (prefix / "outputs" / "cnts_super_HIPT")
    if not prediction_dir.exists():
        raise FileNotFoundError(
            f"SpaSuper prediction directory not found: {prediction_dir}"
        )
    methods = [("SpaSuper", prediction_dir)]

    gene_names = resolve_gene_names(args.gene_names, prefix, gt_dir)
    if args.max_genes is not None:
        gene_names = gene_names[: args.max_genes]

    gt_total = None
    if args.gt_transform != GT_TRANSFORM_NONE:
        if not args.quiet:
            print(
                f"Computing GT totals for {args.gt_transform} over "
                f"{len(gene_names)} genes."
            )
        gt_total = compute_gt_total(
            gene_names=gene_names,
            gt_dir=gt_dir,
            missing=args.missing,
            support_mask=support_mask,
        )

    if args.pred_threshold == AUTO_PRED_THRESHOLD:
        pred_thresholds = calibrate_auto_pred_thresholds(
            methods=methods,
            gene_names=gene_names,
            gt_dir=gt_dir,
            gt_threshold=gt_threshold,
            missing=args.missing,
            n_bins=args.auto_pred_threshold_bins,
            min_threshold=args.auto_pred_threshold_min,
            max_threshold=args.auto_pred_threshold_max,
            gt_total=gt_total,
            gt_transform=args.gt_transform,
            gt_transform_target_sum=args.gt_transform_target_sum,
            support_mask=support_mask,
        )
    else:
        pred_thresholds = {
            method_name: float(args.pred_threshold) for method_name, _ in methods
        }

    tasks = [
        {
            "gene": gene,
            "dataset": dataset,
            "gt_dir": gt_dir,
            "methods": methods,
            "pred_thresholds": pred_thresholds,
            "positive_threshold": args.positive_threshold,
            "gt_threshold": gt_threshold,
            "mask_mode": args.mask_mode,
            "normalization": args.normalization,
            "masked_style": args.masked_style,
            "missing": args.missing,
            "compute_ssim": not args.skip_ssim,
            "compute_rank_metrics": not args.skip_rank_metrics,
            "need_gene_stats": not args.skip_bin_analysis,
            "gt_total": gt_total,
            "gt_transform": args.gt_transform,
            "gt_transform_target_sum": args.gt_transform_target_sum,
            "support_mask": support_mask,
        }
        for gene in gene_names
    ]

    if args.jobs > 1 and not args.quiet:
        print(f"Evaluating {len(tasks)} genes with {args.jobs} worker processes.")

    has_deferred_metrics = (not args.skip_ssim) or (not args.skip_rank_metrics)
    spot_summary_rows = None
    if has_deferred_metrics:
        print("Computing fast reconstruction metrics first.")
        fast_rows, _ = collect_gene_task_results(
            fast_metric_tasks(tasks),
            args.jobs,
            progress_template=None,
        )
        print_fast_reconstruction_summary(summarize(fast_rows))
        print("Computing spot-level metrics.")
        spot_summary_rows = compute_spot_level_summary(
            prefix=prefix,
            dataset=dataset,
            methods=methods,
            gene_names=gene_names,
            normalization=args.normalization,
            gt_transform=args.gt_transform,
            gt_transform_target_sum=args.gt_transform_target_sum,
        )
        print_spot_level_summary(spot_summary_rows)
        print("Computing remaining evaluation metrics.")

    progress_template = None
    if not args.quiet:
        progress_template = "Evaluated gene {index}/{total}: {gene}"
    rows, gene_stats = collect_gene_task_results(
        tasks,
        args.jobs,
        progress_template=progress_template,
    )
    if spot_summary_rows is None:
        print("Computing spot-level metrics.")
        spot_summary_rows = compute_spot_level_summary(
            prefix=prefix,
            dataset=dataset,
            methods=methods,
            gene_names=gene_names,
            normalization=args.normalization,
            gt_transform=args.gt_transform,
            gt_transform_target_sum=args.gt_transform_target_sum,
        )
        print_spot_level_summary(spot_summary_rows)

    fieldnames = [
        "dataset",
        "method",
        "gene",
        "masked_style",
        "positive_threshold",
        "gt_threshold",
        "pred_threshold",
        "normalization",
        "gt_transform",
        "gt_transform_target_sum",
        *ANALYSIS_POSITION_COLUMNS,
        *ANALYSIS_TIER_COLUMNS,
        *REMAINING_RECONSTRUCTION_COLUMNS,
        *EXPRESSION_STAT_COLUMNS,
        # Backward-compatible aliases. Canonical unmasked columns already
        # appear above and are intentionally not duplicated.
        "masked_pcc",
        "masked_cosine",
        "masked_rmse",
        "masked_mae",
        "masked_ssim",
        *DETECTION_COLUMNS,
    ]
    write_tsv(rows, output, fieldnames)

    summary_rows = summarize(rows)
    summary_fields = [
        "dataset",
        "method",
        "masked_style",
        "mode",
        "n_genes",
        "valid_pcc_genes",
        "mean_pcc",
        "median_pcc",
        "mean_ssim",
        "median_ssim",
        "mean_rmse",
        "median_rmse",
        "mean_mae",
        "median_mae",
        "valid_cosine_genes",
        "mean_cosine",
        "median_cosine",
        *EXPRESSION_SUMMARY_COLUMNS,
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "micro_false_positive_rate",
        "micro_background_mean_prediction",
        "micro_background_mae",
        "micro_background_leakage_ratio",
        "mean_precision",
        "median_precision",
        "mean_recall",
        "median_recall",
        "mean_f1",
        "median_f1",
        "mean_false_positive_rate",
        "median_false_positive_rate",
        "mean_background_mean_prediction",
        "median_background_mean_prediction",
        "mean_background_mae",
        "median_background_mae",
        "mean_background_sum_ratio",
        "median_background_sum_ratio",
        "mean_false_positive_mean_intensity",
        "median_false_positive_mean_intensity",
        "mean_background_leakage_ratio",
        "median_background_leakage_ratio",
        "mean_auprc",
        "median_auprc",
        "mean_auroc",
        "median_auroc",
    ]
    write_tsv(summary_rows, summary_output, summary_fields)

    spot_summary_fields = [
        "dataset",
        "method",
        "normalization",
        "gt_transform",
        "gt_transform_target_sum",
        "prediction_path",
        "n_spots",
        "n_genes",
        "mean_valid_genes_per_spot",
    ]
    for metric in SPOT_LEVEL_METRICS:
        spot_summary_fields.extend(
            [
                f"valid_{metric}_spots",
                f"mean_{metric}",
                f"median_{metric}",
            ]
        )
    if spot_summary_rows:
        write_tsv(spot_summary_rows, spot_summary_output, spot_summary_fields)

    # 4. Expression-bin and detection-rate-bin analysis.
    if not args.skip_bin_analysis:
        gene_bin_metadata = build_gene_bin_metadata(gene_stats)
        gene_metadata = {
            (row["dataset"], row["gene"]): row for row in gene_bin_metadata
        }
        expression_summary_rows = bin_summary(
            rows,
            gene_metadata,
            bin_type="expression",
            bin_key="expression_bin",
        )
        detection_summary_rows = bin_summary(
            rows,
            gene_metadata,
            bin_type="detection_rate",
            bin_key="detection_rate_bin",
        )
        gene_bin_metadata_fields = [
            "dataset",
            "gene",
            "gt_threshold",
            "mean_expression",
            "detection_rate",
            *(f"gt_expr_{column}" for column in EXPRESSION_OUTPUT_STAT_BASE_COLUMNS),
            "expression_rank",
            "expression_percentile",
            "expression_bin",
            "expression_bin_label",
            "detection_rate_rank",
            "detection_rate_percentile",
            "detection_rate_bin",
            "detection_rate_bin_label",
        ]
        bin_summary_fields = [
            "dataset",
            "method",
            "masked_style",
            "bin_type",
            "bin",
            "bin_label",
            "gene_number",
            "mean_detection_rate",
        ]
        for _, output_key in BIN_METRICS:
            bin_summary_fields.extend(
                [
                    f"mean_{output_key}",
                    f"median_{output_key}",
                ]
            )
        gene_bin_metadata_output = bin_output_dir / "gene_bin_metadata.csv"
        expression_summary_output = bin_output_dir / "bin_summary_expression.csv"
        detection_summary_output = (
            bin_output_dir / "bin_summary_detection_rate.csv"
        )
        write_csv(
            gene_bin_metadata,
            gene_bin_metadata_output,
            gene_bin_metadata_fields,
        )
        write_csv(
            expression_summary_rows,
            expression_summary_output,
            bin_summary_fields,
        )
        write_csv(
            detection_summary_rows,
            detection_summary_output,
            bin_summary_fields,
        )
        expression_positive_only_pcc_output = (
            output.parent / "figures" / "expression_bin_positive_only_pcc.png"
        )
        expression_positive_only_pcc_output = plot_expression_bin_positive_only_pcc(
            expression_summary_rows,
            expression_positive_only_pcc_output,
        )
        expression_positive_only_pcc_boxplot_output = (
            output.parent / "figures" / "expression_bin_positive_only_pcc_boxplot.png"
        )
        expression_positive_only_pcc_boxplot_output = (
            plot_expression_bin_positive_only_pcc_boxplot(
                rows,
                gene_metadata,
                expression_positive_only_pcc_boxplot_output,
            )
        )

    print(f"Wrote per-gene metrics: {output}")
    print(f"Wrote summary metrics: {summary_output}")
    if spot_summary_rows:
        print(f"Wrote spot-level summary: {spot_summary_output}")
    if not args.skip_bin_analysis:
        print(f"Wrote gene-bin metadata: {gene_bin_metadata_output}")
        print(f"Wrote expression-bin summary: {expression_summary_output}")
        print(f"Wrote detection-rate-bin summary: {detection_summary_output}")
        if expression_positive_only_pcc_output is not None:
            print(
                "Wrote expression-bin positive-only PCC figure: "
                f"{expression_positive_only_pcc_output}"
            )
        if expression_positive_only_pcc_boxplot_output is not None:
            print(
                "Wrote expression-bin positive-only PCC boxplot: "
                f"{expression_positive_only_pcc_boxplot_output}"
            )
    for row in summary_rows:
        print(
            f"{row['dataset']} {row['method']} {row['mode']}: "
            f"valid PCC genes {row['valid_pcc_genes']}/{row['n_genes']}, "
            f"mean PCC {format_value(row['mean_pcc'])}, "
            f"median PCC {format_value(row['median_pcc'])}, "
            f"valid cosine genes {row['valid_cosine_genes']}/{row['n_genes']}, "
            f"mean cosine {format_value(row['mean_cosine'])}, "
            f"median cosine {format_value(row['median_cosine'])}, "
            f"mean RMSE {format_value(row['mean_rmse'])}, "
            f"mean MAE {format_value(row['mean_mae'])}, "
            f"mean SSIM {format_value(row['mean_ssim'])}, "
            f"micro precision {format_value(row['micro_precision'])}, "
            f"micro recall {format_value(row['micro_recall'])}, "
            f"micro F1 {format_value(row['micro_f1'])}, "
            f"micro FPR {format_value(row['micro_false_positive_rate'])}, "
            f"mean AUPRC {format_value(row['mean_auprc'])}, "
            f"mean AUROC {format_value(row['mean_auroc'])}"
        )


if __name__ == "__main__":
    main()
