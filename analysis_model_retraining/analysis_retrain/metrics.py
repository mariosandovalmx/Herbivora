"""Per-image segmentation metrics and clustered uncertainty intervals."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .constants import CLASS_IDS, HERBIVORY_LOSS_IDS, LEAF_CLASS_IDS, LESION_IDS, MARGINAL_ID


def confusion_from_masks(ground_truth, prediction, n_classes=6):
    ground_truth = np.asarray(ground_truth).reshape(-1)
    prediction = np.asarray(prediction).reshape(-1)
    valid = (
        (ground_truth >= 0)
        & (ground_truth < n_classes)
        & (prediction >= 0)
        & (prediction < n_classes)
    )
    encoded = ground_truth[valid].astype(np.int64) * n_classes + prediction[valid].astype(np.int64)
    counts = np.bincount(encoded, minlength=n_classes * n_classes)
    return counts.reshape(n_classes, n_classes).astype(np.int64)


def _safe_divide(numerator, denominator):
    if denominator <= 0:
        return np.nan
    return float(numerator) / float(denominator)


def scores_from_confusion(confusion):
    """IoU is NaN only when both the class and its prediction are absent."""
    scores = []
    total = int(confusion.sum())
    for class_id in range(confusion.shape[0]):
        true_positive = int(confusion[class_id, class_id])
        false_positive = int(confusion[:, class_id].sum() - true_positive)
        false_negative = int(confusion[class_id, :].sum() - true_positive)
        true_negative = total - true_positive - false_positive - false_negative
        union = true_positive + false_positive + false_negative
        scores.append(
            {
                "class_id": class_id,
                "support_pixels": int(confusion[class_id, :].sum()),
                "predicted_pixels": int(confusion[:, class_id].sum()),
                "iou": _safe_divide(true_positive, union),
                "dice": _safe_divide(2 * true_positive, 2 * true_positive + false_positive + false_negative),
                "precision": _safe_divide(true_positive, true_positive + false_positive),
                "recall": _safe_divide(true_positive, true_positive + false_negative),
                "specificity": _safe_divide(true_negative, true_negative + false_positive),
            }
        )
    return scores


def per_image_scores(ground_truth, prediction):
    confusion = confusion_from_masks(ground_truth, prediction)
    return scores_from_confusion(confusion), confusion


def damage_percent(mask):
    """Herbivory percentage: marginal plus lamina loss divided by all non-background pixels."""
    mask = np.asarray(mask)
    denominator = np.isin(mask, LEAF_CLASS_IDS).sum()
    if denominator == 0:
        return np.nan
    numerator = np.isin(mask, HERBIVORY_LOSS_IDS).sum()
    return 100.0 * float(numerator) / float(denominator)


def nanmean(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or np.all(~np.isfinite(array)):
        return np.nan
    return float(np.nanmean(array))


def selection_score(per_class_means):
    """Mean IoU of marginal, lamina, necrotic and frass/dirt classes. All must be defined."""
    values = [per_class_means[class_id] for class_id in LESION_IDS]
    if not all(np.isfinite(value) for value in values):
        return np.nan
    return float(np.mean(values))


def is_better_checkpoint(candidate, incumbent):
    """Higher mean lesion IoU wins. Marginal IoU resolves ties."""
    if incumbent is None:
        return np.isfinite(candidate["selection_score"])
    if not np.isfinite(candidate["selection_score"]):
        return False
    if candidate["selection_score"] > incumbent["selection_score"] + 1e-12:
        return True
    tied = abs(candidate["selection_score"] - incumbent["selection_score"]) <= 1e-12
    return tied and candidate["damage_iou"] > incumbent["damage_iou"] + 1e-12


def lins_ccc(observed, predicted):
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    observed = observed[valid]
    predicted = predicted[valid]
    if observed.size < 2:
        return np.nan
    if np.allclose(observed, predicted):
        return 1.0
    mean_observed = float(observed.mean())
    mean_predicted = float(predicted.mean())
    variance_observed = float(observed.var(ddof=1))
    variance_predicted = float(predicted.var(ddof=1))
    covariance = float(np.cov(observed, predicted, ddof=1)[0, 1])
    denominator = variance_observed + variance_predicted + (mean_observed - mean_predicted) ** 2
    if denominator <= 0:
        return np.nan
    return (2.0 * covariance) / denominator


def _group_index(groups):
    mapping = {}
    for index, group in enumerate(groups):
        mapping.setdefault(group, []).append(index)
    return mapping


def clustered_resample_indices(groups, rng):
    mapping = _group_index(groups)
    group_ids = np.array(sorted(mapping))
    drawn = rng.choice(group_ids, size=group_ids.size, replace=True)
    indices = []
    for group_id in drawn.tolist():
        indices.extend(mapping[group_id])
    return np.asarray(indices, dtype=np.int64)


def clustered_bootstrap_statistic(values, groups, statistic, seed, n_boot=2000):
    """Resample whole groups with replacement and return a percentile interval."""
    values = np.asarray(values, dtype=np.float64)
    groups = [str(group) for group in groups]
    if len(values) != len(groups):
        raise ValueError("values and groups must have the same length")
    if len(set(groups)) < 2:
        point = statistic(values)
        return {"estimate": point, "ci_low": np.nan, "ci_high": np.nan, "n_groups": len(set(groups))}
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_boot, dtype=np.float64)
    for replicate in range(n_boot):
        indices = clustered_resample_indices(groups, rng)
        replicates[replicate] = statistic(values[indices])
    finite = replicates[np.isfinite(replicates)]
    point = statistic(values)
    if finite.size == 0:
        low, high = np.nan, np.nan
    else:
        low, high = np.percentile(finite, [2.5, 97.5])
    return {
        "estimate": None if not np.isfinite(point) else float(point),
        "ci_low": None if not np.isfinite(low) else float(low),
        "ci_high": None if not np.isfinite(high) else float(high),
        "n_groups": len(set(groups)),
        "n_boot": int(n_boot),
        "n_finite_replicates": int(finite.size),
    }


def class_boundary(mask_class):
    mask_class = np.asarray(mask_class, dtype=bool)
    if not mask_class.any():
        return mask_class
    eroded = binary_erosion(mask_class, iterations=1, border_value=0)
    return mask_class & ~eroded


def boundary_f_score(ground_truth, prediction, tolerance_px=2):
    gt_boundary = class_boundary(ground_truth)
    pred_boundary = class_boundary(prediction)
    if not gt_boundary.any() and not pred_boundary.any():
        return np.nan
    if not gt_boundary.any() or not pred_boundary.any():
        return 0.0
    distance_to_gt = distance_transform_edt(~gt_boundary)
    distance_to_pred = distance_transform_edt(~pred_boundary)
    precision = float(np.mean(distance_to_gt[pred_boundary] <= tolerance_px))
    recall = float(np.mean(distance_to_pred[gt_boundary] <= tolerance_px))
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def hd95(ground_truth, prediction):
    gt_boundary = class_boundary(ground_truth)
    pred_boundary = class_boundary(prediction)
    if not gt_boundary.any() or not pred_boundary.any():
        return np.nan
    distance_to_gt = distance_transform_edt(~gt_boundary)
    distance_to_pred = distance_transform_edt(~pred_boundary)
    forward = np.percentile(distance_to_gt[pred_boundary], 95)
    backward = np.percentile(distance_to_pred[gt_boundary], 95)
    return float(max(forward, backward))


def error_summary(observed, predicted):
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    error = predicted[valid] - observed[valid]
    absolute = np.abs(error)
    if error.size == 0:
        return {"n": 0}
    return {
        "n": int(error.size),
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "median_absolute_error": float(np.median(absolute)),
        "bias": float(np.mean(error)),
        "ccc": lins_ccc(observed, predicted),
    }


def micro_iou(confusion, class_id):
    true_positive = int(confusion[class_id, class_id])
    false_positive = int(confusion[:, class_id].sum() - true_positive)
    false_negative = int(confusion[class_id, :].sum() - true_positive)
    return _safe_divide(true_positive, true_positive + false_positive + false_negative)


def mean_class_iou(score_rows, class_id):
    values = [row["iou"] for row in score_rows if row["class_id"] == class_id]
    return nanmean(values)


def defined_count(values):
    array = np.asarray(values, dtype=np.float64)
    return int(np.isfinite(array).sum())


def iter_class_ids():
    return CLASS_IDS
