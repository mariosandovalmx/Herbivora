"""Strict single-leaf isolation gates.

The 99.9% figure is a property of an independent holdout, not of a single
successful image. With zero observed failures, a 95% upper confidence bound
on the failure rate requires about 3,000 images to sit at or below 0.1%.
"""

import math
from collections import defaultdict

import numpy as np
from scipy.ndimage import label


TARGET_SUCCESS_RATE = 0.999
TARGET_CONFIDENCE = 0.95
STRICT_IOU = 0.98
FOREIGN_OVERLAP = 0.05
FOREIGN_AREA_FRACTION = 0.005
STRATUM_MIN_N = 30


def holdout_size_for_zero_failures(
    success_rate: float = TARGET_SUCCESS_RATE,
    confidence: float = TARGET_CONFIDENCE,
) -> int:
    """Smallest n such that zero failures keeps the failure rate at or below 1 - success_rate."""
    if not 0 < success_rate < 1 or not 0 < confidence < 1:
        raise ValueError("success_rate and confidence must be between 0 and 1")
    return math.ceil(math.log(1.0 - confidence) / math.log(success_rate))


def _foreign_component(reference: np.ndarray, prediction: np.ndarray) -> bool:
    ref_area = int(reference.sum())
    min_area = max(1, int(math.ceil(FOREIGN_AREA_FRACTION * max(ref_area, 1))))
    labeled, count = label(prediction)
    for index in range(1, count + 1):
        component = labeled == index
        area = int(component.sum())
        if area < min_area:
            continue
        overlap = int((component & reference).sum())
        if overlap / area < FOREIGN_OVERLAP:
            return True
    return False


def isolation_acceptance(
    reference: np.ndarray,
    prediction: np.ndarray,
    min_iou: float = STRICT_IOU,
) -> dict:
    """IoU gate plus a disconnected foreign-object check.

    IoU >= 0.98 already limits scattered background pixels. The extra check
    rejects a separate object that is still small enough to keep that IoU.
    """
    reference = reference.astype(bool)
    prediction = prediction.astype(bool)
    intersection = int((reference & prediction).sum())
    ref_px = int(reference.sum())
    pred_px = int(prediction.sum())
    union = ref_px + pred_px - intersection
    iou = intersection / union if union else 1.0
    background_px = int((~reference).sum())
    false_positive = pred_px - intersection
    background_precision = 1.0 - false_positive / background_px if background_px else 1.0
    leaf_recall = intersection / ref_px if ref_px else 1.0
    foreign = _foreign_component(reference, prediction)
    return {
        "leaf_recall": float(leaf_recall),
        "background_precision": float(background_precision),
        "foreign_object": bool(foreign),
        "strict_pass": bool(iou >= min_iou and not foreign),
    }


def _stratum_rows(rows: list[dict], key: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row.get(key, "unknown")].append(row)
    summary = {}
    for value, group in sorted(groups.items()):
        passes = [bool(row["strict_pass"]) for row in group]
        summary[value] = {
            "n": len(group),
            "n_strict_pass": sum(passes),
            "strict_pass_rate": (sum(passes) / len(passes)) if passes else None,
        }
    return summary


def acceptance_summary(
    rows: list[dict],
    *,
    target_rate: float = TARGET_SUCCESS_RATE,
    confidence: float = TARGET_CONFIDENCE,
    stratum_min_n: int = STRATUM_MIN_N,
) -> dict:
    isolation = [
        row for row in rows
        if row.get("stage") == "isolation" and "strict_pass" in row
    ]
    n = len(isolation)
    n_pass = sum(bool(row["strict_pass"]) for row in isolation)
    rate = n_pass / n if n else None
    minimum = holdout_size_for_zero_failures(target_rate, confidence)
    strata = {
        key: _stratum_rows(isolation, key)
        for key in ("background", "illumination", "green_tone")
    }
    weak_strata = [
        f"{key}={value}"
        for key, groups in strata.items()
        for value, group in groups.items()
        if group["n"] >= stratum_min_n and (group["strict_pass_rate"] or 0) < target_rate
    ]
    reasons = []
    if n < minimum:
        reasons.append(
            f"holdout has {n} scored isolation masks; {minimum} are required "
            f"to support {target_rate:.1%} at {confidence:.0%} confidence with zero failures"
        )
    if rate is None or rate < target_rate:
        reasons.append(f"strict pass rate {rate} is below {target_rate}")
    reasons.extend(f"stratum {name} is below {target_rate}" for name in weak_strata)
    return {
        "rule": "isolation IoU >= 0.98 and no disconnected foreign component",
        "target_image_success_rate": target_rate,
        "confidence": confidence,
        "minimum_holdout_images_if_zero_failures": minimum,
        "n_isolation_scored": n,
        "n_strict_pass": n_pass,
        "strict_pass_rate": rate,
        "strata": strata,
        "target_met": not reasons,
        "claim_blocked_reason": None if not reasons else "; ".join(reasons),
    }
