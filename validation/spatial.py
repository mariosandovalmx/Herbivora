"""Binary mask metrics, thresholded instance assignment, and mask-only fixtures."""

import hashlib
import json

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.optimize import linear_sum_assignment

from .manifest import BenchError, sha256_file


def read_binary_mask(path, shape=None):
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in {"L", "1"}:
            raise BenchError("expected a single-channel 8-bit or bilevel PNG")
        if getattr(image, "n_frames", 1) != 1 or "transparency" in image.info:
            raise BenchError("expected a single opaque mask frame")
        pixels = np.asarray(image)
    if shape is not None and pixels.shape != shape:
        raise BenchError(f"expected HxW {shape}, found {pixels.shape}")
    if not ((pixels == 0) | (pixels == 1) | (pixels == 255)).all():
        raise BenchError("mask contains values other than 0, 1, or 255")
    return pixels > 0


def spatial_metrics(reference, prediction, tolerance, valid=None):
    # Do not create artificial boundary pixels along an ignored-region cut.
    ref_edge = reference & ~binary_erosion(reference)
    pred_edge = prediction & ~binary_erosion(prediction)
    if valid is not None:
        reference = reference & valid
        prediction = prediction & valid
        edge_valid = binary_erosion(valid, border_value=1)
        ref_edge &= edge_valid
        pred_edge &= edge_valid
    intersection = int((reference & prediction).sum())
    ref_px, pred_px = int(reference.sum()), int(prediction.sum())
    union = ref_px + pred_px - intersection
    if ref_edge.any() and pred_edge.any():
        ref_to_pred = distance_transform_edt(~pred_edge)[ref_edge]
        pred_to_ref = distance_transform_edt(~ref_edge)[pred_edge]
        recall = float((ref_to_pred <= tolerance).mean())
        precision = float((pred_to_ref <= tolerance).mean())
        boundary_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        hd95 = float(max(np.percentile(ref_to_pred, 95), np.percentile(pred_to_ref, 95)))
    elif ref_edge.any() or pred_edge.any():
        boundary_f1, hd95 = 0.0, None
    else:
        boundary_f1, hd95 = None, None
    return {
        "iou": intersection / union if union else 1.0,
        "dice": 2 * intersection / (ref_px + pred_px) if union else 1.0,
        "boundary_f1": boundary_f1,
        "hd95_px": hd95,
        "reference_area_px": ref_px,
        "predicted_area_px": pred_px,
        "area_error_px": pred_px - ref_px,
        "false_positive_px": pred_px - intersection,
        "false_negative_px": ref_px - intersection,
    }


def optimal_pairs(ious, threshold):
    """Maximize eligible pair count first, then total IoU of those pairs."""
    ious = np.asarray(ious)
    if not ious.size:
        return []
    eligible = ious >= threshold
    bonus = min(ious.shape) + 1
    rows, cols = linear_sum_assignment(-np.where(eligible, bonus + ious, 0.0))
    return [(int(row), int(col)) for row, col in zip(rows, cols) if eligible[row, col]]


def write_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def generate_fixture(intact_path, output_dir, seed):
    """Rank intact pixels along a seeded integer direction, with row-major tie breaks."""
    intact = read_binary_mask(intact_path)
    rows, cols = np.nonzero(intact)
    size = len(rows)
    if size < 4:
        raise BenchError("a fixture intact mask needs at least four foreground pixels")
    source_digest = sha256_file(intact_path)
    direction = int.from_bytes(hashlib.sha256(str(seed).encode("ascii")).digest()[:2]) % 8
    dy, dx = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))[direction]
    ranked = np.lexsort((cols, rows, dy * rows + dx * cols))
    output_dir.mkdir(parents=True, exist_ok=False)
    write_mask(output_dir / "intact.png", intact)
    cases = []
    for target in (30, 50, 70):
        count = (size * target + 50) // 100
        removed = np.zeros_like(intact)
        selected = ranked[:count]
        removed[rows[selected], cols[selected]] = True
        visible_name, removed_name = f"visible_{target}.png", f"removed_{target}.png"
        write_mask(output_dir / visible_name, intact & ~removed)
        write_mask(output_dir / removed_name, removed)
        cases.append({
            "target_loss_pct": target, "realized_loss_pct": 100 * count / size,
            "lost_pixels": count, "visible": visible_name, "removed": removed_name,
        })
    result = {
        "kind": "synthetic", "algorithm": "directional_edge_loss_v1", "seed": seed,
        "direction_dy_dx": [dy, dx], "source_mask_sha256": source_digest,
        "intact": "intact.png", "intact_pixels": size, "cases": cases,
    }
    (output_dir / "fixture.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
