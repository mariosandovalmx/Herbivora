"""Evaluate aligned stage exports without importing or running Herbivora."""

import math
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
from PIL import Image

from .acceptance import acceptance_summary, isolation_acceptance
from .manifest import BenchError, asset_path, audit_lineage
from .spatial import optimal_pairs, read_binary_mask, spatial_metrics


def _read_mask(root, path, shape):
    return read_binary_mask(asset_path(root, path), shape)


def _read_output(root, path, shape, failure=None, nonempty=False):
    if failure:
        return None, "reported_failure", failure
    if not path:
        return None, "missing_prediction", None
    try:
        mask = _read_mask(root, path, shape)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
        return None, "invalid_prediction", f"{path}: {exc}"
    if nonempty and not mask.any():
        return mask, "empty_prediction", path
    return mask, "ok", None


def _read_reference(root, path, shape, leaf, nonempty=False):
    try:
        mask = _read_mask(root, path, shape)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
        raise BenchError(f"{leaf}: invalid reference {path}: {exc}") from exc
    if nonempty and not mask.any():
        raise BenchError(f"{leaf}: empty reference {path}")
    return mask


def _load_reference(root, sample, leaf, shape):
    tag = f"{sample['id']}/{leaf['original_leaf_id']}"
    annotation = leaf.get("reference")
    if not annotation:
        raise BenchError(f"{tag}: evaluated samples require isolation reference for every leaf")
    isolation = _read_reference(root, annotation["isolation"], shape, tag, nonempty=True)
    reconstruction = (
        _read_reference(root, annotation["reconstruction"], shape, tag, nonempty=True)
        if "reconstruction" in annotation else None
    )
    if reconstruction is not None and (isolation & ~reconstruction).any():
        raise BenchError(f"{tag}: reference reconstruction excludes visible tissue")
    valid = (
        ~_read_reference(root, annotation["damage_ignore"], shape, tag)
        if "damage_ignore" in annotation else None
    )
    if valid is not None and not valid.any():
        raise BenchError(f"{tag}: the damage ignore mask covers the whole image")
    return isolation, reconstruction, valid, {
        label: _read_reference(root, path, shape, tag)
        for label, path in annotation.get("damage", {}).items()
    }


def _intensity_band(value):
    if value is None:
        return "unknown"
    for lower, upper in ((0, 10), (10, 30), (30, 50), (50, 70), (70, 100)):
        if value < upper or upper == 100:
            return f"{lower}_to_{upper}"


def _row(metadata, stage, reference, output, tolerance, valid=None, label=None):
    prediction, status, detail = output
    result = {**metadata, "stage": stage, "status": status}
    if label is not None:
        result["class"] = label
    if detail is not None:
        result["detail"] = detail
    if reference is None:
        result["status"] = "not_annotated"
        result.pop("detail", None)
    elif prediction is not None:
        result.update(spatial_metrics(reference, prediction, tolerance, valid))
        if stage == "isolation":
            result.update(isolation_acceptance(reference, prediction))
    else:
        # A failed/missing output is not equivalent to a valid all-negative mask.
        area = int((reference if valid is None else (reference & valid)).sum())
        result.update({"reference_area_px": area, "iou": 0.0, "dice": 0.0})
        if stage == "isolation":
            result["strict_pass"] = False
            result["leaf_recall"] = 0.0
            result["foreign_object"] = None
    return result


def _score_sample(root, sample, shape, labels, fraction_classes, threshold, tolerance):
    background = sample.get("background", "unknown")
    identity = {
        "sample_id": sample["id"], "dataset_id": sample["dataset_id"], "split": sample["split"],
        "kind": sample["kind"], "background": background,
        "damage_origin": sample.get("damage_origin", "digital" if sample["kind"] == "synthetic" else "unknown"),
        "illumination": sample.get("illumination", "unknown"),
        "green_tone": sample.get("green_tone", "unknown"),
    }
    leaves = sample["leaves"]
    references = [_load_reference(root, sample, leaf, shape) for leaf in leaves]
    emitted = sample.get("predictions", [])
    sample_failure = sample.get("prediction_failure")
    status = "reported_failure" if sample_failure else ("ok" if "predictions" in sample else "unreported")
    seen = set()
    prediction_masks, valid_indices, invalid = [], [], []
    reported_stage_failures = []
    for i, prediction in enumerate(emitted):
        prediction_id = prediction["id"]
        if prediction_id in seen:
            raise BenchError(f"{sample['id']}: duplicate prediction ID {prediction_id}")
        seen.add(prediction_id)
        failures = prediction.get("failures", {})
        reported_stage_failures.extend(
            {"prediction_id": prediction_id, "stage": stage, "detail": detail}
            for stage, detail in sorted(failures.items())
        )
        mask, state, detail = _read_output(
            root, prediction.get("isolation"), shape, failures.get("isolation"), nonempty=True
        )
        if state == "ok":
            valid_indices.append(i)
            prediction_masks.append(mask)
        else:
            invalid.append({"prediction_id": prediction_id, "status": state, "detail": detail})
    ious = np.zeros((len(leaves), len(valid_indices)))
    for i, (reference, _, _, _) in enumerate(references):
        for j, predicted in enumerate(prediction_masks):
            union = int((reference | predicted).sum())
            ious[i, j] = int((reference & predicted).sum()) / union
    pairs = dict(optimal_pairs(ious, threshold))
    matched = {valid_indices[j] for j in pairs.values()}
    detection = {
        **identity, "status": status, "reference_count": len(leaves), "predicted_count": len(emitted),
        "valid_prediction_count": len(valid_indices), "count_error": len(emitted) - len(leaves),
        "valid_count_error": len(valid_indices) - len(leaves),
        "true_positives": len(pairs), "false_positives": len(emitted) - len(pairs),
        "false_negatives": len(leaves) - len(pairs),
        "unmatched_reference_ids": [leaf["original_leaf_id"] for i, leaf in enumerate(leaves) if i not in pairs],
        "unmatched_prediction_ids": [p["id"] for i, p in enumerate(emitted) if i not in matched],
        "invalid_isolation_outputs": invalid,
        "reported_stage_failures": reported_stage_failures,
    }
    if sample_failure:
        detection["detail"] = sample_failure
    rows = []
    for i, leaf in enumerate(leaves):
        isolated, intact, valid, damage = references[i]
        prediction = emitted[valid_indices[pairs[i]]] if i in pairs else {}
        failures = prediction.get("failures", {})
        metadata = {
            **identity,
            "source_dataset_id": leaf["source_dataset_id"], "plant_id": leaf["plant_id"],
            "original_leaf_id": leaf["original_leaf_id"],
            "prediction_id": prediction.get("id"), "match_iou": float(ious[i, pairs[i]]) if i in pairs else None,
            "morphology": leaf.get("morphology", "unknown"),
            "intensity_pct": leaf.get("intensity_pct"),
            "intensity_band": _intensity_band(leaf.get("intensity_pct")),
            "green_tone": leaf.get("green_tone", identity["green_tone"]),
        }
        no_match = (
            None, "upstream_failure" if sample_failure else "unmatched_instance", sample_failure
        )
        isolation_output = (
            (prediction_masks[pairs[i]], "ok", None) if i in pairs else no_match
        )
        rows.append(_row(metadata, "isolation", isolated, isolation_output, tolerance))
        recon_output = (
            _read_output(root, prediction.get("reconstruction"), shape, failures.get("reconstruction"), nonempty=True)
            if i in pairs else no_match
        )
        rows.append(_row(metadata, "reconstruction", intact, recon_output, tolerance))
        # Read annotated labels only. Unannotated classes are not assumed absent.
        fraction_outputs = {}
        for label in labels:
            output = (
                _read_output(root, prediction.get("damage", {}).get(label), shape, failures.get("damage"))
                if label in damage and i in pairs else no_match
            )
            damage_row = _row(metadata, "damage", damage.get(label), output, tolerance, valid, label)
            if intact is not None and "area_error_px" in damage_row:
                roi_px = int((intact if valid is None else (intact & valid)).sum())
                if roi_px:
                    damage_row["area_error_pp_of_reference_roi"] = 100 * damage_row["area_error_px"] / roi_px
            rows.append(damage_row)
            if label in fraction_classes:
                fraction_outputs[label] = output
        if fraction_classes:
            rows.append(_damage_fraction(metadata, intact, valid, damage, recon_output, fraction_outputs))
    return detection, rows


def _damage_fraction(metadata, intact, valid, damage, recon_output, class_outputs):
    result = {**metadata, "stage": "damage_fraction", "status": "not_annotated"}
    if intact is None or any(label not in damage for label in class_outputs):
        return result
    ref_roi = intact if valid is None else (intact & valid)
    if not ref_roi.any():
        return result
    ref_damage = np.zeros_like(intact)
    for label in class_outputs:
        ref_damage |= damage[label]
    result["reference_pct"] = 100 * int((ref_roi & ref_damage).sum()) / int(ref_roi.sum())
    predicted, status, detail = recon_output
    if status == "ok":
        for mask, status, detail in class_outputs.values():
            if status != "ok":
                break
    result["status"] = status
    if detail is not None:
        result["detail"] = detail
    if status != "ok":
        return result
    pred_roi = predicted if valid is None else (predicted & valid)
    if not pred_roi.any():
        result["status"] = "no_evaluable_predicted_roi"
        return result
    pred_damage = np.zeros_like(predicted)
    for mask, _, _ in class_outputs.values():
        pred_damage |= mask
    result["predicted_pct"] = 100 * int((pred_roi & pred_damage).sum()) / int(pred_roi.sum())
    result["error_pp"] = result["predicted_pct"] - result["reference_pct"]
    return result


def _mean(values):
    return mean(values) if values else None


def _errors(values):
    return {
        "n": len(values),
        "bias": _mean(values),
        "mae": _mean([abs(value) for value in values]),
        "rmse": math.sqrt(mean([value * value for value in values])) if values else None,
    }


def _stage_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        for name in (
            "all", "background", "morphology", "intensity_band", "damage_origin",
            "illumination", "green_tone",
        ):
            groups[(row["kind"], row["stage"], row.get("class", ""), name, row.get(name, "all"))].append(row)
    result = []
    for (kind, stage, label, stratum, value), group in sorted(groups.items()):
        annotated = [row for row in group if row["status"] != "not_annotated"]
        scored = [row for row in annotated if row["status"] == "ok"]
        present = [row for row in annotated if row.get("reference_area_px", 0) > 0]
        result.append({
            "kind": kind, "stage": stage, "class": label or None,
            "stratum": stratum, "value": value,
            "n_rows": len(group), "n_annotated": len(annotated), "n_successful": len(scored),
            "n_reference_present": len(present),
            "n_annotated_leaves": len({row["original_leaf_id"] for row in annotated}),
            "n_annotated_plants": len({row["plant_id"] for row in annotated}),
            "n_annotated_source_datasets": len({row["source_dataset_id"] for row in annotated}),
            "statuses": dict(sorted(Counter(row["status"] for row in group).items())),
            "mean_iou": _mean([row["iou"] for row in annotated if "iou" in row]),
            "mean_dice": _mean([row["dice"] for row in annotated if "dice" in row]),
            "mean_iou_reference_present": _mean([row["iou"] for row in present]),
            "mean_dice_reference_present": _mean([row["dice"] for row in present]),
            "mean_iou_successful": _mean([row["iou"] for row in scored if "iou" in row]),
            "mean_dice_successful": _mean([row["dice"] for row in scored if "dice" in row]),
            "n_valid_both_empty": sum(
                row.get("reference_area_px") == row.get("predicted_area_px") == 0 for row in scored
            ),
            "mean_boundary_f1": _mean([row["boundary_f1"] for row in annotated if row.get("boundary_f1") is not None]),
            "n_boundary_f1": sum(row.get("boundary_f1") is not None for row in annotated),
            "mean_hd95_px": _mean([row["hd95_px"] for row in annotated if row.get("hd95_px") is not None]),
            "n_hd95": sum(row.get("hd95_px") is not None for row in annotated),
            "area_error_px": _errors([row["area_error_px"] for row in annotated if "area_error_px" in row]),
            "area_error_pp_of_reference_roi": _errors([
                row["area_error_pp_of_reference_roi"] for row in annotated if "area_error_pp_of_reference_roi" in row
            ]),
            "damage_fraction_error_pp": _errors([row["error_pp"] for row in annotated if "error_pp" in row]),
        })
        if stage == "isolation":
            strict = [row["strict_pass"] for row in annotated if "strict_pass" in row]
            result[-1]["n_strict_pass"] = sum(bool(value) for value in strict)
            result[-1]["strict_pass_rate"] = (
                sum(bool(value) for value in strict) / len(strict) if strict else None
            )
            result[-1]["mean_leaf_recall"] = _mean([
                row["leaf_recall"] for row in annotated if "leaf_recall" in row
            ])
            result[-1]["mean_background_precision"] = _mean([
                row["background_precision"] for row in annotated if row.get("background_precision") is not None
            ])
            result[-1]["n_foreign_object"] = sum(bool(row.get("foreign_object")) for row in annotated)
    return result


def _detection_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        for scope in ("all_images", "multi_leaf" if row["reference_count"] > 1 else "single_leaf"):
            for stratum, value in (
                ("all", "all"),
                ("background", row["background"]),
                ("damage_origin", row["damage_origin"]),
                ("illumination", row.get("illumination", "unknown")),
                ("green_tone", row.get("green_tone", "unknown")),
            ):
                groups[(row["kind"], scope, stratum, value)].append(row)
    summary = []
    for (kind, scope, stratum, value), group in sorted(groups.items()):
        tp, fp, fn = (sum(row[key] for row in group) for key in ("true_positives", "false_positives", "false_negatives"))
        summary.append({
            "kind": kind, "scope": scope, "stratum": stratum, "value": value,
            "n_images": len(group), "statuses": dict(sorted(Counter(row["status"] for row in group).items())),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "count_error": _errors([row["count_error"] for row in group]),
            "valid_count_error": _errors([row["valid_count_error"] for row in group]),
        })
    return summary


def evaluate(document, root, split="test", threshold=0.5, tolerance=2.0):
    if split not in {"test", "tune", "reference"}:
        raise BenchError("evaluation split must be test, tune, or reference")
    if not 0 < threshold <= 1 or not math.isfinite(tolerance) or tolerance < 0:
        raise BenchError("require 0 < matching IoU <= 1 and finite boundary tolerance >= 0")
    root = root.resolve()
    audit, shapes = audit_lineage(document, root)
    if audit["status"] != "passed":
        return {"status": "lineage_failed", "split": split, "lineage_audit": audit}
    samples = [sample for sample in document["samples"] if sample["split"] == split]
    if not samples:
        raise BenchError(f"manifest has no samples in requested split: {split}")
    if not document.get("run_id"):
        raise BenchError("evaluation requires run_id to identify the frozen prediction run")
    fraction_classes = set(document.get("damage_fraction_classes", []))
    labels = sorted(fraction_classes | {
        label for sample in samples for leaf in sample["leaves"]
        for label in leaf.get("reference", {}).get("damage", {})
    })
    detections, rows = [], []
    for sample in samples:
        detection, sample_rows = _score_sample(
            root, sample, shapes[sample["id"]], labels, fraction_classes, threshold, tolerance
        )
        detections.append(detection)
        rows.extend(sample_rows)
    return {
        "status": "scored", "schema_version": 1, "run_id": document["run_id"], "split": split,
        "independence_certified": False,
        "settings": {
            "match_iou": threshold, "boundary_tolerance_px": tolerance,
            "damage_fraction_classes": sorted(fraction_classes),
        },
        "lineage_audit": audit,
        "instance_results": detections, "stage_results": rows,
        "instance_summary": _detection_summary(detections), "stage_summary": _stage_summary(rows),
        "acceptance": acceptance_summary(rows),
    }
