"""Held-out evaluation. This module never writes model weights or chooses a checkpoint."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve
from tqdm import tqdm

from .annotations import load_mask, load_rgb, save_mask
from .data import resize_pair, to_model_tensors
from .errors import PipelineStop
from .figures import (
    plot_bland_altman,
    plot_confusion,
    plot_examples,
    plot_metric_intervals,
    plot_predicted_observed,
)
from .io_utils import read_csv, read_json, sha256_file, write_csv, write_json
from .metrics import (
    boundary_f_score,
    clustered_bootstrap_statistic,
    confusion_from_masks,
    damage_percent,
    error_summary,
    hd95,
    lins_ccc,
    nanmean,
    per_image_scores,
)
from .modeling import build_unet, load_checkpoint
from .training import resolve_device

SCORE_FIELDS = ["iou", "dice", "precision", "recall", "specificity"]


def open_evaluation_lock(lock_path, checkpoint_path):
    digest = sha256_file(checkpoint_path)
    if lock_path.exists():
        previous = read_json(lock_path)
        if previous.get("checkpoint_sha256") != digest:
            raise PipelineStop("The evaluated checkpoint changed after the held-out data were opened.")
        return previous
    payload = {"status": "STARTED", "checkpoint_sha256": digest, "checkpoint": str(checkpoint_path)}
    write_json(lock_path, payload)
    return payload


def _predict(model, image, image_size, device):
    resized, _unused = resize_pair(image, np.zeros(image.shape[:2], dtype=np.uint8), image_size)
    tensor, _mask = to_model_tensors(resized, np.zeros((image_size, image_size), dtype=np.uint8))
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(device))
        probabilities = torch.nn.functional.softmax(logits, dim=1)[0].detach().cpu().numpy()
        prediction = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    return prediction, probabilities


def _native_prediction(prediction, width, height):
    return np.asarray(
        Image.fromarray(prediction, mode="L").resize((int(width), int(height)), Image.Resampling.NEAREST)
    )


def _score_pair(truth, prediction, record, grid):
    scores, confusion = per_image_scores(truth, prediction)
    row = {
        "record_id": record["record_id"],
        "group_id": record["group_id"],
        "leaf_id": record["leaf_id"],
        "species": record.get("species", ""),
        "split": record["split"],
        "grid": grid,
        "observed_damage_percent": damage_percent(truth),
        "predicted_damage_percent": damage_percent(prediction),
    }
    for score in scores:
        prefix = f"class_{score['class_id']}"
        for field in SCORE_FIELDS:
            row[f"{prefix}_{field}"] = score[field]
        row[f"{prefix}_support"] = score["support_pixels"]
    for class_id, name in ((1, "damage"), (2, "frass")):
        row[f"{name}_boundary_f"] = boundary_f_score(truth == class_id, prediction == class_id, tolerance_px=2)
        row[f"{name}_hd95"] = hd95(truth == class_id, prediction == class_id)
    return row, confusion


def evaluate_records(model, records, device, image_size, prediction_dir, pixel_limit, seed):
    rows = []
    confusion = {"model_grid": np.zeros((4, 4), dtype=np.int64), "native_grid": np.zeros((4, 4), dtype=np.int64)}
    probability_store = {1: [], 2: []}
    label_store = {1: [], 2: []}
    rng = np.random.default_rng(int(seed))
    examples = []
    for record in tqdm(records, desc=f"evaluate {records[0]['split'] if records else 'empty'}"):
        image = load_rgb(record["image_path"])
        truth_native = load_mask(record["mask_path"])
        if truth_native.shape[:2] != image.shape[:2]:
            raise PipelineStop(f"Ground truth shape differs from image for {record['record_id']}.")
        prediction_grid, probabilities = _predict(model, image, image_size, device)
        _unused_image, truth_grid = resize_pair(image, truth_native, image_size)
        prediction_native = _native_prediction(prediction_grid, image.shape[1], image.shape[0])
        prediction_path = prediction_dir / record["split"] / f"{record['record_id']}.png"
        save_mask(prediction_path, prediction_native)
        for grid, truth, prediction in (
            ("model_grid", truth_grid, prediction_grid),
            ("native_grid", truth_native, prediction_native),
        ):
            row, matrix = _score_pair(truth, prediction, record, grid)
            rows.append(row)
            confusion[grid] += matrix
        for class_id in (1, 2):
            labels = (truth_grid.reshape(-1) == class_id).astype(np.uint8)
            scores = probabilities[class_id].reshape(-1)
            if labels.size > int(pixel_limit):
                chosen = rng.choice(labels.size, size=int(pixel_limit), replace=False)
                labels = labels[chosen]
                scores = scores[chosen]
            label_store[class_id].append(labels)
            probability_store[class_id].append(scores)
        native_row = rows[-1]
        examples.append(
            {
                **record,
                "prediction_path": str(prediction_path),
                "absolute_error": (
                    abs(float(native_row["predicted_damage_percent"]) - float(native_row["observed_damage_percent"]))
                    if np.isfinite(native_row["predicted_damage_percent"])
                    and np.isfinite(native_row["observed_damage_percent"])
                    else -1.0
                ),
            }
        )
    curves = {}
    for class_id in (1, 2):
        if not label_store[class_id]:
            continue
        labels = np.concatenate(label_store[class_id])
        scores = np.concatenate(probability_store[class_id])
        curves[class_id] = _average_precision(labels, scores)
    return rows, confusion, curves, examples


def _average_precision(labels, scores):
    if len(np.unique(labels)) < 2:
        return {"status": "UNDEFINED", "average_precision": None}
    precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label=1)
    return {
        "status": "PASS",
        "average_precision": float(average_precision_score(labels, scores, pos_label=1)),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "thresholds": thresholds.tolist(),
    }


def _column_stats(rows, column, seed, n_boot):
    values = np.asarray([float(row[column]) if row[column] != "" else np.nan for row in rows], dtype=np.float64)
    groups = [row["group_id"] for row in rows]
    return clustered_bootstrap_statistic(values, groups, nanmean, seed, n_boot=n_boot)


def summarize_split(rows, seed, n_boot):
    native = [row for row in rows if row["grid"] == "native_grid"]
    model_grid = [row for row in rows if row["grid"] == "model_grid"]
    metrics = {}
    for label, column, source in (
        ("native_damage_iou", "class_1_iou", native),
        ("native_damage_dice", "class_1_dice", native),
        ("native_frass_iou", "class_2_iou", native),
        ("native_frass_dice", "class_2_dice", native),
        ("model_grid_damage_iou", "class_1_iou", model_grid),
        ("model_grid_frass_iou", "class_2_iou", model_grid),
    ):
        metrics[label] = _column_stats(source, column, seed, n_boot)
        metrics[label]["n_images"] = len(source)
        metrics[label]["n_defined"] = int(np.isfinite([row[column] for row in source]).sum())
    observed = [row["observed_damage_percent"] for row in native]
    predicted = [row["predicted_damage_percent"] for row in native]
    metrics["damage_percent"] = error_summary(observed, predicted)
    metrics["damage_percent_mae"] = clustered_bootstrap_statistic(
        np.abs(np.asarray(predicted, dtype=np.float64) - np.asarray(observed, dtype=np.float64)),
        [row["group_id"] for row in native],
        nanmean,
        seed + 1,
        n_boot=n_boot,
    )
    metrics["damage_percent_ccc"] = clustered_bootstrap_statistic(
        np.column_stack([observed, predicted]),
        [row["group_id"] for row in native],
        lambda sample: lins_ccc(sample[:, 0], sample[:, 1]),
        seed + 2,
        n_boot=n_boot,
    )
    return metrics


def _normalize_confusion(matrix):
    output = matrix.astype(np.float64)
    for index in range(output.shape[0]):
        total = output[index].sum()
        if total > 0:
            output[index] /= total
    return output


def evaluate_checkpoint(config, output_dir, checkpoint_path):
    lock_path = output_dir / "locks" / "evaluation_opened.json"
    open_evaluation_lock(lock_path, checkpoint_path)
    leakage = read_json(output_dir / "locks" / "leakage_audit.json")
    if leakage.get("status") != "PASS":
        raise PipelineStop("Evaluation is blocked because the leakage audit did not pass.")
    device = resolve_device(config["device"])
    model = build_unet(
        config["model"]["encoder_name"],
        None,
        config["model"]["in_channels"],
        config["model"]["classes"],
    )
    payload = load_checkpoint(checkpoint_path, device)
    model.load_state_dict(payload["model_state"])
    model = model.to(device).eval()
    synthetic, _fields = read_csv(output_dir / "manifests" / "synthetic_manifest.csv")
    leaves, _fields = read_csv(output_dir / "manifests" / "leaf_split_manifest.csv")
    external, _fields = read_csv(output_dir / "manifests" / "external_manifest.csv")
    real = [row for row in leaves if row["mask_path"]]
    groups = {
        "synthetic_test": [row for row in synthetic if row["split"] == "test"],
        "real_test": [row for row in real if row["split"] == "test"],
        "external": external,
    }
    all_rows = []
    summaries = {}
    prediction_dir = output_dir / "evaluation" / "predictions"
    for name, records in groups.items():
        if not records:
            raise PipelineStop(f"Evaluation group {name} has no images.")
        rows, confusion, curves, examples = evaluate_records(
            model,
            records,
            device,
            int(config["model"]["image_size"]),
            prediction_dir,
            int(config["evaluation"]["pixels_per_image"]),
            int(config["seed"]) + 1000,
        )
        all_rows.extend(rows)
        summary = summarize_split(rows, int(config["seed"]) + 2000, int(config["evaluation"]["bootstrap_replicates"]))
        summary["average_precision"] = {str(key): _curve_summary(value) for key, value in curves.items()}
        summary["n_groups"] = len({row["group_id"] for row in records})
        summaries[name] = summary
        normalized = _normalize_confusion(confusion["native_grid"])
        np.save(output_dir / "evaluation" / f"{name}_confusion_native.npy", confusion["native_grid"])
        plot_confusion(normalized, output_dir / "figures" / f"{name}_confusion.png")
        native_rows = [row for row in rows if row["grid"] == "native_grid"]
        plot_predicted_observed(
            [row["observed_damage_percent"] for row in native_rows],
            [row["predicted_damage_percent"] for row in native_rows],
            output_dir / "figures" / f"{name}_damage_percent.png",
        )
        plot_bland_altman(
            [row["observed_damage_percent"] for row in native_rows],
            [row["predicted_damage_percent"] for row in native_rows],
            output_dir / "figures" / f"{name}_bland_altman.png",
        )
        ranked = sorted(examples, key=lambda item: item["absolute_error"], reverse=True)
        plot_examples(ranked[:8], output_dir / "figures" / f"{name}_failures.png")
        plot_examples(examples[:8], output_dir / "figures" / f"{name}_examples.png")
        _write_pr_curve(curves, output_dir / "tables" / f"{name}_precision_recall.csv")
    write_csv(output_dir / "tables" / "per_image_metrics.csv", all_rows, list(all_rows[0].keys()))
    status = _completion_status(summaries)
    result = {
        "status": status,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "primary_grid": "native_grid",
        "checkpoint_selection_grid": "model_grid",
        "damage_percent_definition": "100 * damage / (damage + frass + undamaged)",
        "splits": summaries,
        "executed": True,
    }
    write_json(output_dir / "evaluation" / "metrics.json", _clean(result))
    _write_metric_table(summaries, output_dir / "tables" / "summary_metrics.csv")
    plot_metric_intervals(_interval_rows(summaries), output_dir / "figures" / "summary_intervals.png")
    lock = read_json(lock_path)
    lock["status"] = "COMPLETE"
    write_json(lock_path, lock)
    if status != "COMPLETE":
        raise PipelineStop(
            "Evaluation files were written, but the result is not complete enough to quote in the manuscript.",
            report={"status": status},
        )
    return result


def _curve_summary(curve):
    return {"status": curve["status"], "average_precision": curve["average_precision"]}


def _write_pr_curve(curves, path):
    rows = []
    for class_id, curve in curves.items():
        if curve["status"] != "PASS":
            continue
        for precision, recall in zip(curve["precision"], curve["recall"]):
            rows.append({"class_id": class_id, "precision": precision, "recall": recall})
    if rows:
        write_csv(path, rows, ["class_id", "precision", "recall"])


def _completion_status(summaries):
    for name, summary in summaries.items():
        if summary["n_groups"] < 2:
            return "INCOMPLETE_TOO_FEW_GROUPS"
        for key in ("native_damage_iou", "native_frass_iou", "native_damage_dice", "native_frass_dice"):
            estimate = summary[key]["estimate"]
            if estimate is None or summary[key]["ci_low"] is None or summary[key]["ci_high"] is None:
                return "INCOMPLETE_INTERVAL"
    return "COMPLETE"


def _interval_rows(summaries):
    rows = []
    for split_name, summary in summaries.items():
        for key in ("native_damage_iou", "native_damage_dice", "native_frass_iou", "native_frass_dice"):
            item = summary[key]
            rows.append(
                {
                    "label": f"{split_name} {key}",
                    "estimate": item["estimate"],
                    "ci_low": item["ci_low"],
                    "ci_high": item["ci_high"],
                }
            )
    return rows


def _write_metric_table(summaries, path):
    rows = []
    for split_name, summary in summaries.items():
        for key, value in summary.items():
            if not isinstance(value, dict) or "estimate" not in value:
                continue
            rows.append(
                {
                    "split": split_name,
                    "metric": key,
                    "estimate": value["estimate"],
                    "ci_low": value["ci_low"],
                    "ci_high": value["ci_high"],
                    "n_groups": value.get("n_groups", summary.get("n_groups", "")),
                    "n_images": value.get("n_images", ""),
                }
            )
    write_csv(
        path,
        rows,
        ["split", "metric", "estimate", "ci_low", "ci_high", "n_groups", "n_images"],
    )


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value
