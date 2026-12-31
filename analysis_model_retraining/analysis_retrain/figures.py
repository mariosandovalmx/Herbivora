"""Figures written from manifests and evaluation tables. No metric is invented."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .constants import CLASS_COLORS, ID_TO_CLASS


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_split_counts(summary, path):
    fig, axis = plt.subplots(figsize=(7, 4))
    splits = ["train", "val", "test"]
    leaves = [summary[split]["n_records"] for split in splits]
    frass = [summary[split]["n_frass_records"] for split in splits]
    positions = np.arange(len(splits))
    axis.bar(positions - 0.18, leaves, width=0.36, label="Records")
    axis.bar(positions + 0.18, frass, width=0.36, label="Records with frass")
    axis.set_xticks(positions, splits)
    axis.set_ylabel("Count")
    axis.set_title(summary["title"])
    axis.legend()
    _save(fig, path)


def plot_learning_curve(rows, path):
    if not rows:
        raise ValueError("No history rows are available.")
    epochs = [int(row["epoch"]) for row in rows]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, [row["train_loss"] for row in rows], label="Training loss")
    axis.plot(epochs, [row["val_loss"] for row in rows], label="Validation loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title(Path(path).stem.replace("_", " "))
    axis.legend()
    _save(fig, path)


def plot_metric_intervals(table, path):
    def _finite(value):
        if value is None:
            return np.nan
        return float(value)

    labels = [row["label"] for row in table]
    estimates = [_finite(row["estimate"]) for row in table]
    lows = [_finite(row["ci_low"]) for row in table]
    highs = [_finite(row["ci_high"]) for row in table]
    positions = np.arange(len(labels))
    yerr = np.vstack(
        [
            np.where(np.isfinite(lows), np.asarray(estimates) - np.asarray(lows), np.nan),
            np.where(np.isfinite(highs), np.asarray(highs) - np.asarray(estimates), np.nan),
        ]
    )
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.errorbar(positions, estimates, yerr=yerr, fmt="o", capsize=4)
    axis.set_xticks(positions, labels, rotation=30, ha="right")
    axis.set_ylabel("Estimate")
    axis.set_title("Per-image metrics with clustered 95% intervals")
    _save(fig, path)


def plot_confusion(confusion, path):
    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(confusion, vmin=0, vmax=1)
    axis.set_xticks(range(4), [ID_TO_CLASS[item] for item in range(4)], rotation=30, ha="right")
    axis.set_yticks(range(4), [ID_TO_CLASS[item] for item in range(4)])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Ground truth")
    axis.set_title("Row-normalized confusion")
    fig.colorbar(image, ax=axis, fraction=0.046)
    _save(fig, path)


def plot_predicted_observed(observed, predicted, path):
    fig, axis = plt.subplots(figsize=(5, 5))
    axis.scatter(observed, predicted, s=18)
    finite = np.isfinite(observed) & np.isfinite(predicted)
    if int(finite.sum()) > 0:
        low = float(min(np.min(observed[finite]), np.min(predicted[finite])))
        high = float(max(np.max(observed[finite]), np.max(predicted[finite])))
        axis.plot([low, high], [low, high])
    axis.set_xlabel("Observed damage (%)")
    axis.set_ylabel("Predicted damage (%)")
    axis.set_title("Damage percentage")
    _save(fig, path)


def plot_bland_altman(observed, predicted, path):
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    mean = (observed[valid] + predicted[valid]) / 2.0
    delta = predicted[valid] - observed[valid]
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.scatter(mean, delta, s=18)
    if delta.size:
        bias = float(np.mean(delta))
        sd = float(np.std(delta, ddof=1)) if delta.size > 1 else np.nan
        axis.axhline(bias)
        if np.isfinite(sd):
            axis.axhline(bias + 1.96 * sd, linestyle="--")
            axis.axhline(bias - 1.96 * sd, linestyle="--")
    axis.set_xlabel("Mean of observed and predicted damage (%)")
    axis.set_ylabel("Predicted minus observed (percentage points)")
    axis.set_title("Bland-Altman")
    _save(fig, path)


def colorize_mask(mask):
    output = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in CLASS_COLORS.items():
        output[mask == class_id] = color
    return output


def plot_examples(records, path, max_items=8):
    chosen = list(records)[: int(max_items)]
    if not chosen:
        return
    fig, axes = plt.subplots(len(chosen), 4, figsize=(10, 2.4 * len(chosen)))
    if len(chosen) == 1:
        axes = np.asarray([axes])
    for row, record in enumerate(chosen):
        image = np.asarray(Image.open(record["image_path"]).convert("RGB"))
        truth = np.asarray(Image.open(record["mask_path"]))
        prediction = np.asarray(Image.open(record["prediction_path"]))
        error = np.zeros((*truth.shape, 3), dtype=np.uint8)
        error[truth != prediction] = (255, 220, 0)
        panels = [image, colorize_mask(truth), colorize_mask(prediction), error]
        titles = ["Image", "Ground truth", "Prediction", "Mismatch"]
        for column, panel in enumerate(panels):
            axes[row, column].imshow(panel)
            axes[row, column].axis("off")
            if row == 0:
                axes[row, column].set_title(titles[column])
    _save(fig, path)


def plot_class_balance(rows, path):
    fig, axis = plt.subplots(figsize=(7, 4))
    names = [row["split"] for row in rows]
    axis.bar(names, [row["damage_pixels"] for row in rows], label="Damage")
    axis.bar(names, [row["frass_pixels"] for row in rows], bottom=[row["damage_pixels"] for row in rows], label="Frass")
    axis.set_ylabel("Pixels")
    axis.set_title("Labeled pixels by split")
    axis.legend()
    _save(fig, path)
