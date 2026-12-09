"""Versioned label, checkpoint, and measurement contract for damage analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEGACY_SCHEMA = "legacy-v1"
DAMAGE_SCHEMA = "damage-v2"
DAMAGE_SCHEMAS = (LEGACY_SCHEMA, DAMAGE_SCHEMA)
DAMAGE_ENCODER = "resnet34"
DEFAULT_INPUT_SIZE = 1024
IGNORE_ID = 255


@dataclass(frozen=True)
class DamageLabel:
    id: int
    name: str
    definition: str


LABELS = (
    DamageLabel(0, "background", "Background or substrate; inside the ROI this is unassigned leaf area."),
    DamageLabel(1, "chewing_tissue_loss", "Chewing or tissue loss attributable to chewing; not every hole."),
    DamageLabel(2, "frass", "Visible frass; do not infer missing tissue beneath it."),
    DamageLabel(3, "undamaged_tissue", "Visible tissue with no annotated damage."),
    DamageLabel(4, "mine", "Diagnostic leaf mine, such as a gallery or blotch with evidence of mining."),
    DamageLabel(5, "necrosis", "Necrotic tissue without diagnostic evidence of its cause."),
    DamageLabel(6, "tear", "Visible tear or split; the cause is not inferred from its appearance."),
)
CLASS_NAMES = tuple(label.name for label in LABELS)
LESION_IDS = (1, 4, 5, 6)


def valid_input_size(size: object) -> bool:
    return type(size) is int and size >= 64 and size % 32 == 0


def checkpoint_header(input_size: int) -> dict:
    if not valid_input_size(input_size):
        raise ValueError("Damage model input size must be a multiple of 32 and at least 64.")
    return {
        "damage_schema": DAMAGE_SCHEMA,
        "class_names": list(CLASS_NAMES),
        "encoder_name": DAMAGE_ENCODER,
        "input_size": input_size,
    }


def validate_checkpoint(checkpoint: object) -> int:
    """Reject ambiguous, unversioned, or incompatible extended-model weights."""
    if not isinstance(checkpoint, dict) or checkpoint.get("damage_schema") != DAMAGE_SCHEMA:
        raise ValueError(f"{DAMAGE_SCHEMA} requires a versioned checkpoint from train_damage.py.")
    expected = checkpoint_header(checkpoint.get("input_size"))
    for key in ("class_names", "encoder_name"):
        if checkpoint.get(key) != expected[key]:
            raise ValueError(f"Checkpoint {key} does not match the {DAMAGE_SCHEMA} contract.")
    if not isinstance(checkpoint.get("model_state"), dict) or not checkpoint["model_state"]:
        raise ValueError("Checkpoint is missing model_state.")
    return expected["input_size"]


def primary_class_ids(
    include_mines: bool, *, include_necrosis: bool = False, include_tears: bool = False,
) -> tuple[int, ...]:
    optional = ((4, include_mines), (5, include_necrosis), (6, include_tears))
    return (1, *(label for label, include in optional if include))


def clip_class_mask(prediction: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Return a lossless indexed class mask; 255 means outside the measurement ROI."""
    if prediction.shape != roi.shape or roi.ndim != 2:
        raise ValueError("Damage prediction and ROI must have the same two-dimensional shape.")
    pixels = prediction[roi]
    if not np.issubdtype(pixels.dtype, np.integer) or np.any((pixels < 0) | (pixels >= len(LABELS))):
        raise ValueError(f"Prediction contains labels outside {DAMAGE_SCHEMA}.")
    result = np.full(roi.shape, IGNORE_ID, dtype=np.uint8)
    result[roi] = pixels
    return result


def damage_export_fields(*, include_cm2: bool) -> list[str]:
    fields = ["damage_schema", "model_primary_included_classes"]
    for prefix in ("model_primary_damage", *(f"class_{label.name}" for label in LABELS)):
        fields.extend((f"{prefix}_px", f"{prefix}_pct"))
        if include_cm2:
            fields.append(f"{prefix}_cm2")
    return fields


def damage_export_values(
    class_mask: np.ndarray, *, include_mines: bool, scale_cm2_per_px: float | None,
    include_necrosis: bool = False, include_tears: bool = False,
) -> dict:
    """Describe the model-only class areas; all percentages use the same ROI denominator."""
    pixels = class_mask[class_mask != IGNORE_ID]
    counts = np.bincount(pixels, minlength=len(LABELS))
    area = pixels.size
    included = primary_class_ids(include_mines, include_necrosis=include_necrosis, include_tears=include_tears)
    values = {
        "damage_schema": DAMAGE_SCHEMA,
        "model_primary_included_classes": ";".join(CLASS_NAMES[i] for i in included),
    }

    def add(prefix: str, count: int) -> None:
        values[f"{prefix}_px"] = count
        values[f"{prefix}_pct"] = round(count * 100.0 / area, 3) if area else 0.0
        values[f"{prefix}_cm2"] = (
            round(count * scale_cm2_per_px, 4)
            if scale_cm2_per_px is not None
            else ""
        )

    add("model_primary_damage", sum(int(counts[i]) for i in included))
    for label in LABELS:
        add(f"class_{label.name}", int(counts[label.id]))
    return values
