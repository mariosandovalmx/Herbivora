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

# Separate from the published four-class model and from the unused seven-class
# damage-v2 endpoint. This schema is not a GUI default.
ANALYSIS_SCHEMA = "analysis-v6"
ANALYSIS_LABELS = (
    DamageLabel(0, "background", "Uniform white background outside the leaf."),
    DamageLabel(1, "marginal_damage", "Missing tissue inside an independently reconstructed expected contour."),
    DamageLabel(2, "lamina_damage", "Tissue loss enclosed by remaining leaf tissue, not open to the expected margin."),
    DamageLabel(3, "necrotic_damage", "Necrotic tissue whose cause is not inferred from color alone."),
    DamageLabel(4, "frass_or_dirt", "Visible frass or dirt. Do not infer missing tissue beneath it."),
    DamageLabel(5, "undamaged_leaf", "Visible leaf tissue with no annotated damage."),
)
ANALYSIS_CLASS_NAMES = tuple(label.name for label in ANALYSIS_LABELS)
ANALYSIS_LESION_IDS = (1, 2, 3, 4)
ANALYSIS_IGNORE_ID = 255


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


def analysis_checkpoint_header(input_size: int) -> dict:
    if not valid_input_size(input_size):
        raise ValueError("Analysis model input size must be a multiple of 32 and at least 64.")
    return {
        "damage_schema": ANALYSIS_SCHEMA,
        "class_names": list(ANALYSIS_CLASS_NAMES),
        "encoder_name": DAMAGE_ENCODER,
        "input_size": input_size,
        "ignore_id": ANALYSIS_IGNORE_ID,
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

# The deployed rose checkpoint and the retraining checkpoint use different
# class orders. Read the names attached to the weights rather than assigning IDs.
ANALYSIS_REPORT_GROUPS = ("marginal_damage", "lamina_damage", "necrotic_damage")
ANALYSIS_DAMAGE_GROUPS = ("damage", *ANALYSIS_REPORT_GROUPS)
ANALYSIS_HERBIVORY_GROUPS = ("marginal_damage", "lamina_damage")
# Orange, blue and reddish purple from the Okabe–Ito palette.
ANALYSIS_COLORS = {
    "damage": (220, 50, 50),
    "marginal_damage": (230, 159, 0),
    "lamina_damage": (0, 114, 178),
    "necrotic_damage": (204, 121, 167),
}
_ANALYSIS_ALIASES = {
    "marginal": "marginal_damage",
    "margin_damage": "marginal_damage",
    "lamina": "lamina_damage",
    "necrosis": "necrotic_damage",
    "undamaged": "undamaged_leaf",
    "undamaged_tissue": "undamaged_leaf",
    "frass": "frass_or_dirt",
    "rust": "necrotic_damage",
    "leaf_rust": "necrotic_damage",
    "roya": "necrotic_damage",
}


def analysis_checkpoint_contract(checkpoint: dict) -> tuple[str, int, tuple[str, ...]]:
    names = checkpoint.get("class_names")
    if not isinstance(names, (list, tuple)) or len(names) != len(ANALYSIS_LABELS):
        raise ValueError("Six-class analysis requires six ordered class names in the checkpoint.")
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("The checkpoint contains invalid class names.")
    keys = tuple("_".join(name.strip().lower().replace("-", " ").replace("_", " ").split())
                 for name in names)
    groups = tuple(_ANALYSIS_ALIASES.get(key, key) for key in keys)
    allowed = {"background", "undamaged_leaf", "frass_or_dirt", *ANALYSIS_DAMAGE_GROUPS}
    if len(set(groups)) != len(groups) or not set(groups) <= allowed or not (
        set(groups) & set(ANALYSIS_DAMAGE_GROUPS)
    ):
        raise ValueError(f"Unsupported or ambiguous six-class labels: {', '.join(names)}")
    size = checkpoint.get("input_size", checkpoint.get("image_size"))
    encoder = checkpoint.get("encoder_name", checkpoint.get("encoder"))
    if not valid_input_size(size) or not isinstance(encoder, str) or not encoder.strip():
        raise ValueError("The six-class checkpoint must specify a valid encoder and input size.")
    if not isinstance(checkpoint.get("model_state"), dict) or not checkpoint["model_state"]:
        raise ValueError("The six-class checkpoint is missing model_state.")
    return encoder, size, groups


def analysis_export_fields(*, include_cm2: bool) -> list[str]:
    units = ("px", "pct", "cm2") if include_cm2 else ("px", "pct")
    return ["damage_schema",
            *(f"{group}_{unit}" for group in ("herbivory", *ANALYSIS_REPORT_GROUPS) for unit in units)]


def analysis_measurements(prediction, roi, groups, scale_cm2_per_px):
    pixels = prediction[roi]
    if np.any((pixels < 0) | (pixels >= len(groups))):
        raise ValueError("Prediction contains classes outside the six-class checkpoint.")
    counts = dict(zip(groups, np.bincount(pixels, minlength=len(groups))))
    area = int(roi.sum())
    values = {"damage_schema": ANALYSIS_SCHEMA}
    for group in ANALYSIS_REPORT_GROUPS:
        count = counts.get(group)
        values[f"{group}_px"] = "" if count is None else int(count)
        values[f"{group}_pct"] = "" if count is None else (
            round(int(count) * 100.0 / area, 3) if area else 0.0
        )
        values[f"{group}_cm2"] = "" if count is None or scale_cm2_per_px is None else round(
            int(count) * scale_cm2_per_px, 4)
    primary = analysis_herbivory(values, area, scale_cm2_per_px)
    return {**values, **primary, **{f"damage_{unit}": primary[f"herbivory_{unit}"]
                                  for unit in ("px", "pct", "cm2")}}


def analysis_herbivory(values, leaf_area_px, scale_cm2_per_px=None):
    """Use marginal and lamina pixels over the reconstructed leaf area."""
    count = sum(int(values.get(f"{group}_px") or 0) for group in ANALYSIS_HERBIVORY_GROUPS)
    area = int(leaf_area_px or 0)
    if scale_cm2_per_px is not None:
        cm2 = round(count * scale_cm2_per_px, 4)
    elif values.get("herbivory_cm2") not in (None, ""):
        cm2 = values["herbivory_cm2"]
    elif any(values.get(f"{group}_cm2") not in (None, "") for group in ANALYSIS_HERBIVORY_GROUPS):
        cm2 = round(sum(float(values.get(f"{group}_cm2") or 0) for group in ANALYSIS_HERBIVORY_GROUPS), 4)
    else:
        cm2 = ""
    return {"herbivory_px": count, "herbivory_pct": round(100.0 * count / area, 3) if area else 0.0,
            "herbivory_cm2": cm2}


def compose_analysis_rgb(rgb, class_mask, groups):
    result = rgb.copy()
    for index, group in enumerate(groups):
        if group in ANALYSIS_COLORS:
            selected = class_mask == index
            result[selected] = (0.30 * result[selected] + 0.70 * np.array(ANALYSIS_COLORS[group])).astype(np.uint8)
    return result
