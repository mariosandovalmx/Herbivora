"""Blue-circle calibration policy and per-photo records."""
from __future__ import annotations

import json
import math
from pathlib import Path

SCALE_MODES = {"none": "No Scale", "blue": "Blue Circle / Scale", "mixed": "Mixed Batch"}
MEASUREMENT_OUTPUTS = {
    "none": "Herbivory (%)",
    "blue": "Herbivory (%) + calibrated areas (cm²)",
    "mixed": "Herbivory (%) + calibrated areas (cm²) when available",
}
MIXED_BATCH_WARNING = (
    "Your dataset may contain photos with and without a scale. Herbivory (%) will be calculated "
    "for every successfully analyzed photo. Area (cm²) will be available only where calibration "
    "succeeds. For easier quality control, we recommend separating photos with and without a scale "
    "into different folders. You can continue with this mixed batch."
)
IMAGE_PROVENANCE_FIELDS = ("source_filename", "source_relative_path", "species", "acquisition_type")
REPORT_FIELDS = (*IMAGE_PROVENANCE_FIELDS, "project_scale_mode")
CALIBRATION_FIELDS = ("calibration_status", "calibration_source", "calibration_diameter_mm", "calibration_reason")
CALIBRATION_LABELS = {
    "calibrated": "Calibrated",
    "no_scale": "No scale",
    "review": "Review scale",
    "not_requested": "Uncalibrated",
    "not_detected": "No scale detected",
    "failed": "Scale detection failed",
    "invalid": "Invalid or ambiguous scale",
    "unknown": "Calibration not recorded",
}


def positive_number(value):
    try:
        value = float(str(value).strip().replace(",", "."))
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def calibration_record(status, source="", diameter=None, reason="", factor=None):
    return dict(zip(CALIBRATION_FIELDS, (status, source, diameter, reason)),
                scale_cm2_per_px=factor)


def calibration_status(record):
    return record.get("calibration_status") or (
        "calibrated" if positive_number(record.get("scale_cm2_per_px")) else "unknown"
    )


def calibration_label(record):
    status = calibration_status(record)
    label = CALIBRATION_LABELS.get(status, status)
    diameter = positive_number(record.get("calibration_diameter_mm"))
    if status == "calibrated" and diameter:
        label += f" · {diameter:g} mm"
    reason = record.get("calibration_reason")
    return f"{label} · {reason}" if reason else label
