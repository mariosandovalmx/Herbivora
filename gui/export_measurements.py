"""Build and write Analysis measurement tables for statistical export."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from damage_classes import DAMAGE_SCHEMA, damage_export_fields

# Keep in sync with analyze_leaves.DAMAGE_PCT_DECIMALS
_DAMAGE_PCT_DECIMALS = 3


def _round_damage_pct(pct: float) -> float:
    return round(float(pct), _DAMAGE_PCT_DECIMALS)


_PCT_FIELDS = [
    "image_name",
    "leaf_area_px",
    "damage_px",
    "undamaged_px",
    "damage_pct",
    "undamaged_pct",
]

_CM2_FIELDS = [
    "scale_cm2_per_px",
    "leaf_area_cm2",
    "damage_cm2",
    "undamaged_cm2",
]

# Same names as validation/README.md. Percent and cm² use the intact leaf area.
_LOSS_CLASSES = ("marginal_loss", "internal_loss")


def _stem_from_image_name(image_name: str) -> str:
    return Path(image_name).stem


def _load_meta(analyzed_dir: Path, image_name: str) -> dict | None:
    meta_path = analyzed_dir / f"{_stem_from_image_name(image_name)}_meta.json"
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _safe_float(value, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default: int = 0) -> int:
    f = _safe_float(value, None)
    if f is None:
        return default
    return int(round(f))


def _loss_fields(*, include_cm2: bool) -> list[str]:
    fields: list[str] = []
    for name in _LOSS_CLASSES:
        fields.extend((f"{name}_px", f"{name}_pct"))
        if include_cm2:
            fields.append(f"{name}_cm2")
    return fields


def _recorded_loss_px(meta: dict | None, raw: dict, name: str) -> int | None:
    key = f"{name}_px"
    if meta is not None and meta.get(key) not in (None, ""):
        return _safe_int(meta.get(key), 0)
    if raw.get(key) not in (None, ""):
        return _safe_int(raw.get(key), 0)
    return None


def build_measurement_rows(
    analyzed_dir: Path,
    *,
    include_cm2: bool,
) -> list[dict]:
    """Read results.csv (+ optional *_meta.json) into export rows."""
    analyzed_dir = Path(analyzed_dir)
    csv_path = analyzed_dir / "results.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"No results.csv found in {analyzed_dir}")

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)

    rows: list[dict] = []
    for raw in raw_rows:
        image_name = (raw.get("image_name") or "").strip()
        if not image_name:
            continue

        meta = _load_meta(analyzed_dir, image_name)
        versioned = raw.get("damage_schema") == DAMAGE_SCHEMA

        if meta is not None:
            leaf_area_px = _safe_int(meta.get("leaf_area_px"), 0)
            damage_px = _safe_int(meta.get("damage_px"), 0)
            damage_pct = _safe_float(meta.get("damage_pct"), 0.0) or 0.0
            scale = _safe_float(meta.get("scale_cm2_per_px"), None)
        else:
            # Fallback from summary CSV (schema varies by analysis mode)
            leaf_area_px = _safe_int(raw.get("leaf_area_px"), 0)
            damage_pct = _safe_float(raw.get("damage_pct"), None)
            scale = None
            damage_px = _safe_int(raw.get("damage_px"), 0)
            if damage_pct is None:
                damage_pct = 0.0
            # Older results.csv stored only the percentage.
            if (
                not versioned
                and raw.get("damage_px") in (None, "")
                and leaf_area_px > 0
                and damage_pct is not None
            ):
                damage_px = int(round(leaf_area_px * float(damage_pct) / 100.0))
            if scale is None:
                scale = _safe_float(raw.get("scale_cm2_per_px"), None)
            if scale is None and leaf_area_px > 0:
                leaf_cm2 = _safe_float(raw.get("leaf_area_cm2"), None)
                if leaf_cm2 is not None and leaf_cm2 > 0:
                    scale = leaf_cm2 / leaf_area_px

        if versioned:
            # The complement of primary damage can include mines, necrosis, tears,
            # frass, and background. Only the explicit healthy-tissue class is undamaged.
            undamaged_px = _safe_int(raw.get("class_undamaged_tissue_px"))
            undamaged_pct = _safe_float(raw.get("class_undamaged_tissue_pct"), 0.0)
        else:
            undamaged_px = max(0, leaf_area_px - damage_px)
            undamaged_pct = _round_damage_pct(max(0.0, 100.0 - float(damage_pct)))
        damage_pct = _round_damage_pct(float(damage_pct))

        row: dict = {
            "image_name": image_name,
            "leaf_area_px": leaf_area_px,
            "damage_px": damage_px,
            "undamaged_px": undamaged_px,
            "damage_pct": damage_pct,
            "undamaged_pct": undamaged_pct,
        }

        if include_cm2 and scale is not None and scale > 0:
            leaf_cm2 = leaf_area_px * scale
            damage_cm2 = damage_px * scale
            undamaged_cm2 = undamaged_px * scale
            # Prefer CSV cm² when present (already rounded by pipeline)
            csv_leaf_cm2 = _safe_float(raw.get("leaf_area_cm2"), None)
            csv_damage_cm2 = _safe_float(raw.get("damage_cm2"), None)
            row["scale_cm2_per_px"] = round(scale, 8)
            row["leaf_area_cm2"] = (
                round(csv_leaf_cm2, 4) if csv_leaf_cm2 is not None else round(leaf_cm2, 4)
            )
            row["damage_cm2"] = (
                round(csv_damage_cm2, 4) if csv_damage_cm2 is not None else round(damage_cm2, 4)
            )
            row["undamaged_cm2"] = round(undamaged_cm2, 4)
        elif include_cm2:
            # Mode asked for cm² but this leaf has no scale — leave blanks
            row["scale_cm2_per_px"] = ""
            row["leaf_area_cm2"] = ""
            row["damage_cm2"] = ""
            row["undamaged_cm2"] = ""

        if versioned:
            # These are model measurements; binary edits update damage_* only.
            for key in damage_export_fields(include_cm2=include_cm2):
                row[key] = raw.get(key) or ""
            if include_cm2 and not row["undamaged_cm2"]:
                for key in ("leaf_area_cm2", "damage_cm2"):
                    row[key] = raw.get(key) or ""
                row["undamaged_cm2"] = raw.get("class_undamaged_tissue_cm2") or ""

        for name in _LOSS_CLASSES:
            px = _recorded_loss_px(meta, raw, name)
            row[f"{name}_px"] = "" if px is None else px
            if px is None:
                row[f"{name}_pct"] = ""
            elif leaf_area_px > 0:
                row[f"{name}_pct"] = _round_damage_pct(px * 100.0 / leaf_area_px)
            else:
                row[f"{name}_pct"] = 0.0
            if include_cm2:
                stored_cm2 = _safe_float(raw.get(f"{name}_cm2"), None)
                if px is not None and scale is not None and scale > 0:
                    row[f"{name}_cm2"] = round(px * scale, 4)
                elif stored_cm2 is not None:
                    row[f"{name}_cm2"] = round(stored_cm2, 4)
                else:
                    row[f"{name}_cm2"] = ""

        rows.append(row)

    rows.sort(key=lambda r: str(r.get("image_name", "")))
    return rows


def measurement_fieldnames(*, include_cm2: bool, include_damage_classes: bool = False) -> list[str]:
    fields = list(_PCT_FIELDS)
    if include_cm2:
        fields.extend(_CM2_FIELDS)
    fields.extend(_loss_fields(include_cm2=include_cm2))
    if include_damage_classes:
        fields.extend(damage_export_fields(include_cm2=include_cm2))
    return fields


def write_measurements(path: Path, rows: list[dict], *, include_cm2: bool) -> None:
    """Write rows to CSV (comma) or TXT (tab) based on file suffix."""
    path = Path(path)
    if not rows:
        raise ValueError("No measurement rows to export.")

    fieldnames = measurement_fieldnames(
        include_cm2=include_cm2,
        include_damage_classes=any(row.get("damage_schema") == DAMAGE_SCHEMA for row in rows),
    )
    delimiter = "\t" if path.suffix.lower() == ".txt" else ","

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter=delimiter,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
