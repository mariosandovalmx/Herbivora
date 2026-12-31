"""Rasterize AnyLabeling polygons without inferring unlabeled classes."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .constants import CLASS_IDS, CLASS_TO_ID, IGNORE_ID
from .errors import PipelineStop


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_annotation(path):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineStop(f"Could not read annotation JSON {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("shapes"), list):
        raise PipelineStop(f"Annotation has no shapes list: {path}")
    return payload


def _canonical_label(label, aliases):
    key = str(label).strip().lower()
    if key not in aliases:
        return None
    return aliases[key]


def rasterize_annotation(annotation, height, width, aliases, draw_order):
    """Draw polygons in the configured class order. Later classes overwrite earlier ones."""
    shapes = annotation.get("shapes", [])
    if not shapes:
        raise PipelineStop("Annotation has an empty shapes list.")
    declared_h = annotation.get("imageHeight")
    declared_w = annotation.get("imageWidth")
    if declared_h is not None and int(declared_h) != int(height):
        raise PipelineStop(f"imageHeight {declared_h} does not match image height {height}.")
    if declared_w is not None and int(declared_w) != int(width):
        raise PipelineStop(f"imageWidth {declared_w} does not match image width {width}.")

    grouped = {class_name: [] for class_name in draw_order}
    unknown = []
    unsupported = []
    for shape in shapes:
        class_name = _canonical_label(shape.get("label", ""), aliases)
        if class_name is None:
            unknown.append(str(shape.get("label", "")))
            continue
        if class_name not in grouped:
            unknown.append(class_name)
            continue
        shape_type = str(shape.get("shape_type", "polygon"))
        if shape_type != "polygon":
            unsupported.append(shape_type)
            continue
        points = shape.get("points", [])
        if not isinstance(points, list) or len(points) < 3:
            raise PipelineStop("A polygon has fewer than 3 points.")
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
            raise PipelineStop("A polygon has invalid point coordinates.")
        array[:, 0] = np.clip(np.rint(array[:, 0]), 0, width - 1)
        array[:, 1] = np.clip(np.rint(array[:, 1]), 0, height - 1)
        grouped[class_name].append(array.astype(np.int32).reshape(-1, 1, 2))

    if unknown:
        raise PipelineStop(f"Unmapped annotation labels: {sorted(set(unknown))}")
    if unsupported:
        raise PipelineStop(f"Unsupported shape_type values: {sorted(set(unsupported))}")

    mask = np.zeros((height, width), dtype=np.uint8)
    overwritten = 0
    for class_name in draw_order:
        polygons = grouped[class_name]
        if not polygons:
            continue
        if class_name not in CLASS_TO_ID:
            raise PipelineStop(f"Draw order contains an unknown class: {class_name}")
        class_id = CLASS_TO_ID[class_name]
        region = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(region, polygons, 1)
        overwritten += int(np.count_nonzero((region == 1) & (mask != 0) & (mask != class_id)))
        mask[region == 1] = class_id
    if CLASS_TO_ID["undamaged_leaf"] not in np.unique(mask):
        raise PipelineStop("The annotation does not contain undamaged leaf tissue.")
    return mask, overwritten


def class_pixel_counts(mask):
    counts = {str(class_id): int(np.count_nonzero(mask == class_id)) for class_id in CLASS_IDS}
    counts["total"] = int(mask.size)
    return counts


def save_mask(path, mask):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(path)


def load_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2:
        raise PipelineStop(f"Mask is not single-channel: {path}")
    values = set(np.unique(mask).tolist())
    allowed = set(CLASS_IDS) | {IGNORE_ID}
    if not values.issubset(allowed):
        raise PipelineStop(f"Mask contains labels outside {sorted(allowed)}: {sorted(values)}")
    return mask.astype(np.uint8)
