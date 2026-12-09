"""Optional validation masks on the EXIF-normalized original image grid."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def crop_padding_fraction() -> float:
    value = float(os.environ.get("HERBIVORA_CROP_PADDING", "0.02"))
    if not 0 <= value <= 1:
        raise ValueError("Crop padding must be between 0 and 1.")
    return value


def export_isolation(mask: np.ndarray, output: Path, stem: str) -> None:
    if os.environ.get("HERBIVORA_SPATIAL_OUTPUTS") == "1":
        path = output / "source_isolation" / f"{stem}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).save(path)


def restore_crop(mask: np.ndarray, metadata: dict) -> np.ndarray:
    """Undo crop/letterbox; no extra registration or pixels outside the crop."""
    if metadata.get("measurement_space") != "original_resolution":
        raise ValueError("This export requires a crop taken at original resolution.")
    width, height = metadata["original_size"]
    x1, y1, x2, y2 = metadata["crop_bbox"]
    offset_x, offset_y = metadata["letterbox_offset"]
    scale = metadata["scale_factor"]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and scale > 0):
        raise ValueError("Invalid source-image crop geometry.")
    crop_w, crop_h = metadata["letterbox_content_size"]
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("Invalid letterbox content size.")
    if not (0 <= offset_x <= mask.shape[1] - crop_w and 0 <= offset_y <= mask.shape[0] - crop_h):
        raise ValueError("Crop mask does not match the recorded letterbox geometry.")
    cropped = mask[offset_y:offset_y + crop_h, offset_x:offset_x + crop_w]
    restored = np.zeros((height, width), dtype=np.uint8)
    restored[y1:y2, x1:x2] = cv2.resize(
        cropped, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST
    )
    return restored
