"""Landmark-based reference leaf alignment and explicit anatomical exclusions."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def load_manifest(path: Path | None) -> dict:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"{path}: expected an object with schema_version 1.")
    leaves = data.get("leaves")
    if not isinstance(leaves, dict) or any(
        not isinstance(value, dict) or not key for key, value in leaves.items()
    ):
        raise ValueError(f"{path}: leaves must map exact input stems to objects.")
    return leaves


def read_mask(path: Path) -> np.ndarray:
    # imdecode with bytes supports Windows paths outside the active code page.
    decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise ValueError(f"Cannot decode binary mask: {path}")
    return decoded > 127


def _points(raw: object, shape: tuple[int, int]) -> np.ndarray:
    a = np.asarray(raw, dtype=float)
    if (
        a.shape != (2, 2)
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a >= [shape[1], shape[0]]).any()
        or np.linalg.norm(a[1] - a[0]) < 2
    ):
        raise ValueError("Provide two distinct in-bounds landmarks in x,y pixel order.")
    return a


def align_reference(
    reference: np.ndarray, reference_points: object, target_points: object, shape: tuple[int, int]
) -> np.ndarray:
    """Map two homologous landmarks using rotation, translation and uniform scale."""
    src = _points(reference_points, reference.shape)
    dst = _points(target_points, shape)
    u = complex(*(src[1] - src[0]))
    v = complex(*(dst[1] - dst[0]))
    ratio = v / u
    rotation_scale = np.array([[ratio.real, -ratio.imag], [ratio.imag, ratio.real]])
    shift = dst[0] - rotation_scale @ src[0]
    transform = np.column_stack((rotation_scale, shift))
    return cv2.warpAffine(
        reference.astype(np.uint8), transform, (shape[1], shape[0]), flags=cv2.INTER_NEAREST
    ).astype(bool)


def apply_reference(
    visible_mask: np.ndarray, entry: dict, directory: Path
) -> tuple[np.ndarray | None, np.ndarray, dict]:
    """Fit independent reference masks and keep only explicit aperture exclusions."""
    visible = np.asarray(visible_mask, dtype=bool)
    excluded = np.zeros_like(visible)
    if entry.get("exclude_mask"):
        excluded = read_mask(directory / entry["exclude_mask"])
        if excluded.shape != visible.shape:
            raise ValueError("The exclusion mask must be on the segmented leaf's pixel grid.")
        if (excluded & visible).any():
            raise ValueError("The exclusion mask overlaps visible leaf pixels; inspect both masks.")

    references = entry.get("references", [])
    if not isinstance(references, list):
        raise ValueError("references must be a list.")
    if not references:
        return None, excluded, {}

    candidates = []
    for spec in references:
        reference = read_mask(directory / spec["mask"])
        warped = align_reference(
            reference, spec["landmarks"], entry["target_landmarks"], visible.shape
        )
        if not warped.any():
            raise ValueError(f"Aligned reference is empty: {spec['mask']}")
        coverage = float(np.count_nonzero(warped & visible) / np.count_nonzero(visible))
        candidates.append((warped, coverage, spec["mask"]))
    best, coverage, name = max(candidates, key=lambda item: item[1])
    return (best | visible) & ~excluded, excluded, {
        "reference_mask": name,
        "visible_coverage": coverage,
        "reference_coverages": {label: score for _, score, label in candidates},
        "review_reasons": ["reference_alignment_low_overlap"] if coverage < 0.9 else [],
    }
