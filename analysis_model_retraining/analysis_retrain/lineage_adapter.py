"""Call the repository lineage and spatial auditors instead of copying them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .errors import PipelineStop

REPO_ROOT = Path(__file__).resolve().parents[2]


def _import_repository():
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def audit_validation_document(document, root):
    _import_repository()
    from validation.manifest import audit_lineage

    return audit_lineage(document, root)


def audit_contour_manifest(manifest):
    _import_repository()
    from contour.training.lineage import load_partition

    return load_partition(Path(manifest))


def class_spatial_metrics(reference_mask, prediction_mask, class_id, tolerance=2):
    """Score one class with the existing binary spatial metric."""
    _import_repository()
    from validation.spatial import spatial_metrics

    reference = np.asarray(reference_mask) == int(class_id)
    prediction = np.asarray(prediction_mask) == int(class_id)
    if reference.shape != prediction.shape:
        raise PipelineStop("Spatial comparison requires masks with the same shape.")
    return spatial_metrics(reference, prediction, int(tolerance))
