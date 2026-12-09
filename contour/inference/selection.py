"""Model-independent selection and audit of automatic contour candidates."""

from __future__ import annotations

import numpy as np

MIN_ADDED_TISSUE_AGREEMENT = 0.5
MAX_GROWTH_RELATIVE_TO_VISIBLE = 1.0
MAX_VISIBLE_FRACTION_MISSING = 0.02


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def select_contour(candidates: dict[str, dict], visible_mask: np.ndarray) -> tuple[str, dict]:
    """Choose a consensus candidate using agreement over *added* tissue.

    Full-mask IoU would give high agreement by construction when much of the
    same original tissue is visible. The score is a heuristic, not a calibrated
    probability. Review thresholds are operational defaults, not accuracy claims.
    """
    visible = np.asarray(visible_mask, dtype=bool)
    n_visible = np.count_nonzero(visible)
    if not candidates or not n_visible:
        raise ValueError("Selection requires visible tissue and contour candidates.")
    masks = {key: np.asarray(value["mask"], dtype=bool) for key, value in candidates.items()}
    if any(mask.shape != visible.shape for mask in masks.values()):
        raise ValueError("Contour candidates must share the visible-mask grid.")
    added = {key: mask & ~visible for key, mask in masks.items()}
    scores = {}
    for key, mask in masks.items():
        peers = [_iou(added[key], other) for name, other in added.items() if key != name]
        agreement = float(np.mean(peers)) if peers else None
        missed = float(np.count_nonzero(visible & ~mask) / n_visible)
        growth = float(np.count_nonzero(added[key]) / n_visible)
        scores[key] = {
            "added_tissue_agreement": agreement,
            "growth_relative_to_visible": growth,
            "visible_fraction_missing": missed,
            "score": (agreement or 0.0) - 2 * missed - 0.1 * max(0.0, growth - 2.5),
        }
    initial_key = max(scores, key=lambda k: (scores[k]["score"], k == "default"))
    initial = scores[initial_key]
    reasons = []
    if len(candidates) < 2:
        reasons.append("single_candidate")
    elif (
        initial["added_tissue_agreement"] is not None
        and initial["added_tissue_agreement"] < MIN_ADDED_TISSUE_AGREEMENT
    ):
        reasons.append("low_agreement_on_added_tissue")
    if initial["growth_relative_to_visible"] > MAX_GROWTH_RELATIVE_TO_VISIBLE:
        reasons.append("more_area_inferred_than_visible")
    if initial["visible_fraction_missing"] > MAX_VISIBLE_FRACTION_MISSING:
        reasons.append("candidate_dropped_visible_tissue")

    fallback_reasons = [
        reason for reason in reasons
        if reason in {"low_agreement_on_added_tissue", "more_area_inferred_than_visible"}
    ]
    use_smooth_safety = bool(fallback_reasons and "smooth" in candidates)
    key = "smooth" if use_smooth_safety else initial_key
    decision = (
        "smooth_safety_fallback" if key != initial_key
        else "smooth_safety_retained" if use_smooth_safety
        else "highest_consensus_score"
    )
    return key, {
        "initial_selected": initial_key,
        "selected": key,
        "decision": decision,
        "selection_reasons": (
            [f"fallback_after_{reason}" for reason in fallback_reasons]
            if use_smooth_safety
            else ["highest_consensus_score"]
        ),
        "thresholds": {
            "minimum_added_tissue_agreement": MIN_ADDED_TISSUE_AGREEMENT,
            "maximum_growth_relative_to_visible": MAX_GROWTH_RELATIVE_TO_VISIBLE,
            "maximum_visible_fraction_missing": MAX_VISIBLE_FRACTION_MISSING,
            "source": "operational_default_not_tuned_on_test",
        },
        "candidates": scores,
        "review_reasons": reasons,
    }
