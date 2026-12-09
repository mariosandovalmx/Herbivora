"""Score BiRefNet and MobileSAM candidates and fuse the ones that agree.

The selected leaf is not the largest mask and not the intersection of the two
models. A partial model can seed the leaf, but nearby tissue with the leaf's
chromaticity can be recovered. Pixels that fail the calibrated checks are
returned for review instead of being treated as a silent success.
"""

from __future__ import annotations

import cv2
import numpy as np

from .leaf_prior import estimate_leaf_prior
from .mask_utils import fill_holes, mask_iou


DEFAULT_WEIGHTS = {
    "agreement": 0.22,
    "prior_coverage": 0.24,
    "border_rejection": 0.16,
    "positive_points": 0.14,
    "negative_points": 0.10,
    "continuity": 0.08,
    "geometry": 0.06,
}

HOLDOUT_SPLITS = frozenset({"test", "holdout", "reference"})


def resolve_evidence_config(cfg: dict | None) -> dict:
    hybrid = (cfg or {}).get("hybrid", {})
    evidence = hybrid.get("evidence", {})
    weights = dict(DEFAULT_WEIGHTS)
    weights.update(evidence.get("weights", {}))
    return {
        "accept_score": float(evidence.get("accept_score", 0.72)),
        "border_frac": float(evidence.get("border_frac", 0.08)),
        "chroma_mad_k": float(evidence.get("chroma_mad_k", 6.0)),
        "shadow_chroma_k": float(evidence.get("shadow_chroma_k", 3.5)),
        "gap_frac": float(evidence.get("gap_frac", 0.04)),
        "prior_recall_min": float(evidence.get("prior_recall_min", 0.90)),
        "border_fp_max": float(evidence.get("border_fp_max", 0.03)),
        "max_foreground_fraction": float(evidence.get("max_foreground_fraction", 0.92)),
        "hole_artifact_frac": float(evidence.get("hole_artifact_frac", 0.002)),
        "birefnet_thresholds": list(evidence.get("birefnet_thresholds", [0.30, 0.50, 0.70])),
        "sam_max_inferences": int(evidence.get("sam_max_inferences", 2)),
        "sam_box_fallback": bool(evidence.get("sam_box_fallback", True)),
        "weights": weights,
        "legacy_mode": hybrid.get("legacy_mode", "birefnet_primary"),
        "shadow_legacy": bool(hybrid.get("shadow_legacy", True)),
        "agreement_threshold": float(hybrid.get("agreement_threshold", 0.85)),
    }


def _components(mask: np.ndarray):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return count, labels, stats


def _chroma(image_bgr: np.ndarray) -> np.ndarray:
    pixels = image_bgr.astype(np.float32)
    return pixels / (pixels.sum(axis=2, keepdims=True) + 1e-3)


def _median_chroma(chroma: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    values = chroma[mask]
    if values.size == 0:
        return None
    return np.median(values, axis=0)


def select_leaf_support(
    mask: np.ndarray,
    chroma: np.ndarray,
    background_chroma: np.ndarray,
    gap_px: int,
) -> np.ndarray:
    """Keep the main object and nearby fragments whose color is leaf-like."""
    count, labels, stats = _components(mask)
    if count <= 1:
        return mask.copy()
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main_mask = labels == main
    main_color = _median_chroma(chroma, main_mask)
    if main_color is None:
        return main_mask
    distance = cv2.distanceTransform((~main_mask).astype(np.uint8), cv2.DIST_L2, 5)
    main_area = max(int(main_mask.sum()), 1)
    kept = main_mask.copy()
    for label in range(1, count):
        if label == main:
            continue
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(16, int(0.02 * main_area)):
            continue
        if float(distance[component].min()) > gap_px:
            continue
        color = _median_chroma(chroma, component)
        if color is None:
            continue
        leaf_distance = float(np.linalg.norm(color - main_color))
        background_distance = float(np.linalg.norm(color - background_chroma))
        if leaf_distance <= background_distance:
            radius = max(1, int(np.ceil(float(distance[component].min()))))
            kernel = np.ones((_odd(2 * radius + 1),) * 2, np.uint8)
            bridge = cv2.dilate(component.astype(np.uint8), kernel).astype(bool)
            bridge &= cv2.dilate(main_mask.astype(np.uint8), kernel).astype(bool)
            kept |= component | bridge
    return kept


def _odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1


def reconstruct(marker: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    """Grow ``marker`` through connected ``tissue`` without crossing gaps."""
    marker = marker & tissue
    if not marker.any():
        return marker
    count, labels, _ = _components(tissue)
    if count <= 1:
        return tissue.copy()
    touched = np.unique(labels[marker])
    touched = touched[touched > 0]
    return np.isin(labels, touched)


def fuse_evidence(
    probability: np.ndarray,
    sam_mask: np.ndarray | None,
    support: np.ndarray,
    reliable_background: np.ndarray,
) -> np.ndarray:
    """Consensus in the core, then recover connected leaf tissue outside a partial SAM mask."""
    if sam_mask is None or not sam_mask.any():
        sam_mask = np.zeros(support.shape, dtype=bool)
    else:
        sam_mask = sam_mask.astype(bool)
    seed = cv2.dilate(sam_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    core = ((probability >= 0.55) & seed) | ((probability >= 0.75) & support)
    core &= support | (probability >= 0.75)
    if not core.any():
        core = support & (probability >= 0.30)
    tissue = support & ~reliable_background
    if not tissue.any():
        tissue = support
    recovered = reconstruct(core & tissue, tissue)
    if not recovered.any():
        recovered = tissue
    band_kernel = np.ones((5, 5), np.uint8)
    band = cv2.dilate(recovered.astype(np.uint8), band_kernel).astype(bool)
    band &= ~cv2.erode(recovered.astype(np.uint8), band_kernel).astype(bool)
    boundary = band & support & (probability >= 0.25) & ~reliable_background
    return recovered | boundary


def split_visible_and_silhouette(
    mask: np.ndarray,
    *,
    artifact_frac: float = 0.002,
    min_artifact: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Close one-pixel cracks, keep large herbivory holes, and fill only the silhouette."""
    filled = fill_holes(mask)
    holes = filled & ~mask
    count, labels, stats = _components(holes)
    visible = mask.copy()
    large_holes = np.zeros(mask.shape, dtype=bool)
    limit = max(min_artifact, int(artifact_frac * max(int(filled.sum()), 1)))
    if count > 1:
        small = np.zeros(count, dtype=bool)
        small[1:] = stats[1:, cv2.CC_STAT_AREA] <= limit
        visible[small[labels]] = True
        large_id = ~small
        large_id[0] = False
        large_holes = large_id[labels]
    # A one-pixel close seals cracks, then the real perforations are reopened.
    visible = cv2.morphologyEx(
        visible.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    ).astype(bool)
    visible[large_holes] = False
    return visible, fill_holes(visible)


def _coverage(mask: np.ndarray, points: list[tuple[int, int]]) -> float:
    if not points:
        return 0.0
    height, width = mask.shape[:2]
    hits = []
    for x, y in points:
        x = min(max(0, int(x)), width - 1)
        y = min(max(0, int(y)), height - 1)
        hits.append(bool(mask[y, x]))
    return float(np.mean(hits))


def _continuity(mask: np.ndarray) -> float:
    area = int(mask.sum())
    if area == 0:
        return 0.0
    count, _, stats = _components(mask)
    if count <= 1:
        return 1.0
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return largest / area


def score_candidate(
    mask: np.ndarray,
    probability: np.ndarray,
    support: np.ndarray,
    border: np.ndarray,
    positive_points: list[tuple[int, int]],
    negative_points: list[tuple[int, int]],
    weights: dict,
) -> dict:
    area = int(mask.sum())
    image_area = int(mask.size)
    if area == 0:
        return {"score": -1.0, "prior_recall": 0.0, "positive_coverage": 0.0,
                "border_foreground_fraction": 1.0, "area_px": 0}
    birefnet = probability >= 0.5
    agreement = mask_iou(mask, birefnet)
    support_area = int(support.sum())
    prior_recall = float((mask & support).sum() / support_area) if support_area else 0.0
    border_area = int(border.sum())
    border_fp = float((mask & border).sum() / border_area) if border_area else 0.0
    positive = _coverage(mask, positive_points)
    negative = _coverage(mask, negative_points)
    geometry = 1.0 if 0.005 * image_area <= area <= 0.90 * image_area else 0.2
    parts = {
        "agreement": agreement,
        "prior_coverage": prior_recall,
        "border_rejection": 1.0 - border_fp,
        "positive_points": positive,
        "negative_points": 1.0 - negative,
        "continuity": _continuity(mask),
        "geometry": geometry,
    }
    score = sum(float(weights[name]) * value for name, value in parts.items())
    return {
        "score": float(score),
        "prior_recall": prior_recall,
        "positive_coverage": positive,
        "negative_coverage": negative,
        "border_foreground_fraction": border_fp,
        "area_px": area,
        "parts": {name: round(float(value), 4) for name, value in parts.items()},
    }


def _clean_mask(mask: np.ndarray, chroma, background, gap_px: int, region_mask) -> np.ndarray:
    cleaned = select_leaf_support(mask.astype(bool), chroma, background, gap_px)
    if region_mask is not None:
        cleaned &= region_mask
    return cleaned


def _acceptance_reasons(metrics: dict, settings: dict, positive_points: list, image_area: int) -> list[str]:
    reasons = []
    if metrics["area_px"] <= 0:
        reasons.append("empty_mask")
    if metrics["score"] < settings["accept_score"]:
        reasons.append("score_below_threshold")
    if positive_points and metrics["positive_coverage"] < 1.0:
        reasons.append("positive_point_missed")
    if not positive_points:
        reasons.append("no_leaf_prior")
    if metrics["prior_recall"] < settings["prior_recall_min"]:
        reasons.append("prior_region_excluded")
    if metrics["border_foreground_fraction"] > settings["border_fp_max"]:
        reasons.append("border_contact")
    if metrics["area_px"] > settings["max_foreground_fraction"] * image_area:
        reasons.append("anomalous_area")
    return reasons


def _prior_decision(mask: np.ndarray, border: np.ndarray) -> str:
    """Classify a local-paper mask before any neural prompt can clip it."""
    fraction = float(mask.mean()) if mask.size else 0.0
    if fraction < 0.005:
        return "empty"
    border_fraction = float((mask & border).sum() / max(int(border.sum()), 1))
    if not 0.01 <= fraction <= 0.65 or border_fraction > 0.50:
        return "ambiguous"
    return "ready"


def _finish_evidence(
    mask, probability, support, prior, positives, negatives, settings, *,
    source, sam_inferences, recovery_used, reasons, selected_sam, region_mask,
    point_prior, candidates, needs_legacy=False,
):
    visible, silhouette = split_visible_and_silhouette(
        mask, artifact_frac=settings["hole_artifact_frac"]
    )
    if probability is None:
        probability = np.zeros(visible.shape, np.float32)
    metrics = score_candidate(
        visible, probability, support, prior["border"], positives, negatives, settings["weights"]
    )
    accepted = not reasons and not needs_legacy
    birefnet_iou = mask_iou(visible, probability >= 0.5) if probability.any() else 0.0
    records = [
        _candidate_record(name, score_candidate(
            candidate, probability, support, prior["border"], positives, negatives, settings["weights"]
        ), name == source)
        for name, candidate in candidates
    ]
    meta = {
        "hybrid_mode": "evidence",
        "legacy_mode": settings["legacy_mode"],
        "iou_models": round(float(birefnet_iou), 4),
        "low_model_agreement": bool(birefnet_iou < settings["agreement_threshold"]),
        "low_confidence": not accepted,
        "accepted": accepted,
        "review_required": not accepted and not needs_legacy,
        "needs_legacy": needs_legacy,
        "abstain_reasons": reasons,
        "fallback_used": "legacy" if needs_legacy else ("none" if accepted else "review"),
        "selected_candidate": source,
        "candidate_scores": records,
        "positive_points": [[int(x), int(y)] for x, y in positives],
        "negative_points": [[int(x), int(y)] for x, y in negatives],
        "box": list(prior["box"]) if prior["box"] is not None else None,
        "recovery_used": recovery_used,
        "sam_inferences": sam_inferences,
        "sam_primary_prompt": None,
        "score": round(float(metrics["score"]), 4),
        "prior_recall": round(float(metrics["prior_recall"]), 4),
        "positive_coverage": round(float(metrics["positive_coverage"]), 4),
        "border_foreground_fraction": round(float(metrics["border_foreground_fraction"]), 4),
        "visible_area_px": int(visible.sum()),
        "silhouette_area_px": int(silhouette.sum()),
        "records_visible_mask": True,
        "box_prior_used": region_mask is not None,
        "point_prior_used": point_prior is not None,
        "point_prior": [int(point_prior[0]), int(point_prior[1])] if point_prior is not None else None,
        "_prior_mask": prior["mask"],
        "_selected_sam": np.asarray(selected_sam, dtype=bool),
        "_silhouette": silhouette,
    }
    return visible, meta


def _missed_point(support: np.ndarray, mask: np.ndarray) -> tuple[int, int] | None:
    missed = support & ~cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    count, labels, stats = _components(missed)
    if count <= 1:
        return None
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = labels == label
    if int(component.sum()) < max(16, int(0.05 * max(int(support.sum()), 1))):
        return None
    ys, xs = np.nonzero(component)
    return int(xs.mean()), int(ys.mean())


def _candidate_record(source: str, metrics: dict, selected: bool) -> dict:
    return {
        "source": source,
        "score": round(float(metrics["score"]), 4),
        "area_px": int(metrics["area_px"]),
        "prior_recall": round(float(metrics["prior_recall"]), 4),
        "selected": selected,
    }


def segment_from_evidence(
    image_bgr: np.ndarray,
    probability: np.ndarray,
    sam_point_masks,
    sam_box_masks,
    cfg: dict | None = None,
    *,
    circle_bbox: tuple[int, int, int, int] | None = None,
    point_prior: tuple[int, int] | None = None,
    region_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Build, score, fuse, and if needed re-prompt before accepting a leaf mask."""
    settings = resolve_evidence_config(cfg)
    if probability is not None:
        probability = np.asarray(probability, dtype=np.float32)
    if probability is not None and circle_bbox is not None:
        probability = probability.copy()
        x, y, w, h = circle_bbox
        height, width = probability.shape[:2]
        probability[max(0, y):min(height, y + h), max(0, x):min(width, x + w)] = 0.0
    prior = estimate_leaf_prior(
        image_bgr,
        border_frac=settings["border_frac"],
        chroma_mad_k=settings["chroma_mad_k"],
        shadow_chroma_k=settings["shadow_chroma_k"],
        circle_bbox=circle_bbox,
    )
    chroma = _chroma(image_bgr)
    gap_px = max(4, int(round(settings["gap_frac"] * min(image_bgr.shape[:2]))))
    support = select_leaf_support(
        prior["mask"], chroma, prior["background_chroma"], gap_px
    )
    if region_mask is not None:
        support &= region_mask
    positives = []
    negatives = list(prior["negative_points"])
    height, width = support.shape[:2]
    for x, y in prior["positive_points"]:
        x = min(max(0, int(x)), width - 1)
        y = min(max(0, int(y)), height - 1)
        if support[y, x]:
            positives.append((x, y))
        else:
            negatives.append((x, y))
    if point_prior is not None:
        positives.append((int(point_prior[0]), int(point_prior[1])))
    decision = _prior_decision(support, prior["border"])
    if decision in {"ready", "empty"} and point_prior is None:
        return _finish_evidence(
            support if decision == "ready" else np.zeros_like(support),
            probability, support, prior, positives, negatives, settings,
            source="local_paper", sam_inferences=0, recovery_used=False,
            reasons=[] if decision == "ready" else ["no_leaf_prior"],
            selected_sam=support, region_mask=region_mask, point_prior=point_prior,
            candidates=[("local_paper", support)],
        )
    if decision == "ambiguous" and point_prior is None:
        return _finish_evidence(
            np.zeros_like(support), probability, support, prior, positives, negatives, settings,
            source="legacy_fallback", sam_inferences=0, recovery_used=False,
            reasons=["ambiguous_prior"], selected_sam=support, region_mask=region_mask,
            point_prior=point_prior, candidates=[("local_paper", support)], needs_legacy=True,
        )
    candidates: list[tuple[str, np.ndarray]] = []
    candidate_metrics: dict[str, dict] = {}
    for threshold in settings["birefnet_thresholds"]:
        binary = _clean_mask(probability >= float(threshold), chroma, prior["background_chroma"], gap_px, region_mask)
        candidates.append((f"birefnet_{threshold:.2f}", binary))
    candidates.append(("prior", support))
    sam_inferences = 0
    primary_sam_source = None
    sam_candidate_count = 0
    if positives and settings["sam_max_inferences"] > 0:
        sam_inferences += 1
        primary_sam_source = "points"
        for index, mask in enumerate(sam_point_masks(positives, negatives)):
            candidates.append((f"sam_points_{index}", _clean_mask(
                mask, chroma, prior["background_chroma"], gap_px, region_mask
            )))
            sam_candidate_count += 1
    elif prior["box"] is not None and settings["sam_max_inferences"] > 0:
        sam_inferences += 1
        primary_sam_source = "box"
        for index, mask in enumerate(sam_box_masks(prior["box"])):
            candidates.append((f"sam_box_{index}", _clean_mask(
                mask, chroma, prior["background_chroma"], gap_px, region_mask
            )))
            sam_candidate_count += 1
    if (
        sam_candidate_count == 0
        and settings["sam_box_fallback"]
        and primary_sam_source != "box"
        and prior["box"] is not None
        and sam_inferences < settings["sam_max_inferences"]
    ):
        sam_inferences += 1
        for index, mask in enumerate(sam_box_masks(prior["box"])):
            candidates.append((f"sam_box_{index}", _clean_mask(
                mask, chroma, prior["background_chroma"], gap_px, region_mask
            )))
            sam_candidate_count += 1

    def fuse_from(mask: np.ndarray) -> np.ndarray:
        fused = fuse_evidence(probability, mask, support, prior["reliable_background"])
        return _clean_mask(fused, chroma, prior["background_chroma"], gap_px, region_mask)

    fused_sources = [item for item in candidates if item[0].startswith("sam_") or item[0] == "prior"]
    if not fused_sources:
        fused_sources = candidates
    for source, mask in candidates:
        candidate_metrics[source] = score_candidate(
            mask, probability, support, prior["border"], positives, negatives, settings["weights"]
        )
    best_source, best_mask = max(
        fused_sources,
        key=lambda item: candidate_metrics[item[0]]["score"],
    )
    selected_sam = best_mask
    fused = fuse_from(best_mask)
    recovery_used = False
    missed = _missed_point(support, fused)
    if (
        (missed is not None or _coverage(fused, positives) < 1.0)
        and sam_inferences < settings["sam_max_inferences"]
    ):
        recovery_points = list(positives)
        if missed is not None:
            recovery_points.append(missed)
        recovered_masks = []
        if primary_sam_source != "points" and recovery_points:
            sam_inferences += 1
            for mask in sam_point_masks(recovery_points, negatives):
                recovered_masks.append(fuse_from(mask))
        elif (
            settings["sam_box_fallback"]
            and primary_sam_source != "box"
            and prior["box"] is not None
        ):
            x1, y1, x2, y2 = prior["box"]
            pad = max(2, int(0.1 * max(x2 - x1, y2 - y1, 1)))
            height, width = probability.shape[:2]
            expanded = (
                max(0, x1 - pad), max(0, y1 - pad), min(width, x2 + pad), min(height, y2 + pad)
            )
            sam_inferences += 1
            for mask in sam_box_masks(expanded):
                recovered_masks.append(fuse_from(mask))
        if recovered_masks:
            recovery_used = True
            fused = max(
                [fused, *recovered_masks],
                key=lambda mask: score_candidate(
                    mask, probability, support, prior["border"], positives, negatives, settings["weights"]
                )["score"],
            )
            best_source = "recovery"

    visible, silhouette = split_visible_and_silhouette(
        fused, artifact_frac=settings["hole_artifact_frac"]
    )
    metrics = score_candidate(
        visible, probability, support, prior["border"], positives, negatives, settings["weights"]
    )
    reasons = _acceptance_reasons(metrics, settings, positives, visible.size)
    accepted = not reasons
    birefnet_iou = mask_iou(visible, probability >= 0.5)
    records = [
        _candidate_record(source, candidate_metrics[source], False)
        for source, mask in candidates
    ]
    records.append(_candidate_record("fused", metrics, True))
    meta = {
        "hybrid_mode": "evidence",
        "legacy_mode": settings["legacy_mode"],
        "iou_models": round(float(birefnet_iou), 4),
        "low_model_agreement": bool(birefnet_iou < settings["agreement_threshold"]),
        "low_confidence": not accepted,
        "accepted": accepted,
        "review_required": not accepted,
        "abstain_reasons": reasons,
        "fallback_used": "none" if accepted and not recovery_used else ("recovery" if accepted else "review"),
        "selected_candidate": best_source,
        "candidate_scores": records,
        "positive_points": [[int(x), int(y)] for x, y in positives],
        "negative_points": [[int(x), int(y)] for x, y in negatives],
        "box": list(prior["box"]) if prior["box"] is not None else None,
        "recovery_used": recovery_used,
        "sam_inferences": sam_inferences,
        "sam_primary_prompt": primary_sam_source,
        "score": round(float(metrics["score"]), 4),
        "prior_recall": round(float(metrics["prior_recall"]), 4),
        "positive_coverage": round(float(metrics["positive_coverage"]), 4),
        "border_foreground_fraction": round(float(metrics["border_foreground_fraction"]), 4),
        "visible_area_px": int(visible.sum()),
        "silhouette_area_px": int(silhouette.sum()),
        "records_visible_mask": True,
        "box_prior_used": region_mask is not None,
        "point_prior_used": point_prior is not None,
        "point_prior": [int(point_prior[0]), int(point_prior[1])] if point_prior is not None else None,
        "_prior_mask": prior["mask"],
        "_selected_sam": selected_sam.astype(bool),
        "_silhouette": silhouette,
    }
    return visible, meta


def fit_accept_score(cases: list[dict], *, grid: np.ndarray | None = None) -> dict:
    """Choose an acceptance threshold from development or validation cases only."""
    blocked = sorted({case.get("split", "tune") for case in cases} & HOLDOUT_SPLITS)
    if blocked:
        raise ValueError(
            "acceptance threshold cannot be fit on the holdout: " + ", ".join(blocked)
        )
    if not cases:
        raise ValueError("at least one development case is required")
    thresholds = np.linspace(0.50, 0.90, 9) if grid is None else np.asarray(grid, dtype=float)
    best = None
    for threshold in thresholds:
        accepted = [case for case in cases if case["score"] >= float(threshold)]
        if not accepted:
            continue
        false_accepts = sum(case["iou"] < 0.98 for case in accepted)
        misses = sum(case["iou"] >= 0.98 and case["score"] < float(threshold) for case in cases)
        objective = (false_accepts, misses, -float(threshold))
        if best is None or objective < best[0]:
            best = (objective, float(threshold), len(accepted), false_accepts)
    if best is None:
        raise ValueError("no acceptance threshold could be fit")
    _, threshold, n_accepted, false_accepts = best
    return {
        "accept_score": threshold,
        "n_cases": len(cases),
        "n_accepted": n_accepted,
        "false_accepts": false_accepts,
        "splits": sorted({case.get("split", "tune") for case in cases}),
    }


def regression_delta(baseline: list[dict], current: list[dict]) -> dict:
    """Fail when the worst image loses IoU, boundary F1, or background precision."""
    metrics = ("iou", "boundary_f1", "background_precision")

    def minimums(rows: list[dict]) -> dict:
        if not rows:
            raise ValueError("regression comparison needs at least one image")
        return {name: min(float(row[name]) for row in rows) for name in metrics}

    before, after = minimums(baseline), minimums(current)
    dropped = {
        name: after[name] - before[name]
        for name in metrics
        if after[name] < before[name] - 1e-9
    }
    return {
        "baseline_min": before,
        "current_min": after,
        "dropped": dropped,
        "passed": not dropped,
    }
