"""Method D. Automatic single-leaf segmentation with MobileSAM and paper color.

1. A fast Otsu + LAB pre-mask gives MobileSAM a box and positive points.
2. MobileSAM decides ambiguous pixels. Clear paper color opens holes and clear
   tissue color restores margins, petioles and necrotic tissue.
3. BiRefNet locates the leaf again only when step 2 raises a review flag. The
   photo stays flagged if the two results differ.

Selected in BENCH-0003 (docs/benchmarks/BENCH-0003-mobilesam-automatic.md).
The thresholds were read from 13 photos and are not a measured accuracy.
"""
from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from segmentation.birefnet_mobilesam.utils.circle_utils import detect_blue_circle
from segmentation.birefnet_mobilesam.utils.leaf_prior import _blue_reference
from segmentation.birefnet_mobilesam.utils.mask_utils import fill_holes, largest_component, mask_iou
from segmentation.segment_intact import segment_leaf_white_bg

VERSION = "mobilesam-auto-v1"

# LAB distances from the paper color fitted around the leaf (OpenCV 8-bit units).
PAPER_CHROMA, PAPER_DARK = 9, 45
TISSUE_DARK = 140
TISSUE_CHROMA, TISSUE_CHROMA_DARK = 22, 40
# Review limits.
MIN_SAM_SCORE = 0.80
MIN_OUTLINE_IOU = 0.90
MAX_CHANGED_FRACTION = 0.03
MAX_PAPER_NOISE = 6.0
MIN_PASS_IOU = 0.95

REVIEW_NOTES = {
    "empty_premask": "No leaf was found by color",
    "no_visible_background": "Not enough background is visible around the leaf",
    "mobilesam_empty": "MobileSAM returned no leaf",
    "low_mobilesam_score": "MobileSAM reported low confidence",
    "outline_disagreement": "MobileSAM and color disagree on the leaf outline",
    "mobilesam_missed_tissue": "Color added tissue that MobileSAM left out",
    "disputed_shadow_or_pale_tissue": "Shadow or pale tissue could not be told apart",
    "other_object_present": "Another object is present in the photo",
    "uneven_background": "The background color is uneven",
    "leaf_touches_image_border": "The leaf touches the photo border",
    "anomalous_area": "The leaf area is unusually small or large",
    "passes_disagree": "The two automatic passes gave different masks",
    "birefnet_empty": "BiRefNet did not find the leaf",
    "birefnet_unavailable": "BiRefNet could not be loaded for the second check",
}


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _peak(mask: np.ndarray) -> tuple[int, int] | None:
    """Most interior point, computed on a reduced grid."""
    step = max(1, int(max(mask.shape) / 1024))
    small = mask[::step, ::step].astype(np.uint8)
    if not small.any():
        ys, xs = np.nonzero(mask)
        return (int(xs[len(xs) // 2]), int(ys[len(ys) // 2])) if len(xs) else None
    distance = cv2.distanceTransform(np.pad(small, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(distance.argmax()), distance.shape)
    return int(x * step), int(y * step)


def _prompts(image: np.ndarray, leaf: np.ndarray):
    """Box around the leaf, plus points in its core, dark part and light part.

    Negative points are not used. In BENCH-0003 they made MobileSAM collapse.
    """
    ys, xs = np.nonzero(leaf)
    h, w = leaf.shape
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    margin = int(0.01 * max(x2 - x1, y2 - y1))
    box = max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin), min(h, y2 + margin)
    light = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    low, high = np.percentile(light[leaf][::50], [30, 70])
    points = []
    for part in (leaf, leaf & (light <= low), leaf & (light >= high)):
        point = _peak(part)
        if point and point not in points and leaf[point[1], point[0]]:
            points.append(point)
    return box, points


def _paper_contrast(image: np.ndarray, leaf: np.ndarray):
    """Chroma distance from, and darkness below, a smooth paper color fitted outside the leaf."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    scale = 160 / max(h, w)
    small = cv2.resize(lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    sh, sw = small.shape[:2]
    occupied = cv2.resize(leaf.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_AREA) > 0
    outside = ~(cv2.dilate(occupied.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if outside.sum() < 200:
        return None
    y, x = np.mgrid[:sh, :sw]
    y, x = y / sh * 2 - 1, x / sw * 2 - 1
    terms = np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1)
    keep = outside.copy()
    for _ in range(4):
        fit, *_ = np.linalg.lstsq(terms[keep], small[keep], rcond=None)
        residual = np.linalg.norm(small - terms @ fit, axis=2)
        keep = outside & (residual < max(4, 2.5 * np.median(residual[keep])))
    paper = cv2.resize((terms @ fit).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    delta = lab.astype(np.float32) - paper
    return cv2.magnitude(delta[:, :, 1], delta[:, :, 2]), -delta[:, :, 0], float(np.median(residual[outside]))


def _touching(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    hit = np.zeros(count, bool)
    hit[np.unique(labels[seed & mask])] = True
    hit[0] = False
    return hit[labels]


def fuse(image: np.ndarray, located: np.ndarray, prompt: Callable) -> tuple[np.ndarray, dict]:
    """Combine MobileSAM and paper color for the leaf marked by ``located``."""
    if not located.any():
        return located, {"flags": ["empty_premask"]}
    main = largest_component(located)
    contrast = _paper_contrast(image, fill_holes(main))
    if contrast is None:
        return main, {"flags": ["no_visible_background"]}
    chroma, dark, noise = contrast
    blue = _blue_reference(image)
    is_paper = (chroma < PAPER_CHROMA) & (dark < PAPER_DARK)
    is_tissue = ((dark >= TISSUE_DARK) | ((chroma >= TISSUE_CHROMA) & (dark >= TISSUE_CHROMA_DARK))) & ~blue

    raw, score = prompt(*_prompts(image, main))
    if raw is None or not raw.any():
        return main, {"flags": ["mobilesam_empty"]}
    leaf = largest_component(raw)

    # Paper seen through the leaf. Opening keeps glare specks and thin veins as tissue.
    holes = cv2.morphologyEx((is_paper & leaf).astype(np.uint8), cv2.MORPH_OPEN, _disk(2))
    holes = is_paper & leaf & (cv2.dilate(holes, _disk(2)) > 0)
    body = leaf & ~holes & ~blue
    out = _touching(body | is_tissue, body)
    out = _touching(out, largest_component(body))

    area = max(int(out.sum()), 1)
    color_outline = fill_holes(largest_component(~is_paper & ~blue))
    info = {
        "sam_score": round(score, 4),
        "outline_iou": round(mask_iou(fill_holes(leaf), color_outline), 4),
        "added_fraction": round(int((out & ~leaf).sum()) / area, 5),
        "opened_fraction": round(int(holes.sum()) / area, 5),
        "disputed_fraction": round(int(((out ^ located) & ~is_paper & ~is_tissue).sum()) / area, 5),
        "dropped_fraction": round(int((is_tissue & ~out).sum()) / area, 5),
        "paper_noise": round(noise, 2),
    }
    border = np.concatenate([out[0], out[-1], out[:, 0], out[:, -1]])
    checks = (
        ("low_mobilesam_score", score < MIN_SAM_SCORE),
        ("outline_disagreement", info["outline_iou"] < MIN_OUTLINE_IOU),
        ("mobilesam_missed_tissue", info["added_fraction"] > MAX_CHANGED_FRACTION),
        ("disputed_shadow_or_pale_tissue", info["disputed_fraction"] > MAX_CHANGED_FRACTION),
        ("other_object_present", info["dropped_fraction"] > MAX_CHANGED_FRACTION),
        ("uneven_background", noise > MAX_PAPER_NOISE),
        ("leaf_touches_image_border", bool(border.any())),
        ("anomalous_area", not 0.005 <= out.mean() <= 0.75),
    )
    return out, {"flags": [name for name, failed in checks if failed], **info}


class AutoSegmenter:
    """Callable for ``process_image(segmenter=...)``.

    ``get_mobilesam`` and ``get_birefnet`` return models that the caller loads once
    and keeps. BiRefNet is requested only for a photo that needs the second pass.
    """

    def __init__(self, cfg: dict, get_mobilesam: Callable, get_birefnet: Callable, device,
                 log: Callable[[str], None] = print):
        self.cfg, self.device, self.log = cfg, device, log
        self.get_mobilesam, self.get_birefnet = get_mobilesam, get_birefnet
        self._predictor = None
        self._birefnet_failed = False

    def _get_predictor(self):
        if self._predictor is None:
            from ultralytics.models.sam.predict import Predictor

            predictor = Predictor(overrides={"device": str(self.device), "imgsz": 1024, "task": "segment",
                                             "mode": "predict", "verbose": False, "save": False})
            predictor.setup_model(model=self.get_mobilesam().model, verbose=False)
            self._predictor = predictor
        return self._predictor

    def _prompter(self, image: np.ndarray) -> Callable:
        """One image embedding shared by both passes."""
        encoded = False

        def prompt(box, points):
            nonlocal encoded
            import torch

            predictor = self._get_predictor()
            with torch.inference_mode():
                if not encoded:
                    predictor.set_image(np.ascontiguousarray(image))
                    encoded = True
                masks, boxes = predictor.inference_features(
                    predictor.features, image.shape[:2], dst_shape=predictor.imgsz,
                    bboxes=np.array([box], np.float32), points=np.array([points], np.float32),
                    labels=np.ones((1, len(points)), np.int32), multimask_output=False,
                )
            if masks is None or not len(masks):
                return None, 0.0
            return masks[0].cpu().numpy().astype(bool), float(boxes[0, 4])

        return prompt

    def _locate_with_birefnet(self, image: np.ndarray, circle: dict) -> np.ndarray | None:
        """BiRefNet leaf mask without the scale circle. None when the model cannot be loaded."""
        from segmentation.birefnet_mobilesam.utils.segmentation_utils import run_birefnet

        if self._birefnet_failed:
            return None
        try:
            model = self.get_birefnet()
        except Exception as exc:
            self._birefnet_failed = True
            self.log(f"  BiRefNet could not be loaded: {exc}")
            return None
        mask = run_birefnet(image, model, size=1024, device=self.device)
        if not circle.get("found"):
            circle = detect_blue_circle(image, self.cfg)
        if circle.get("found"):
            x, y, w, h = (int(value) for value in circle["bbox"])
            patch = _blue_reference(image[max(0, y):y + h, max(0, x):x + w])
            if patch.size and patch.mean() > 0.4:  # A leaf hole can pass the circle detector.
                mask[max(0, y - 5):y + h + 5, max(0, x - 5):x + w + 5] = False
        return largest_component(mask) if mask.any() else mask

    def __call__(self, image: np.ndarray, circle: dict) -> tuple[np.ndarray, dict]:
        started = time.time()
        prompt = self._prompter(image)
        premask = segment_leaf_white_bg(image, sat_min=20)[0] > 0
        mask, info = fuse(image, premask, prompt)
        flags = info.pop("flags")
        birefnet_ran = False
        # Relocation cannot change contact with the photo border, so that flag alone does not call BiRefNet.
        if set(flags) - {"leaf_touches_image_border"}:
            self.log(f"  First pass uncertain ({', '.join(flags)}). Checking with BiRefNet.")
            located = self._locate_with_birefnet(image, circle)
            if located is None:
                flags.append("birefnet_unavailable")
            elif not located.any():
                birefnet_ran = True
                flags.append("birefnet_empty")
            else:
                birefnet_ran = True
                second, second_info = fuse(image, located, prompt)
                second_flags = second_info.pop("flags")
                same = mask_iou(mask, second)
                info = {**second_info, "first_pass_flags": flags, "pass_iou": round(same, 4)}
                flags = second_flags + (["passes_disagree"] if same < MIN_PASS_IOU else [])
                mask = second
        return mask, {
            "hybrid_mode": "mobilesam_automatic",
            "algorithm": VERSION,
            "birefnet_ran": birefnet_ran,
            "accepted": not flags,
            "review_required": bool(flags),
            "low_confidence": bool(flags),
            "abstain_reasons": flags,
            "fallback_used": "birefnet_location" if "pass_iou" in info else "none",
            **info,
            "elapsed_s": round(time.time() - started, 4),
        }
