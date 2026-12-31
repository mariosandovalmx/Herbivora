"""BENCH-0003 candidate strategies and baselines. Experiment code, not used by the GUI.

Every strategy returns a boolean mask on the original grid and an info dict with
``flags`` (reasons for review). Existing Herbivora functions are reused for the
baselines, the pre-mask, circle detection, BiRefNet and the MobileSAM checkpoint.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BMS = ROOT / "segmentation" / "birefnet_mobilesam"
for p in (str(ROOT), str(BMS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import run_pipeline as rp  # noqa: E402
from segmentation.segment_intact import segment_leaf_white_bg  # noqa: E402
from utils.circle_utils import detect_blue_circle  # noqa: E402
from utils.leaf_prior import _blue_reference, _local_paper, recover_enclosed_tissue  # noqa: E402
from utils.mask_utils import fill_holes, largest_component, mask_iou  # noqa: E402
from utils.segmentation_utils import get_device, load_birefnet, load_mobilesam, run_birefnet  # noqa: E402

CFG = rp._load_cfg(BMS / "config.yaml", {"output_size": 0})
LEGACY_CFG = rp._load_cfg(BMS / "config.yaml", {"output_size": 0, "hybrid_mode": "birefnet_primary"})


class Models:
    """Loads each model once, on first use. One image embedding is cached."""

    def __init__(self):
        self.device = get_device()
        self._sam = self._pred = self._bi = self._key = None

    @property
    def sam(self):
        if self._sam is None:
            self._sam = load_mobilesam(self.device)
        return self._sam

    @property
    def birefnet(self):
        if self._bi is None:
            self._bi = load_birefnet(self.device)
        return self._bi

    @property
    def predictor(self):
        if self._pred is None:
            from ultralytics.models.sam.predict import Predictor

            pred = Predictor(overrides={"device": str(self.device), "imgsz": 1024, "task": "segment",
                                        "mode": "predict", "verbose": False, "save": False})
            pred.setup_model(model=self.sam.model, verbose=False)
            self._pred = pred
        return self._pred

    def prompt(self, key, bgr, *, box=None, pos=(), neg=(), multimask=False):
        """Masks and predicted quality, best first. An empty list means no mask."""
        pred = self.predictor
        with torch.inference_mode():
            if self._key != key:
                self._key = None
                pred.set_image(np.ascontiguousarray(bgr))
                self._key = key
            pts = [*pos, *neg]
            kw = {}
            if pts:
                kw["points"] = np.array([pts], np.float32)
                kw["labels"] = np.array([[1] * len(pos) + [0] * len(neg)], np.int32)
            if box is not None:
                kw["bboxes"] = np.array([box], np.float32)
            masks, boxes = pred.inference_features(
                pred.features, bgr.shape[:2], dst_shape=pred.imgsz, multimask_output=multimask, **kw)
        if masks is None:
            return []
        out = [(m, float(s)) for m, s in zip(masks.cpu().numpy(), boxes[:, 4].cpu().numpy()) if m.any()]
        return sorted(out, key=lambda x: -x[1])

    def forget_image(self):
        self._key = None


# --------------------------------------------------------------------------- helpers

def peak(mask):
    """Most interior point of a mask, computed on a reduced grid for speed."""
    h, w = mask.shape
    s = max(1, int(max(h, w) / 1024))
    small = mask[::s, ::s].astype(np.uint8)
    if not small.any():
        ys, xs = np.nonzero(mask)
        return (int(xs[len(xs) // 2]), int(ys[len(ys) // 2])) if len(xs) else None
    d = cv2.distanceTransform(np.pad(small, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return int(x * s), int(y * s)


def bbox(mask, frac=0.0):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = int(frac * max(x2 - x1, y2 - y1))
    return max(0, int(x1) - m), max(0, int(y1) - m), min(w, int(x2) + m), min(h, int(y2) + m)


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def find_circle(bgr):
    c = detect_blue_circle(bgr, CFG)
    return c if c.get("found") else {"found": False}


def premask(bgr, audit=None):
    """Fast Otsu + LAB pre-mask. This is method B without its file handling."""
    return segment_leaf_white_bg(bgr, sat_min=20, audit=audit)[0] > 0


def points_from_mask(bgr, mask, circle, *, holes=True, corners=True, max_holes=12):
    """Positive points in the leaf core and in its dark and light parts. Negative points in
    enclosed gaps, on the blue circle and in the image corners."""
    h, w = mask.shape
    core = largest_component(mask)
    light = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    lo, hi = np.percentile(light[core][::50], [30, 70])
    pos = []
    for part in (core, core & (light <= lo), core & (light >= hi)):
        p = peak(part)
        if p and p not in pos and mask[p[1], p[0]]:
            pos.append(p)
    neg = []
    if holes:
        gaps = fill_holes(mask) & ~mask
        n, lab, st, _ = cv2.connectedComponentsWithStats(gaps.astype(np.uint8), connectivity=8)
        order = 1 + np.argsort(-st[1:, cv2.CC_STAT_AREA]) if n > 1 else []
        for i in list(order)[:max_holes]:
            if st[i, cv2.CC_STAT_AREA] < 2e-4 * core.sum():
                break
            x, y, bw, bh = st[i, :4]
            p = peak(lab[y:y + bh, x:x + bw] == i)
            neg.append((int(p[0] + x), int(p[1] + y)))
    if circle.get("found") and _circle_is_blue(bgr, circle):
        neg.append(tuple(int(v) for v in circle["center_px"]))
    if corners:
        m = int(0.02 * min(h, w))
        neg += [(x, y) for x, y in ((m, m), (w - 1 - m, m), (m, h - 1 - m), (w - 1 - m, h - 1 - m)) if not mask[y, x]]
    return pos, neg


def _circle_is_blue(bgr, circle):
    x, y, bw, bh = (int(v) for v in circle["bbox"])
    patch = _blue_reference(bgr[max(0, y):y + bh, max(0, x):x + bw])
    return patch.size > 0 and patch.mean() > 0.4


def sam_crop(models, name, bgr, mask, circle):
    """MobileSAM on the padded leaf box, so the leaf fills the 1024 px input."""
    x1, y1, x2, y2 = bbox(mask, 0.06)
    crop = bgr[y1:y2, x1:x2]
    pos, neg = points_from_mask(bgr, mask, circle, corners=False)
    inside = lambda pts: [(x - x1, y - y1) for x, y in pts if x1 <= x < x2 and y1 <= y < y2]  # noqa: E731
    bx = bbox(mask, 0.01)
    box = (bx[0] - x1, bx[1] - y1, bx[2] - x1, bx[3] - y1)
    got = models.prompt((name, "crop", x1, y1, x2, y2), crop, box=box, pos=inside(pos), neg=inside(neg))
    out = np.zeros(mask.shape, bool)
    if not got:
        return out, 0.0
    out[y1:y2, x1:x2] = got[0][0]
    return out, got[0][1]


# --------------------------------------------------------------------------- baselines

def method_a(models, name, bgr, *, legacy=False):
    """Method A as process_image computes it, without writing files."""
    circle = detect_blue_circle(bgr, CFG)
    lazy = {} if legacy else {"birefnet": None, "mobilesam": None}
    bi = models.birefnet if legacy else lazy["birefnet"]
    sam = models.sam if legacy else lazy["mobilesam"]
    mask, meta = rp._segment_with_fallback(bgr, circle, LEGACY_CFG if legacy else CFG, bi, sam, models.device)
    audit = rp._public_segmentation(meta)
    mask = recover_enclosed_tissue(bgr, mask, circle.get("bbox") if circle.get("found") else None, audit=audit)
    flags = list(audit.get("abstain_reasons", []))
    if legacy and audit.get("low_confidence"):
        flags.append("low_model_agreement")
    return mask, {"flags": flags, "birefnet": bool(audit.get("birefnet_ran"))}


def method_b(models, name, bgr):
    audit = {}
    mask = premask(bgr, audit)
    return mask, {"flags": list(audit.get("abstain_reasons", []))}


# --------------------------------------------------------------------------- strategy 1

def s1_center(models, name, bgr):
    """MobileSAM alone: image center positive, corners negative."""
    h, w = bgr.shape[:2]
    m = int(0.02 * min(h, w))
    neg = [(m, m), (w - 1 - m, m), (m, h - 1 - m), (w - 1 - m, h - 1 - m)]
    got = models.prompt((name, "full"), bgr, pos=[(w // 2, h // 2)], neg=neg, multimask=True)
    return (got[0][0], {"flags": [], "sam_score": got[0][1]}) if got else (np.zeros((h, w), bool), {"flags": ["empty"]})


def s1_color(models, name, bgr):
    """MobileSAM alone: three color-contrast peaks near the center, blue and corners negative."""
    h, w = bgr.shape[:2]
    s = 256 / max(h, w)
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    sh, sw = small.shape[:2]
    b = max(2, int(0.04 * min(sh, sw)))
    edge = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(lab - np.median(edge, axis=0), axis=2)
    blue = cv2.dilate(_blue_reference(small).astype(np.uint8), np.ones((5, 5))) > 0
    yy, xx = np.mgrid[:sh, :sw]
    prior = np.exp(-(((xx / sw - .5) ** 2 + (yy / sh - .5) ** 2) / (2 * .3 ** 2)))
    score = cv2.GaussianBlur(np.where(blue, 0, dist), (0, 0), 3) * prior
    pos, work = [], score.copy()
    for _ in range(3):
        y, x = np.unravel_index(int(work.argmax()), work.shape)
        if work[y, x] < 0.5 * score.max():
            break
        pos.append((int((x + .5) / s), int((y + .5) / s)))
        cv2.circle(work, (int(x), int(y)), int(0.10 * max(sh, sw)), 0, -1)
    neg = [(int(.02 * w), int(.02 * h)), (int(.98 * w), int(.02 * h)), (int(.02 * w), int(.98 * h)), (int(.98 * w), int(.98 * h))]
    if blue.any():
        px, py = peak(blue)
        neg.append((int(px / s), int(py / s)))
    got = models.prompt((name, "full"), bgr, pos=pos, neg=neg, multimask=True)
    return (got[0][0], {"flags": [], "sam_score": got[0][1]}) if got else (np.zeros((h, w), bool), {"flags": ["empty"]})


# --------------------------------------------------------------------------- strategy 2

def s2_full(models, name, bgr, pre=None):
    """Pre-mask prompts, raw MobileSAM output on the full frame."""
    pre = premask(bgr) if pre is None else pre
    if not pre.any():
        return pre, {"flags": ["empty_premask"]}
    pos, neg = points_from_mask(bgr, pre, find_circle(bgr))
    got = models.prompt((name, "full"), bgr, box=bbox(pre, 0.01), pos=pos, neg=neg)
    if not got:
        return np.zeros_like(pre), {"flags": ["empty"]}
    return got[0][0], {"flags": [], "sam_score": got[0][1]}


def s2_crop(models, name, bgr, pre=None):
    """Pre-mask prompts, raw MobileSAM output on the leaf crop."""
    pre = premask(bgr) if pre is None else pre
    if not pre.any():
        return pre, {"flags": ["empty_premask"]}
    sam, score = sam_crop(models, name, bgr, pre, find_circle(bgr))
    return sam, {"flags": [], "sam_score": score}


GATE = dict(outline_iou=0.95, change_frac=0.02, sam_score=0.80, dark=8.0, chroma=8.0)


def tissue_evidence(bgr):
    """Pixels that differ from the locally reconstructed paper in LAB chroma, or that are both
    darker and at least slightly chromatic. Paper and neutral shadow fail both tests."""
    paper = cv2.cvtColor(_local_paper(bgr), cv2.COLOR_BGR2LAB).astype(np.int16)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
    d = lab - paper
    chroma = np.sqrt((d[:, :, 1].astype(np.float32)) ** 2 + d[:, :, 2].astype(np.float32) ** 2)
    dark = -d[:, :, 0]
    return ((chroma >= GATE["chroma"]) & (dark >= 0)) | ((dark >= 60) & (chroma >= 4))


def gate(models, name, bgr, pre, circle):
    """MobileSAM decides which object is the leaf. Pixels decide tissue inside it.

    Pre-mask pixels far from the MobileSAM object are dropped. MobileSAM pixels missing from the
    pre-mask return only with tissue evidence. Disagreement is flagged and never hidden.
    """
    flags = []
    sam, score = sam_crop(models, name, bgr, pre, circle)
    if not sam.any():
        return pre, {"flags": ["mobilesam_empty"], "sam_score": 0.0}
    sam = largest_component(sam)
    r = max(3, int(round(0.006 * max(bgr.shape[:2]))))
    near = cv2.dilate(fill_holes(sam).astype(np.uint8), disk(r)) > 0
    # Thin parts such as petioles leave the MobileSAM outline. Keep what is attached to the leaf.
    n, lab, _, _ = cv2.connectedComponentsWithStats(pre.astype(np.uint8), connectivity=8)
    touched = np.unique(lab[near & pre])
    kept = pre & np.isin(lab, touched[touched > 0])
    outside = kept & ~near
    candidates = sam & ~kept & ~_blue_reference(bgr)
    evidence = tissue_evidence(bgr) if candidates.any() else candidates
    added = candidates & evidence
    added = cv2.morphologyEx(added.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    out = kept | added
    area = max(int(out.sum()), 1)
    a, b = fill_holes(sam), fill_holes(pre)
    info = {"sam_score": round(score, 4), "outline_iou": round(mask_iou(a, b), 4),
            "added_frac": round(float(added.sum() / area), 5), "outside_frac": round(float(outside.sum() / area), 5),
            "dropped_frac": round(float((pre & ~kept).sum() / area), 5)}
    if info["outline_iou"] < GATE["outline_iou"]:
        flags.append("outline_disagreement")
    if info["added_frac"] > GATE["change_frac"]:
        flags.append("premask_missed_tissue")
    if info["outside_frac"] > GATE["change_frac"]:
        flags.append("tissue_outside_mobilesam")
    if info["dropped_frac"] > GATE["change_frac"]:
        flags.append("detached_object_removed")
    if score < GATE["sam_score"]:
        flags.append("low_mobilesam_score")
    frac = out.mean()
    if not 0.005 <= frac <= 0.75:
        flags.append("anomalous_area")
    return out, {"flags": flags, **info}


def s2_gate(models, name, bgr, pre=None):
    """Pre-mask pixels, MobileSAM as object gate and disagreement check."""
    pre = premask(bgr) if pre is None else pre
    if not pre.any():
        return pre, {"flags": ["empty_premask"]}
    return gate(models, name, bgr, pre, find_circle(bgr))


# --------------------------------------------------------------------------- strategies 3 and 4

def birefnet_mask(models, bgr, circle):
    m = run_birefnet(bgr, models.birefnet, size=1024, device=models.device)
    if circle.get("found") and _circle_is_blue(bgr, circle):
        x, y, w, h = (int(v) for v in circle["bbox"])
        m[max(0, y - 5):y + h + 5, max(0, x - 5):x + w + 5] = False
    return largest_component(m) if m.any() else m


def s3_crop(models, name, bgr):
    """BiRefNet locates the leaf, raw MobileSAM output on the leaf crop."""
    circle = find_circle(bgr)
    bi = birefnet_mask(models, bgr, circle)
    if not bi.any():
        return bi, {"flags": ["empty_birefnet"]}
    sam, score = sam_crop(models, name, bgr, bi, circle)
    return sam, {"flags": [], "sam_score": score, "birefnet": True}


def s4_cascade(models, name, bgr, pre=None):
    """s2_gate first. BiRefNet arbitrates only a flagged photo. It never overwrites silently."""
    mask, info = s2_gate(models, name, bgr, pre)
    if not info["flags"]:
        return mask, {**info, "birefnet": False}
    circle = find_circle(bgr)
    bi = birefnet_mask(models, bgr, circle)
    info["birefnet"] = True
    if not bi.any():
        info["flags"].append("birefnet_empty")
        return mask, info
    first = mask_iou(fill_holes(mask), fill_holes(bi)) if mask.any() else 0.0
    if first >= 0.95:
        return mask, {**info, "first_pass_flags": info["flags"], "flags": [], "birefnet_outline_iou": round(first, 4)}
    alt, alt_info = gate(models, name, bgr, bi, circle)
    return alt, {**alt_info, "first_pass_flags": info["flags"], "birefnet": True,
                 "birefnet_outline_iou": round(first, 4), "flags": ["birefnet_replaced_premask", *alt_info["flags"]]}


# --------------------------------------------------------------------------- strategy 5 (round 2)
# Round 1 showed complementary errors: MobileSAM rejects shadow but fills small holes and rounds
# teeth, pixel thresholds do the reverse. Here MobileSAM decides ambiguous pixels and clear pixel
# evidence overrides it in both directions. Thresholds were read from the probes of these 13 photos.

S5 = dict(paper_chroma=9, paper_dark=45, tissue_dark=140, tissue_chroma=22, tissue_chroma_dark=40,
          outline_iou=0.90, sam_score=0.80, override=0.03, disputed=0.03, paper_noise=6.0)


def paper_contrast(bgr, leaf):
    """Chroma distance from, and darkness below, a smooth paper color fitted outside the leaf."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    s = 160 / max(h, w)
    small = cv2.resize(lab, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    sh, sw = small.shape[:2]
    occupied = cv2.resize(leaf.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_AREA) > 0
    ok = ~(cv2.dilate(occupied.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    y, x = np.mgrid[:sh, :sw]
    y, x = y / sh * 2 - 1, x / sw * 2 - 1
    X = np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1)
    keep = ok.copy()
    if keep.sum() < 200:
        return None
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(X[keep], small[keep], rcond=None)
        res = np.linalg.norm(small - X @ coef, axis=2)
        keep = ok & (res < max(4, 2.5 * np.median(res[keep])))
    paper = cv2.resize((X @ coef).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    d = lab.astype(np.float32) - paper
    return cv2.magnitude(d[:, :, 1], d[:, :, 2]), -d[:, :, 0], float(np.median(res[ok])), d[:, :, 1]


def _touching(mask, seed):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[np.unique(lab[seed & mask])] = True
    hit[0] = False
    return hit[lab]


def s5_fuse(models, name, bgr, pre=None, *, use_sam=True, warm=False):
    pre = premask(bgr) if pre is None else pre
    if not pre.any():
        return pre, {"flags": ["empty_premask"]}
    main = largest_component(pre)
    info, flags = {}, []
    contrast = paper_contrast(bgr, fill_holes(main))
    if contrast is None:
        return main, {"flags": ["no_visible_background"]}
    chroma, dark, noise, red = contrast
    blue = _blue_reference(bgr)
    is_paper = (chroma < S5["paper_chroma"]) & (dark < S5["paper_dark"])
    is_tissue = ((dark >= S5["tissue_dark"]) | ((chroma >= S5["tissue_chroma"]) & (dark >= S5["tissue_chroma_dark"]))) & ~blue
    if warm:  # round 3: brown tissue is redder than paper, cast shadow is not
        brown = ((red >= WARM["red"]) & (dark >= WARM["dark"]) & ~blue).astype(np.uint8)
        brown = cv2.morphologyEx(brown, cv2.MORPH_OPEN, disk(2))
        is_tissue |= brown > 0
    if use_sam:
        pos, _ = points_from_mask(bgr, main, {"found": False}, holes=False, corners=False)
        got = models.prompt((name, "full"), bgr, box=bbox(main, 0.01), pos=pos)
        if not got:
            return main, {"flags": ["mobilesam_empty"]}
        obj, score = largest_component(got[0][0]), got[0][1]
        info["sam_score"] = round(score, 4)
        if score < S5["sam_score"]:
            flags.append("low_mobilesam_score")
    else:
        obj = largest_component(~is_paper & ~blue)
    # Paper seen through the leaf. Opening keeps glare specks and thin veins as tissue.
    holes = cv2.morphologyEx((is_paper & obj).astype(np.uint8), cv2.MORPH_OPEN, disk(2)) > 0
    holes = is_paper & obj & (cv2.dilate(holes.astype(np.uint8), disk(2)) > 0)
    body = obj & ~holes & ~blue
    out = _touching(body | is_tissue, body)
    out = _touching(out, largest_component(body))
    area = max(int(out.sum()), 1)
    pixel_outline = fill_holes(largest_component(~is_paper & ~blue))
    info.update(outline_iou=round(mask_iou(fill_holes(obj), pixel_outline), 4),
                added_frac=round(int((out & ~obj).sum()) / area, 5),
                opened_frac=round(int(holes.sum()) / area, 5),
                disputed_frac=round(int(((out ^ pre) & ~is_paper & ~is_tissue).sum()) / area, 5),
                dropped_frac=round(int((is_tissue & ~out).sum()) / area, 5), paper_noise=round(noise, 2))
    edge = np.concatenate([out[0], out[-1], out[:, 0], out[:, -1]])
    checks = [("outline_disagreement", info["outline_iou"] < S5["outline_iou"]),
              ("mobilesam_missed_tissue", info["added_frac"] > S5["override"]),
              ("disputed_shadow_or_pale_tissue", info["disputed_frac"] > S5["disputed"]),
              ("other_object_present", info["dropped_frac"] > S5["override"]),
              ("uneven_background", noise > S5["paper_noise"]),
              ("leaf_touches_image_border", bool(edge.any())),
              ("anomalous_area", not 0.005 <= out.mean() <= 0.75)]
    flags += [n for n, bad in checks if bad]
    return out, {"flags": flags, **info}


WARM = dict(red=6, dark=30)


def s6_fuse(models, name, bgr, pre=None):
    """Round 3: S5 plus the brown-tissue rule, added after S5 lost lesions on an unseen photo."""
    return s5_fuse(models, name, bgr, pre, warm=True)


def s6_nosam(models, name, bgr):
    return s5_fuse(models, name, bgr, use_sam=False, warm=True)


def s5_nosam(models, name, bgr):
    """Ablation: the same pixel rules without MobileSAM."""
    return s5_fuse(models, name, bgr, use_sam=False)


def s5_birefnet(models, name, bgr):
    """The same fusion, located by BiRefNet in place of the Otsu + LAB pre-mask."""
    return s5_fuse(models, name, bgr, birefnet_mask(models, bgr, find_circle(bgr)))


def s7_cascade(models, name, bgr, pre=None):
    """Final form of strategy 4. S5 runs first. BiRefNet relocates the leaf only on a flagged photo.

    Border contact alone does not call BiRefNet, because relocation cannot change it. When the two
    passes differ by more than 5 % the photo stays flagged, whichever mask looks better.
    """
    first, info = s5_fuse(models, name, bgr, pre)
    if not set(info["flags"]) - {"leaf_touches_image_border"}:
        return first, {**info, "birefnet": False}
    located = birefnet_mask(models, bgr, find_circle(bgr))
    if not located.any():
        return first, {**info, "birefnet": True, "flags": [*info["flags"], "birefnet_empty"]}
    second, info2 = s5_fuse(models, name, bgr, located)
    same = mask_iou(first, second)
    flags = list(info2["flags"])
    if same < 0.95:
        flags.append("passes_disagree")
    return second, {**info2, "flags": flags, "first_pass_flags": info["flags"], "pass_iou": round(same, 4), "birefnet": True}


STRATEGIES = {
    "S7_cascade": s7_cascade,
    "S6_fuse": s6_fuse,
    "S6_nosam": s6_nosam,
    "S5_fuse": s5_fuse,
    "S5_nosam": s5_nosam,
    "S5_birefnet": s5_birefnet,
    "A": method_a,
    "B": method_b,
    "A_legacy": lambda m, n, b: method_a(m, n, b, legacy=True),
    "S1_center": s1_center,
    "S1_color": s1_color,
    "S2_full": s2_full,
    "S2_crop": s2_crop,
    "S2_gate": s2_gate,
    "S3_crop": s3_crop,
    "S4_cascade": s4_cascade,
}
