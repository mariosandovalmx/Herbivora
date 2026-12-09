"""Regression tests for one leaf on a white or yellow background.

The model stubs reproduce the failure in which BiRefNet and MobileSAM keep only
the bright half of a lamina. The prior has to recover the darker half without
taking the paper, its shadow, or a separate colored object.
"""

import unittest

import cv2
import numpy as np

from segmentation.birefnet_mobilesam.utils.evidence_fusion import (
    fit_accept_score,
    reconstruct,
    regression_delta,
    segment_from_evidence,
)
from segmentation.birefnet_mobilesam.utils.mask_utils import dilate_mask, mask_iou
from validation.acceptance import isolation_acceptance
from validation.spatial import spatial_metrics


def _paint(bg, top, bottom, *, hole=False, shadow=False, red=False, blue=False, gradient=False):
    height, width = 180, 140
    image = np.empty((height, width, 3), np.uint8)
    image[:] = bg
    leaf = np.zeros((height, width), np.uint8)
    cv2.ellipse(leaf, (70, 96), (34, 60), 0, 0, 360, 255, thickness=-1)
    leaf = leaf > 0
    image[leaf] = top
    lower = leaf.copy()
    lower[:108, :] = False
    image[lower] = bottom
    hole_mask = np.zeros((height, width), bool)
    if hole:
        disc = np.zeros((height, width), np.uint8)
        cv2.circle(disc, (70, 92), 14, 255, thickness=-1)
        hole_mask = (disc > 0) & leaf
        image[hole_mask] = bg
    if shadow:
        shade = np.zeros((height, width), bool)
        shade[:, :28] = True
        shade &= ~leaf
        image[shade] = (np.asarray(bg, np.float32) * 0.62).astype(np.uint8)
    else:
        shade = np.zeros((height, width), bool)
    if gradient:
        ramp = np.linspace(0.72, 1.0, width, dtype=np.float32)
        image = np.clip(image.astype(np.float32) * ramp[None, :, None], 0, 255).astype(np.uint8)
    red_mask = np.zeros((height, width), bool)
    if red:
        red_mask[16:30, 108:124] = True
        image[red_mask] = (20, 20, 230)
    circle = None
    if blue:
        cv2.circle(image, (118, 28), 6, (190, 40, 20), thickness=-1)
        circle = (112, 22, 12, 12)
    visible = leaf & ~hole_mask
    bright = visible.copy()
    bright[108:, :] = False
    return {
        "image": image,
        "visible": visible,
        "bright": bright,
        "shadow": shade,
        "red": red_mask,
        "circle": circle,
        "hole": hole_mask,
    }


def _segment(scene):
    probability = np.full(scene["visible"].shape, 0.04, np.float32)
    probability[scene["bright"]] = 0.93
    calls = {"points": 0, "box": 0}

    def points(_positives, _negatives):
        calls["points"] += 1
        return [scene["bright"]]

    def box(_box):
        calls["box"] += 1
        return [scene["bright"]]

    mask, meta = segment_from_evidence(
        scene["image"], probability, points, box, circle_bbox=scene["circle"]
    )
    meta["_test_calls"] = calls
    return mask, meta


class EvidenceFusionTest(unittest.TestCase):
    def assert_leaf(self, scene, minimum=0.98):
        mask, meta = _segment(scene)
        decision = isolation_acceptance(scene["visible"], mask)
        legacy = scene["visible"] & dilate_mask(scene["bright"], k=15)
        self.assertGreaterEqual(decision["leaf_recall"], minimum, meta["abstain_reasons"])
        self.assertGreaterEqual(
            mask_iou(scene["visible"], mask), minimum, meta["abstain_reasons"]
        )
        self.assertTrue(decision["strict_pass"], meta["abstain_reasons"])
        self.assertLess(mask_iou(scene["visible"], legacy), 0.80)
        self.assertTrue(meta["accepted"], meta["abstain_reasons"])
        self.assertFalse(meta["low_confidence"])
        self.assertEqual(meta["sam_inferences"], 0)
        self.assertEqual(meta["_test_calls"], {"points": 0, "box": 0})
        self.assertFalse(meta["needs_legacy"])
        if scene["shadow"].any():
            self.assertLess(int((mask & scene["shadow"]).sum()) / int(scene["shadow"].sum()), 0.02)
        if scene["red"].any():
            self.assertEqual(int((mask & scene["red"]).sum()), 0)
        if scene["circle"] is not None:
            x, y, w, h = scene["circle"]
            self.assertEqual(int(mask[y:y + h, x:x + w].sum()), 0)
        if scene["hole"].any():
            self.assertEqual(int((mask & scene["hole"]).sum()), 0)
            self.assertGreater(meta["silhouette_area_px"], meta["visible_area_px"])
        return mask, meta

    def test_warm_background_dark_half_matches_the_reported_failure(self):
        # Analogue of PXL_20260525_235044007: warm paper, bright lamina, dark lower half.
        scene = _paint((70, 205, 230), (45, 175, 55), (18, 55, 28), shadow=True, blue=True)
        self.assert_leaf(scene)

    def test_tones_and_lighting_clear_the_strict_gate(self):
        cases = [
            _paint((245, 245, 240), (40, 180, 70), (25, 70, 30)),
            _paint((60, 210, 235), (55, 205, 150), (30, 130, 80), gradient=True),
            _paint((248, 248, 246), (50, 160, 90), (35, 85, 130), hole=True),
            _paint((242, 242, 236), (35, 150, 50), (20, 65, 25), red=True, shadow=True),
        ]
        for scene in cases:
            self.assert_leaf(scene)

    def test_blank_paper_is_not_silently_accepted(self):
        image = np.empty((180, 140, 3), np.uint8)
        image[:] = (245, 245, 240)
        probability = np.full(image.shape[:2], 0.02, np.float32)
        mask, meta = segment_from_evidence(image, probability, lambda *_: [], lambda *_: [])
        self.assertFalse(meta["accepted"])
        self.assertTrue(meta["review_required"])
        self.assertTrue(meta["low_confidence"])
        self.assertEqual(int(mask.sum()), 0)
        self.assertIn("no_leaf_prior", meta["abstain_reasons"])

    def test_partial_model_mask_cannot_cut_the_leaf(self):
        scene = _paint((245, 245, 240), (40, 180, 70), (25, 70, 30))
        calls = {"points": 0, "box": 0}

        def points(_positives, _negatives):
            calls["points"] += 1
            return [scene["bright"]]

        def box(_box):
            calls["box"] += 1
            return [scene["bright"]]

        mask, meta = segment_from_evidence(scene["image"], None, points, box)
        self.assertGreaterEqual(mask_iou(scene["visible"], mask), 0.98)
        self.assertEqual(calls, {"points": 0, "box": 0})
        self.assertEqual(meta["selected_candidate"], "local_paper")

    def test_ready_leaf_returns_before_birefnet(self):
        from segmentation.birefnet_mobilesam.run_pipeline import _segment_with_fallback

        scene = _paint((70, 205, 230), (45, 175, 55), (18, 55, 28), shadow=True, blue=True)

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("BiRefNet or MobileSAM ran")

        mask, meta = _segment_with_fallback(
            scene["image"],
            {"found": False},
            {"hybrid": {"mode": "evidence", "agreement_threshold": 0.85}, "leaf": {}},
            fail_if_called,
            fail_if_called,
            "cpu",
        )
        self.assertFalse(meta["birefnet_ran"])
        self.assertGreater(meta["elapsed_s"], 0)
        self.assertGreaterEqual(mask_iou(scene["visible"], mask), 0.98)

    def test_component_reconstruction_matches_iterative_growth(self):
        tissue = np.zeros((80, 100), bool)
        tissue[5:70, 5:45] = True
        tissue[30:35, 45:70] = True
        tissue[10:20, 75:90] = True
        marker = np.zeros_like(tissue)
        marker[20, 20] = True
        expected = marker & tissue
        kernel = np.ones((3, 3), np.uint8)
        while True:
            grown = cv2.dilate(expected.astype(np.uint8), kernel).astype(bool) & tissue
            if np.array_equal(grown, expected):
                break
            expected = grown
        self.assertTrue(np.array_equal(reconstruct(marker, tissue), expected))

    def test_threshold_search_rejects_the_holdout_and_regression_keeps_the_worst_image(self):
        fitted = fit_accept_score([
            {"split": "train", "score": 0.91, "iou": 0.99},
            {"split": "tune", "score": 0.40, "iou": 0.50},
        ])
        self.assertGreaterEqual(fitted["accept_score"], 0.5)
        self.assertEqual(fitted["false_accepts"], 0)
        with self.assertRaisesRegex(ValueError, "holdout"):
            fit_accept_score([{"split": "test", "score": 0.99, "iou": 0.99}])

        reference = np.zeros((24, 24), bool)
        reference[4:20, 4:18] = True
        prediction = reference.copy()
        prediction[4:7, 4:8] = False
        metrics = spatial_metrics(reference, prediction, 1.0)
        metrics["background_precision"] = isolation_acceptance(reference, prediction)["background_precision"]
        worse = dict(metrics)
        worse["boundary_f1"] = metrics["boundary_f1"] - 0.05
        self.assertTrue(regression_delta([metrics], [metrics])["passed"])
        self.assertFalse(regression_delta([metrics], [worse])["passed"])
        self.assertIn("boundary_f1", regression_delta([metrics], [worse])["dropped"])


if __name__ == "__main__":
    unittest.main()
