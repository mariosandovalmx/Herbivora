import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from contour.inference.gui_batch import process_folder
from contour.inference.predict import extract_partial_mask
from contour.inference.reference import align_reference, apply_reference
from contour.inference.selection import select_contour
from segmentation.birefnet_mobilesam_multi.cc_instances import touching_pairs
from segmentation.birefnet_mobilesam.utils.spatial_exports import restore_crop


class ContourRevisionTests(unittest.TestCase):
    def test_selects_consensus_over_disputed_additions(self):
        visible = np.zeros((20, 20), bool)
        visible[5:15, 5:15] = True
        supported, outlier = visible.copy(), visible.copy()
        supported[5:15, 15:18] = True
        outlier[:, :4] = True
        selected, audit = select_contour(
            {name: {"mask": mask} for name, mask in (
                ("default", outlier), ("smooth", supported), ("serrated", supported),
            )}, visible,
        )
        self.assertIn(selected, ("smooth", "serrated"))
        self.assertEqual(audit["candidates"]["default"]["added_tissue_agreement"], 0)

    def test_review_when_silhouette_proposals_disagree(self):
        visible = np.zeros((10, 10), bool)
        visible[2:8, 2:8] = True
        selected, audit = select_contour(
            {"default": {"mask": visible}, "smooth": {"mask": np.ones_like(visible)}}, visible,
        )
        self.assertEqual(selected, "smooth")
        self.assertEqual(audit["initial_selected"], "default")
        self.assertEqual(audit["decision"], "smooth_safety_fallback")
        self.assertIn("low_agreement_on_added_tissue", audit["review_reasons"])
        self.assertIn(
            "fallback_after_low_agreement_on_added_tissue",
            audit["selection_reasons"],
        )

    def test_excess_growth_falls_back_to_smooth_and_preserves_audit(self):
        visible = np.zeros((20, 20), bool)
        visible[5:15, 5:15] = True
        excessive = visible.copy()
        excessive[2:18, 2:18] = True
        smooth = visible.copy()
        smooth[4:16, 4:16] = True
        selected, audit = select_contour(
            {
                "default": {"mask": excessive},
                "compound": {"mask": excessive},
                "smooth": {"mask": smooth},
            },
            visible,
        )
        self.assertEqual(audit["initial_selected"], "default")
        self.assertEqual(selected, "smooth")
        self.assertIn("more_area_inferred_than_visible", audit["review_reasons"])
        self.assertEqual(
            audit["thresholds"]["source"],
            "operational_default_not_tuned_on_test",
        )

    def test_reference_registration_rotates_scales_and_translates(self):
        template = np.zeros((20, 20), bool)
        template[4, 3:8] = True
        aligned = align_reference(template, [[3, 4], [7, 4]], [[10, 3], [10, 11]], (20, 20))
        self.assertTrue(aligned[3:12, 10].all())
        self.assertFalse(aligned[:, :9].any())

    def test_reference_can_restore_a_drip_tip_using_internal_peltate_landmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = np.zeros((48, 48), np.uint8)
            cv2.ellipse(template, (24, 21), (11, 12), 0, 0, 360, 255, -1)
            cv2.fillConvexPoly(template, np.array([[19, 29], [29, 29], [24, 43]]), 255)
            visible = template > 0
            visible[30:] = False
            cv2.imwrite(str(root / "intact.png"), template)
            landmarks = [[24, 19], [24, 27]]
            prediction, _, _ = apply_reference(visible, {
                "target_landmarks": landmarks,
                "references": [{"mask": "intact.png", "landmarks": landmarks}],
            }, root)
            np.testing.assert_array_equal(prediction, template > 0)
            self.assertTrue(prediction[42, 24])
            self.assertFalse(prediction[42, 29])

    def test_compound_extraction_retains_small_disconnected_leaflets(self):
        image = np.full((30, 30, 3), 255, np.uint8)
        image[3:15, 4:13] = 45
        image[20:23, 24:27] = 45
        self.assertTrue((extract_partial_mask(image, preserve_components=True)[20:23, 24:27] == 255).all())
        self.assertFalse(extract_partial_mask(image)[20:23, 24:27].any())

    def test_reference_export_excludes_natural_aperture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "segmentation" / "white_bg"
            source.mkdir(parents=True)
            image = np.full((40, 40, 3), 255, np.uint8)
            image[7:24, 7:25] = 40
            image[12:15, 12:15] = 255
            cv2.imwrite(str(source / "leaf.png"), image)
            template = np.zeros((40, 40), np.uint8)
            template[7:30, 7:25] = 255
            cv2.imwrite(str(root / "intact.png"), template)
            openings = np.zeros_like(template)
            openings[12:15, 12:15] = 255
            cv2.imwrite(str(root / "openings.png"), openings)
            manifest = root / "reference.json"
            manifest.write_text(json.dumps({"schema_version": 1, "leaves": {"leaf": {
                "target_landmarks": [[8, 8], [8, 22]],
                "references": [{"mask": "intact.png", "landmarks": [[8, 8], [8, 22]]}],
                "exclude_mask": "openings.png",
            }}}), encoding="utf-8")
            output = root / "leaf_roi_preview"
            n = process_folder(
                source, output, root / "missing.pth", "resnet34", torch.device("cpu"),
                32, 0.5, 240, reference_manifest=manifest, file="leaf.png", publish=True,
            )
            self.assertEqual(n, 1)
            mask = cv2.imread(str(output / "masks" / "leaf_leaf_mask.png"), cv2.IMREAD_GRAYSCALE)
            published = root / "segmentation" / "masks" / "leaf_mask.png"
            self.assertEqual(published.read_bytes(), (output / "masks" / "leaf_leaf_mask.png").read_bytes())
            self.assertEqual(mask[27, 8], 255)
            self.assertEqual(mask[13, 13], 0)
            self.assertTrue((output / "natural_openings" / "leaf_exclude.png").is_file())
            info = json.loads((output / "metadata" / "leaf.json").read_text(encoding="utf-8"))
            self.assertEqual(info["selection"], "reference")
            self.assertAlmostEqual(info["visible_coverage"], 1)
            with self.assertRaisesRegex(ValueError, "overlaps visible"):
                apply_reference(template > 0, {"exclude_mask": "openings.png"}, root)

    def test_legacy_is_used_if_specialists_are_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "images"
            source.mkdir()
            image = np.zeros((20, 20, 3), np.uint8)
            cv2.imwrite(str(source / "leaf.png"), image)
            weights = root / "dummy.pth"
            weights.touch()
            with (
                patch("contour.inference.gui_batch.resolve_unet_shape_checkpoint", return_value=weights),
                patch("contour.inference.gui_batch._ModelCache.get", return_value=None),
                patch("contour.inference.gui_batch.reconstruct_mask",
                      return_value={"mask": image[:, :, 0] + 255, "partial_mask": image[:, :, 0] + 255, "morphology": "smooth"}),
            ):
                n = process_folder(source, root / "out", weights, "resnet34", torch.device("cpu"), 32, 0.5, 240)
            self.assertEqual(n, 1)
            info = json.loads((root / "out" / "metadata" / "leaf.json").read_text(encoding="utf-8"))
            self.assertEqual(info["selection"], "legacy_fallback")
            self.assertEqual(info["selection_reasons"], ["no_distinct_specialist_weights"])

    def test_contacts_distinguish_adjacency_from_separation(self):
        a = np.zeros((10, 10), bool)
        b, c = a.copy(), a.copy()
        a[4:6, 2:4] = True
        b[4:6, 4:6] = True
        c[4:6, 8:10] = True
        self.assertEqual(touching_pairs([a, b, c]), {(0, 1)})

    def test_source_export_reverses_known_crop_and_letterboxing(self):
        crop = np.zeros((8, 8), np.uint8)
        crop[2:6, 1:7] = 255
        meta = {"measurement_space": "original_resolution", "original_size": [20, 10],
                "crop_bbox": [5, 3, 8, 5], "letterbox_offset": [1, 2],
                "letterbox_content_size": [6, 4], "scale_factor": 2}
        source = restore_crop(crop, meta)
        expected = np.zeros((10, 20), np.uint8)
        expected[3:5, 5:8] = 255
        np.testing.assert_array_equal(source, expected)


if __name__ == "__main__":
    unittest.main()
