"""Protect real gaps while recovering discolored tissue on white paper."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from segmentation.birefnet_mobilesam.utils.leaf_prior import recover_enclosed_tissue
from segmentation.birefnet_mobilesam.utils.mask_utils import fill_holes


def scene():
    image = np.full((300, 240, 3), 242, np.uint8)
    leaf = np.zeros(image.shape[:2], np.uint8)
    cv2.ellipse(leaf, (120, 150), (77, 118), 0, 0, 360, 255, -1)
    leaf = leaf > 0
    image[leaf] = (40, 136, 65)
    y, x = np.indices(leaf.shape)
    discolored = (x - 115) ** 2 + (y - 92) ** 2 < 15 ** 2
    hole = (x - 120) ** 2 + (y - 170) ** 2 < 13 ** 2
    notch = ((x - 190) ** 2 + (y - 150) ** 2 < 18 ** 2) & leaf
    # Include a neutral dark shadow in the true opening.
    image[hole] = (185, 185, 185)
    # Stress test: even warm pixels in a gap open to the edge cannot be restored.
    image[notch] = (110, 150, 175)
    image[discolored] = (199, 214, 223)
    visible = leaf & ~(discolored | hole | notch)
    return image, visible, discolored, hole, notch


class EnclosedTissueTests(unittest.TestCase):
    def test_recovers_pale_tissue_but_leaves_lamina_and_marginal_gaps(self):
        image, visible, tissue, hole, notch = scene()
        recovered = recover_enclosed_tissue(image, visible)
        np.testing.assert_array_equal(recovered ^ visible, tissue)
        np.testing.assert_array_equal(fill_holes(recovered), fill_holes(visible))
        self.assertFalse(recovered[hole].any())
        self.assertFalse(recovered[notch].any())

    def test_preserves_a_gap_connected_to_the_exterior_diagonally(self):
        image = np.full((80, 80, 3), 242, np.uint8)
        visible = np.zeros(image.shape[:2], bool)
        visible[10:65, 10:65] = True
        image[visible] = (40, 136, 65)
        visible[24:36, 24:36] = False
        image[24:36, 24:36] = (130, 157, 185)
        diagonal = np.arange(10, 24)
        visible[diagonal, diagonal] = False
        image[diagonal, diagonal] = 242
        np.testing.assert_array_equal(recover_enclosed_tissue(image, visible), visible)

    def test_preserves_marker_and_skips_ambiguous_substrate(self):
        image, visible, tissue, _, _ = scene()
        np.testing.assert_array_equal(recover_enclosed_tissue(image, visible, (99, 76, 32, 32)), visible)
        image[~fill_holes(visible) & ~tissue] = (55, 115, 150)
        np.testing.assert_array_equal(recover_enclosed_tissue(image, visible), visible)

    def test_tissue_touching_a_perforation_is_retained_selectively(self):
        image = np.full((150, 180, 3), 242, np.uint8)
        visible = np.zeros(image.shape[:2], bool)
        visible[12:140, 15:165] = True
        image[visible] = (40, 136, 65)
        tissue = np.s_[45:77, 78:97]
        lamina = np.s_[45:77, 97:116]
        image[tissue] = (140, 165, 192)
        image[lamina] = 242
        visible[tissue] = visible[lamina] = False
        audit = {}
        recovered = recover_enclosed_tissue(image, visible, audit=audit)
        self.assertTrue(recovered[tissue].all())
        self.assertFalse(recovered[lamina].any())
        self.assertFalse(audit)

    def test_shadowed_paper_uses_chroma_and_retained_tissue_collar(self):
        image = np.broadcast_to(np.linspace(110, 222, 160, dtype=np.uint8)[None, :, None],
                                (160, 160, 3)).copy()
        visible = np.zeros(image.shape[:2], bool)
        visible[15:145, 15:145] = True
        image[visible] = (55, 128, 57)
        patch = np.s_[46:73, 58:83]
        image[41:78, 53:88] = (40, 57, 92)
        hole = np.s_[96:114, 69:92]
        image[hole] = 168
        visible[patch] = visible[hole] = False
        result = recover_enclosed_tissue(image, visible)
        self.assertTrue(result[patch].all())
        self.assertFalse(result[hole].any())

    def test_olive_tissue_on_uneven_paper_keeps_real_holes_and_review(self):
        image = np.full((160, 160, 3), (135, 195, 220), np.uint8)
        image[:, 80:] = (200, 195, 195)
        visible = np.zeros(image.shape[:2], bool)
        visible[15:145, 15:145] = True
        image[visible] = (2, 42, 43)
        patch = np.s_[40:90, 35:72]
        hole = np.s_[70:110, 100:115]
        visible[patch] = visible[hole] = False
        image[hole] = (175, 190, 199)
        audit = {}
        result = recover_enclosed_tissue(image, visible, audit=audit)
        self.assertTrue(result[patch].all())
        self.assertFalse(result[hole].any())
        self.assertTrue(audit["review_required"])

    def test_neutral_dark_exclusion_is_reported(self):
        image, visible, _, hole, _ = scene()
        audit = {}
        result = recover_enclosed_tissue(image, visible, audit=audit)
        self.assertFalse(result[hole].any())
        self.assertTrue(audit["review_required"])
        self.assertEqual(audit["ambiguous_enclosed_regions"][0]["area_px"], int(hole.sum()))

    def test_saved_rgb_restores_tissue_and_preserves_existing_gaps(self):
        from segmentation.birefnet_mobilesam import run_pipeline

        image, visible, tissue, hole, notch = scene()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "leaf.png"
            self.assertTrue(cv2.imwrite(str(source), image))
            cfg_path = Path(run_pipeline.__file__).with_name("config.yaml")
            cfg = run_pipeline._load_cfg(cfg_path, {})
            output = root / "output"

            def selected(*args, **kwargs):
                return visible.copy(), {"accepted": True, "records_visible_mask": True, "fallback_used": "none"}

            with patch.object(run_pipeline, "_segment_with_fallback", side_effect=selected):
                old = run_pipeline.process_image(source, output, cfg, None, None, remove_blue=False,
                                                 save_debug=False, mask_prior=visible, output_stem="original")
                new = run_pipeline.process_image(source, output, cfg, None, None, remove_blue=False,
                                                 save_debug=False, output_stem="recovered")

            self.assertEqual(new["segmentation"]["recovered_enclosed_tissue_px"], int(tissue.sum()))
            self.assertNotIn("recovered_enclosed_tissue_px", old["segmentation"])
            self.assertEqual(new["crop_bbox"], old["crop_bbox"])
            self.assertEqual(new["scale_factor"], old["scale_factor"])
            old_rgb = cv2.imread(str(output / "white_bg" / "original.png"))
            new_rgb = cv2.imread(str(output / "white_bg" / "recovered.png"))
            self.assertIsNotNone(old_rgb)
            self.assertIsNotNone(new_rgb)
            mapped_mask = cv2.imread(str(output / "masks" / "recovered_mask.png"), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(new_rgb.shape, image.shape)
            self.assertEqual(new["scale_factor"], 1)
            np.testing.assert_array_equal(mapped_mask, (visible | tissue).astype(np.uint8) * 255)
            self.assertTrue(np.all(new_rgb[mapped_mask == 0] == 255))
            np.testing.assert_array_equal(new_rgb[mapped_mask == 255], image[mapped_mask == 255])

            for col, row, color in (
                (115, 92, image[92, 115]), (120, 170, [255, 255, 255]), (190, 150, [255, 255, 255]),
            ):
                np.testing.assert_array_equal(new_rgb[row, col], color)
                np.testing.assert_array_equal(old_rgb[row, col], [255, 255, 255])


if __name__ == "__main__":
    unittest.main()
