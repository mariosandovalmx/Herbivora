import unittest

import cv2
import numpy as np

from segmentation.segment_intact import segment_leaf_white_bg


class BrownLeafSelectionTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((600, 500, 3), 255, dtype=np.uint8)
        # Dry brown lamina: a* above 128, so its "greenness" is negative.
        cv2.ellipse(self.image, (250, 250), (140, 190), 0, 0, 360, (60, 100, 140), -1)
        # Detached olive petiole, under 2 % of the lamina, with positive greenness.
        cv2.rectangle(self.image, (244, 455), (256, 540), (40, 120, 90), -1)
        # Gray cast shadow and blue scale dot, away from the leaf.
        cv2.rectangle(self.image, (420, 120), (480, 420), (150, 150, 150), -1)
        cv2.circle(self.image, (60, 60), 35, (200, 80, 20), -1)

    def test_brown_lamina_wins_over_petiole(self):
        mask, _ = segment_leaf_white_bg(self.image, sat_min=20)
        self.assertEqual(mask[250, 250], 255, "lamina missing from mask")
        self.assertEqual(mask[500, 250], 0, "tiny detached petiole kept")
        self.assertEqual(mask[270, 450], 0, "gray shadow kept")
        self.assertEqual(mask[60, 60], 0, "blue scale dot kept")

    def test_keeps_fragments_of_at_least_two_percent(self):
        # A detached piece of about 6 % of the lamina belongs to the leaf.
        cv2.circle(self.image, (90, 500), 40, (60, 100, 140), -1)
        mask, _ = segment_leaf_white_bg(self.image, sat_min=20)
        self.assertEqual(mask[250, 250], 255, "lamina missing from mask")
        self.assertEqual(mask[500, 90], 255, "large fragment dropped")


class MixedDamageTest(unittest.TestCase):
    def test_native_batch_keeps_lesions_hole_and_narrow_marginal_notch(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from segmentation.segment_intact import process_batch

        image = np.full((240, 280, 3), 242, np.uint8)
        expected = np.zeros((240, 280), bool)
        expected[24:215, 24:255] = True
        expected[61:105, 125:146] = False
        expected[138:144, 240:255] = False
        image[expected] = (40, 136, 65)
        image[61:105, 105:125] = (199, 214, 223)  # pale tissue touching the hole
        image[159:184, 62:90] = (32, 49, 70)     # dark brown tissue
        image[110:129, 177:200] = (179, 205, 221)
        mask, rgb = segment_leaf_white_bg(image, sat_min=20)
        np.testing.assert_array_equal(mask, expected.astype(np.uint8) * 255)
        np.testing.assert_array_equal(rgb[expected], image[expected])
        self.assertTrue(np.all(rgb[~expected] == 255))

        with TemporaryDirectory() as folder:
            source, output = Path(folder) / "input", Path(folder) / "output"
            source.mkdir()
            self.assertTrue(cv2.imwrite(str(source / "mixed.png"), image))
            self.assertTrue(cv2.imwrite(str(source / "copy.png"), image))
            journal = Path(folder) / "batch.sqlite3"
            process_batch(source, output, journal_path=journal)
            for name in ("mixed", "copy"):
                saved = cv2.imread(str(output / "masks" / f"{name}_mask.png"), 0)
                np.testing.assert_array_equal(saved, mask)
                self.assertTrue((output / "visible_masks" / f"{name}_mask.png").is_file())
                meta = json.loads((output / "metadata" / f"{name}.json").read_text(encoding="utf8"))
                self.assertEqual(meta["output_size"], [280, 240])
                self.assertGreater(meta["segmentation"]["recovered_enclosed_tissue_px"], 0)


if __name__ == "__main__":
    unittest.main()
