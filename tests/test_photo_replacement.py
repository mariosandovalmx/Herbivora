import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from gui.photo_replacement import PhotoReplacement


class PhotoReplacementTests(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        root = Path(storage.name)
        self.input = root / "input"
        self.input.mkdir()
        self.original = self.input / "leaf.png"
        photo = Image.new("RGB", (65, 60), "white")
        ImageDraw.Draw(photo).ellipse((7, 6, 57, 54), fill="green")
        photo.save(self.original)
        self.out = root / "results"
        self.seg = self.out / "segmentation"
        for directory in ("white_bg", "masks", "metadata"):
            (self.seg / directory).mkdir(parents=True)
        self.crop = self.seg / "white_bg" / "leaf.png"
        self.mask = self.seg / "masks" / "leaf_mask.png"
        Image.new("RGB", (22, 22), "blue").save(self.crop)
        Image.new("L", (22, 22), 255).save(self.mask)
        self.other = self.seg / "white_bg" / "leaf_other.png"
        Image.new("RGB", (17, 17), "red").save(self.other)
        self.old = {path: path.read_bytes() for path in (self.original, self.crop, self.mask, self.other)}
        self.replacement = PhotoReplacement(self.original, self.out, self.crop, self.input)
        self.addCleanup(self.replacement.close)

    def stage(self, *, empty=False, method="intact"):
        segment = self.replacement.staged_output / "segmentation"
        for folder in ("white_bg", "masks", "metadata"):
            (segment / folder).mkdir(parents=True)
        Image.new("RGB", (31, 31), "green").save(segment / "white_bg" / "leaf_white_bg.png")
        Image.new("L", (31, 31), 0 if empty else 255).save(segment / "masks" / "leaf_mask.png")
        if method != "interactive_mobilesam":
            (segment / "metadata" / "leaf.json").write_text('{"scale_factor": 1.0}')

    def test_replaces_only_the_selected_photo_and_invalidates_its_measurement(self):
        self.stage()
        analyzed = self.out / "analyzed"
        analyzed.mkdir()
        other_overlay = analyzed / "leaf_other_analyzed.jpg"
        other_overlay.touch()
        selected_overlay = analyzed / "leaf_analyzed.jpg"
        selected_overlay.touch()
        table = analyzed / "results.csv"
        table.write_text("image_name,damage_pct\nleaf.png,11\nleaf_other.png,12\n")
        self.assertEqual(self.replacement.publish("intact"), self.crop)
        with Image.open(self.crop) as crop, Image.open(self.mask) as mask:
            self.assertEqual(crop.size, (31, 31))
            self.assertEqual(crop.size, mask.size)
        provenance = json.loads((self.seg / "metadata" / "leaf.json").read_text())
        self.assertEqual(provenance["output_path"], str(self.crop))
        self.assertEqual(provenance["segmentation_method"], "intact")
        self.assertFalse(selected_overlay.exists())
        self.assertTrue(other_overlay.exists())
        with table.open(newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [{"image_name": "leaf_other.png", "damage_pct": "12"}])
        self.assertEqual(self.original.read_bytes(), self.old[self.original])
        self.assertEqual(self.other.read_bytes(), self.old[self.other])

    def test_otsu_replacement_accepts_downscaled_binary_mask(self):
        import cv2
        import numpy as np

        from image_io import load_bgr
        from segmentation.segment_intact import _resize_to_max, process_batch, segment_leaf_white_bg

        photo = Image.new("RGB", (1457, 1083), "white")
        ImageDraw.Draw(photo).ellipse((121, 100, 1211, 947), fill="green")
        photo.save(self.original)
        self.replacement.close()
        self.replacement = PhotoReplacement(self.original, self.out, self.crop, self.input)
        self.addCleanup(self.replacement.close)
        raw_mask, _ = segment_leaf_white_bg(load_bgr(self.original), sat_min=20)
        interpolated = _resize_to_max(raw_mask, 1024)
        self.assertTrue(np.any((interpolated > 0) & (interpolated < 255)))

        stage = self.replacement.staged_output / "segmentation"
        process_batch(self.replacement.input, stage, output_size=1024)
        self.assertEqual(self.replacement.publish("intact"), self.crop)

        with Image.open(self.crop) as crop, Image.open(self.mask) as mask:
            self.assertEqual(crop.size, mask.size)
            self.assertEqual(max(crop.size), 1024)
            np.testing.assert_array_equal(np.array(mask), (interpolated > 127).astype(np.uint8) * 255)
        self.assertEqual(self.other.read_bytes(), self.old[self.other])

    def test_empty_mask_leaves_previous_files_intact(self):
        self.stage(empty=True)
        with self.assertRaisesRegex(ValueError, "new mask is empty"):
            self.replacement.publish("intact")
        self.assertEqual({path: path.read_bytes() for path in self.old}, self.old)

    def test_recovers_previous_pair_if_replacing_the_mask_fails(self):
        self.stage(method="interactive_mobilesam")
        original_replace = Path.replace

        def failing_replace(path, destination):
            if destination == self.mask and path.name == "leaf_mask.png":
                raise PermissionError("locked mask")
            return original_replace(path, destination)

        with patch.object(Path, "replace", new=failing_replace):
            with self.assertRaisesRegex(PermissionError, "locked mask"):
                self.replacement.publish("interactive_mobilesam")
        self.assertEqual({path: path.read_bytes() for path in self.old}, self.old)


if __name__ == "__main__":
    unittest.main()
