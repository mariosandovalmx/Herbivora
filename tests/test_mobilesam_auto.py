"""Method D: fusion rules, second pass, batch journal and replacement. No model weights needed."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.batch_journal import BatchJournal, batch_database
from gui.interactive_sam_session import InteractiveSamSession
from gui.photo_replacement import PhotoReplacement
from segmentation.mobilesam_auto import REVIEW_NOTES, AutoSegmenter, fuse

GREEN, BROWN, PAPER, BLUE = (50, 120, 60), (40, 70, 120), (225, 228, 230), (200, 60, 20)


def leaf_photo():
    """Leaf with one hole, one bite, one brown lesion, and a blue scale circle beside it."""
    image = np.full((600, 800, 3), PAPER, np.uint8)
    outline = np.zeros((600, 800), np.uint8)
    cv2.ellipse(outline, (430, 300), (240, 170), 0, 0, 360, 1, -1)
    tissue = outline.copy()
    cv2.circle(tissue, (380, 260), 14, 0, -1)
    cv2.circle(tissue, (430, 130), 40, 0, -1)
    image[tissue > 0] = GREEN
    cv2.circle(image, (520, 340), 45, BROWN, -1)
    cv2.circle(image, (80, 80), 30, BLUE, -1)
    return image, tissue > 0, outline > 0


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.image, self.tissue, self.outline = leaf_photo()

    def test_opens_hole_and_bite_and_keeps_brown_tissue(self):
        # MobileSAM fills the hole and the bite, as it did on real photos.
        mask, info = fuse(self.image, self.tissue, lambda box, points: (self.outline, 0.95))
        self.assertFalse(mask[260, 380])
        self.assertFalse(mask[140, 430])
        self.assertTrue(mask[340, 520])
        self.assertFalse(mask[80, 80])
        self.assertLess((mask ^ self.tissue).sum(), 0.005 * self.tissue.sum())
        self.assertEqual(info["flags"], [])

    def test_restores_margin_that_mobilesam_missed_and_flags_it(self):
        half = self.outline.copy()
        half[:, 430:] = False
        mask, info = fuse(self.image, self.tissue, lambda box, points: (half, 0.95))
        self.assertTrue(mask[300, 600])
        self.assertIn("mobilesam_missed_tissue", info["flags"])

    def test_wrong_object_is_flagged(self):
        circle = np.zeros_like(self.outline)
        cv2.circle(view := circle.astype(np.uint8), (80, 80), 30, 1, -1)
        _, info = fuse(self.image, view > 0, lambda box, points: (view > 0, 0.95))
        self.assertTrue(info["flags"])

    def test_empty_inputs_never_pass_silently(self):
        empty = np.zeros_like(self.outline)
        self.assertEqual(fuse(self.image, empty, None)[1]["flags"], ["empty_premask"])
        self.assertEqual(fuse(self.image, self.tissue, lambda *_: (None, 0.0))[1]["flags"], ["mobilesam_empty"])


class SecondPassTests(unittest.TestCase):
    def setUp(self):
        self.image, self.tissue, self.outline = leaf_photo()

    def engine(self, sam_mask, birefnet):
        engine = AutoSegmenter({}, Mock(), birefnet, "cpu", log=lambda _line: None)
        engine._prompter = lambda image: (lambda box, points: (sam_mask, 0.95))
        return engine

    def test_clear_photo_does_not_request_birefnet(self):
        birefnet = Mock()
        mask, meta = self.engine(self.outline, birefnet)(self.image, {"found": False})
        birefnet.assert_not_called()
        self.assertTrue(meta["accepted"])
        self.assertFalse(meta["birefnet_ran"])
        self.assertTrue(mask.any())

    def test_flagged_photo_uses_birefnet_and_disagreement_stays_flagged(self):
        results = [(np.where(np.arange(800) < 430, self.tissue, False), {"flags": ["outline_disagreement"]}),
                   (self.tissue, {"flags": []})]
        with patch("segmentation.mobilesam_auto.fuse", side_effect=results), patch(
            "segmentation.birefnet_mobilesam.utils.segmentation_utils.run_birefnet", return_value=self.tissue.copy()
        ):
            mask, meta = self.engine(self.outline, Mock())(self.image, {"found": True, "bbox": (50, 50, 60, 60)})
        np.testing.assert_array_equal(mask, self.tissue)
        self.assertEqual(meta["abstain_reasons"], ["passes_disagree"])
        self.assertEqual(meta["first_pass_flags"], ["outline_disagreement"])
        self.assertTrue(meta["review_required"])

    def test_unavailable_birefnet_keeps_first_mask_for_review_and_is_not_retried(self):
        birefnet = Mock(side_effect=RuntimeError("offline"))
        half = self.outline.copy()
        half[:, 430:] = False
        engine = self.engine(half, birefnet)
        for _ in range(2):
            mask, meta = engine(self.image, {"found": False})
            self.assertTrue(mask.any())
            self.assertIn("birefnet_unavailable", meta["abstain_reasons"])
            self.assertFalse(meta["accepted"])
        birefnet.assert_called_once()


class ProjectTests(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.source, self.output = Path(storage.name) / "in", Path(storage.name) / "out"
        self.source.mkdir()
        self.image, self.tissue, _ = leaf_photo()
        cv2.imwrite(str(self.source / "leaf.png"), self.image)
        self.flags = []

    def run_batch(self, output=None, source=None, **options):
        def segmenter(image, circle):
            return self.tissue.copy(), {"accepted": not self.flags, "review_required": bool(self.flags),
                                        "abstain_reasons": list(self.flags), "fallback_used": "none"}

        session = InteractiveSamSession()
        with patch.object(session, "_automatic_segmenter", return_value=segmenter), \
                patch.object(session, "ensure_mobilesam") as sam, patch.object(session, "ensure_birefnet") as birefnet:
            result = session.run_folder_batch(source or self.source, output or self.output / "segmentation",
                                              output_size=0, automatic=True, **options)
        sam.assert_not_called()
        birefnet.assert_not_called()
        return result

    def test_batch_writes_standard_outputs_and_exact_mask(self):
        before = (self.source / "leaf.png").read_bytes()
        self.assertEqual(self.run_batch(), (1, 0))
        seg = self.output / "segmentation"
        mask = cv2.imread(str(seg / "masks/leaf_mask.png"), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(mask > 0, self.tissue)
        np.testing.assert_array_equal(cv2.imread(str(seg / "visible_masks/leaf_mask.png"), 0), mask)
        white = cv2.imread(str(seg / "white_bg/leaf.png"))
        self.assertTrue((white[~self.tissue] == 255).all())
        np.testing.assert_array_equal(white[self.tissue], self.image[self.tissue])
        meta = json.loads((seg / "metadata/leaf.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["scale_source"], "original_photo")
        self.assertEqual(meta["output_size"], [800, 600])
        self.assertTrue(meta["circle"]["found"])
        self.assertEqual((self.source / "leaf.png").read_bytes(), before)

    def test_no_scale_mode_does_not_record_a_circle(self):
        self.run_batch(remove_blue=False)
        meta = json.loads((self.output / "segmentation/metadata/leaf.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["circle"]["found"])

    def test_journal_records_readable_review_and_resumes(self):
        self.flags = ["passes_disagree"]
        journal = batch_database(self.source, self.output)
        self.assertEqual(self.run_batch(journal_path=journal), (1, 0))
        status, detail, _, payload = BatchJournal.snapshot(journal)[("Segmentation", "leaf.png")]
        self.assertEqual((status, detail, payload), ("Review", REVIEW_NOTES["passes_disagree"], "leaf.png"))
        self.assertEqual(self.run_batch(journal_path=journal), (0, 0))

    def test_reanalysis_replaces_the_selected_photo(self):
        self.run_batch()
        crop = self.output / "segmentation/white_bg/leaf.png"
        replacement = PhotoReplacement(self.source / "leaf.png", self.output, crop, self.source)
        self.addCleanup(replacement.close)
        self.tissue[:, :300] = False
        self.run_batch(replacement.staged_output / "segmentation", replacement.input)
        self.assertEqual(replacement.publish("mobilesam_auto"), crop)
        mask = cv2.imread(str(self.output / "segmentation/masks/leaf_mask.png"), 0)
        np.testing.assert_array_equal(mask > 0, self.tissue)
        meta = json.loads((self.output / "segmentation/metadata/leaf.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["segmentation_method"], "mobilesam_auto")


class SelectionTests(unittest.TestCase):
    def test_method_d_is_added_and_default_is_unchanged(self):
        from gui.paths import SEGMENT_METHOD_CHOICES, SEGMENT_METHOD_LABELS
        from gui.state import ProjectState

        self.assertEqual(set(SEGMENT_METHOD_CHOICES), set(SEGMENT_METHOD_LABELS))
        self.assertEqual(SEGMENT_METHOD_LABELS["mobilesam_auto"], "D. MobileSAM automatic")
        self.assertEqual(ProjectState().validate_segmentation_method(), "birefnet_mobilesam")
        self.assertEqual(ProjectState(segmentation_method="mobilesam_auto").validate_segmentation_method(),
                         "mobilesam_auto")

    def test_every_method_has_one_group(self):
        from gui.paths import SEGMENT_METHOD_CHOICES, SEGMENT_METHOD_GROUPS

        self.assertEqual(SEGMENT_METHOD_GROUPS["Auto"], ("birefnet_mobilesam", "intact", "mobilesam_auto"))
        self.assertEqual(SEGMENT_METHOD_GROUPS["Manual"], ("interactive_mobilesam",))
        self.assertCountEqual([key for keys in SEGMENT_METHOD_GROUPS.values() for key in keys], SEGMENT_METHOD_CHOICES)

    def test_reanalyze_dispatches_method_d_only(self):
        from gui.app import HerbivoraApp

        replacement = SimpleNamespace(source=Path("leaf.jpg"), input=Path("in"), staged_output=Path("out"))
        for method, automatic in (("mobilesam_auto", True), ("birefnet_mobilesam", False)):
            app = SimpleNamespace(_run_birefnet_inprocess=Mock())
            HerbivoraApp._on_reanalyze(app, method, replacement, None)
            options = app._run_birefnet_inprocess.call_args.kwargs
            self.assertEqual(options.get("automatic", False), automatic)
            self.assertTrue(options["is_reanalyze"])


if __name__ == "__main__":
    unittest.main()
