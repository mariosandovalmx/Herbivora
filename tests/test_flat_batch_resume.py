import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from PIL import Image

from gui.batch_journal import BatchJournal, batch_database, file_stamp, flat_inventory, select_batch_derivatives
from gui.widgets.batch_board import inspect_inputs, work_rows


class FlatBatchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source = root / "photos"
        self.output = root / "results"
        self.source.mkdir()
        self.photo = self.source / "leaf.png"
        Image.new("RGB", (10, 10), "green").save(self.photo)

    def test_inventory_checks_conflicts_corrupt_images_and_ignores_subfolders(self):
        Image.new("RGB", (10, 10), "green").save(self.source / "leaf.jpg")
        (self.source / "bad.png").write_bytes(b"not an image")
        (self.source / "nested").mkdir()
        Image.new("RGB", (8, 8)).save(self.source / "nested" / "other.png")
        self.assertEqual(len(flat_inventory(self.source)), 3)
        issues = {path.name: reason for path, reason, _ in inspect_inputs(self.source)}
        self.assertEqual(issues["leaf.png"], "Conflicting output name")
        self.assertEqual(issues["leaf.jpg"], "Conflicting output name")
        self.assertIn("Unreadable image", issues["bad.png"])

    def test_reopen_skips_only_verified_checkpoint_and_selects_current_derivative(self):
        folder = self.output / "segmentation" / "white_bg"
        folder.mkdir(parents=True)
        selected = folder / "leaf_white_bg.png"
        old = folder / "leaf.png"
        stray = folder / "removed.png"
        for path in (selected, old, stray):
            Image.new("RGB", (10, 10)).save(path)
        database = batch_database(self.source, self.output)
        journal = BatchJournal(database)
        signature = journal.signature(file_stamp(self.photo), "intact")
        journal.save("Segmentation", self.photo.name, signature, "Done", payload=selected.name)
        reopened = BatchJournal(database)
        self.assertEqual(reopened.lookup("Segmentation", self.photo.name, signature, [selected]),
                         ("Done", selected.name))
        self.assertEqual(select_batch_derivatives(self.source, reopened, folder.iterdir()), [selected])
        self.assertIsNone(reopened.lookup("Segmentation", self.photo.name, "changed params", [selected]))
        selected.unlink()
        self.assertIsNone(reopened.lookup("Segmentation", self.photo.name, signature, [selected]))
        reopened.save("Segmentation", self.photo.name, signature, "Running")
        rows = list(work_rows(inspect_inputs(self.source), self.output,
                              reopened.snapshot(database), active_stage=None))
        self.assertEqual(rows[0][1][0], "Interrupted")
        self.assertEqual(select_batch_derivatives(self.source, reopened, folder.iterdir()), [])

    def test_enclosed_gap_advisory_preserves_real_problems(self):
        crop = self.output / "segmentation" / "white_bg" / "leaf.png"
        mask = self.output / "segmentation" / "masks" / "leaf_mask.png"
        crop.parent.mkdir(parents=True)
        mask.parent.mkdir(parents=True)
        Image.new("RGB", (10, 10), "white").save(crop)
        Image.new("L", (10, 10), 255).save(mask)
        inventory = inspect_inputs(self.source)
        stamps = [file_stamp(self.photo)]
        key = ("Segmentation", self.photo.name)

        def state(reason):
            rows = list(work_rows(inventory, self.output, {key: ("Review", reason, stamps, crop.name)}, None))
            return rows[0][1][0]

        for note in ("unverified_background_at_enclosed_gaps", "ambiguous_enclosed_tissue"):
            self.assertEqual(state(note), "Advisory")
        self.assertEqual(state("unverified_background_at_enclosed_gaps, ambiguous_prior"), "Review")
        Image.new("L", (10, 10), 0).save(mask)
        self.assertEqual(state("unverified_background_at_enclosed_gaps"), "Failed")

    def test_analysis_preserves_errors_and_explains_stale_masks(self):
        crop = self.output / "segmentation" / "white_bg" / "leaf.png"
        mask = self.output / "segmentation" / "masks" / "leaf_mask.png"
        crop.parent.mkdir(parents=True)
        mask.parent.mkdir(parents=True)
        Image.new("RGB", (10, 10), "white").save(crop)
        Image.new("L", (10, 10), 255).save(mask)
        records = {("Analysis", crop.name): (
            "Failed", "Could not read contour mask", [file_stamp(crop), file_stamp(mask)], None,
        )}
        inventory = inspect_inputs(self.source)
        row, = work_rows(inventory, self.output, records, None)
        self.assertEqual((row[1][2], row[2][2]), ("Failed", "Could not read contour mask"))
        mask.unlink()
        row, = work_rows(inventory, self.output, records, None)
        self.assertEqual(row[1][2], "Stale")
        self.assertIn("Contour mask changed", row[2][2])

    def test_resume_restores_project_without_changing_startup_defaults(self):
        from gui.batch_journal import recent_batch, remember_batch, saved_batch_settings
        from gui.state import ProjectState, load_config

        state = ProjectState(input_dir=str(self.source), output_dir=str(self.output),
                             segmentation_method="intact", contour_morphology="lobed",
                             white_hole_min_area=7)
        with patch("gui.state._config_path", return_value=self.source.parent / "config.json"):
            remember_batch(state)
            self.assertEqual(recent_batch(), (self.source, self.output))
            self.assertEqual(ProjectState(**saved_batch_settings(*recent_batch())), state)
            self.assertEqual(load_config(), ProjectState())

    def test_birefnet_cancel_then_resume_visits_each_photo_once(self):
        import sys
        from types import SimpleNamespace

        from gui.interactive_sam_session import InteractiveSamSession

        second = self.source / "second.png"
        Image.new("RGB", (10, 10), "green").save(second)
        journal = batch_database(self.source, self.output)
        seen = []

        def process_image(path, dest, *_args, **_kwargs):
            seen.append(path.name)
            for folder, filename in (
                ("white_bg", f"{path.stem}.png"), ("masks", f"{path.stem}_mask.png"),
                ("metadata", f"{path.stem}.json"),
            ):
                target = dest / folder / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"test fixture")
            return {"output_path": str(path)}

        backend = SimpleNamespace(_load_cfg=lambda *a: {"hybrid": {"mode": "evidence"},
                                  "segmentation_resolution": 1024, "output_size": 1024},
                                  process_image=process_image)
        with patch.dict(sys.modules, {"run_pipeline": backend}), \
                patch.object(InteractiveSamSession, "ensure_mobilesam"), \
                patch.object(InteractiveSamSession, "ensure_birefnet"):
            InteractiveSamSession().run_folder_batch(
                self.source, self.output / "segmentation", hybrid_mode="evidence",
                journal_path=journal, should_cancel=lambda: len(seen) == 1,
            )
            self.assertEqual(seen, [self.photo.name])
            InteractiveSamSession().run_folder_batch(
                self.source, self.output / "segmentation", hybrid_mode="evidence", journal_path=journal,
            )
            self.assertEqual(seen, [self.photo.name, second.name])

    @unittest.skipUnless(os.getenv("HERBIVORA_REVIEW_GUI_TEST"), "Optional Tk smoke test")
    def test_board_filters_and_opens_named_photo(self):
        import tkinter as tk
        from gui.widgets.batch_board import BatchBoard

        root = tk.Tk()
        root.withdraw()
        opened = []
        board = BatchBoard(root, self.source, self.output, lambda: None,
                           lambda *args: opened.append(args), lambda: None)
        try:
            deadline = time.monotonic() + 8
            while not board.table.exists(self.photo.name) and time.monotonic() < deadline:
                root.update()
                time.sleep(.025)
            self.assertTrue(board.table.exists(self.photo.name))
            board.table.selection_set(self.photo.name)
            board.open_selected()
            self.assertEqual(opened, [("Segmentation", self.photo, None, "Pending")])
            board.status.set("Failed")
            board.refresh()
            self.assertFalse(board.table.exists(self.photo.name))
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
