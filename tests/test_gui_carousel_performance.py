"""Regression checks for GUI-only carousel caching and navigation."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch

from PIL import Image

from gui.widgets.image_carousel import ImageCarousel, _decoded_preview


class CarouselPerformanceTests(unittest.TestCase):
    def test_cache_is_invalidated_when_source_changes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'photo.png'
            Image.new('RGB', (10, 10), (0, 0, 0)).save(path)
            def load():
                stat = path.stat()
                return _decoded_preview(path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            first = load()
            self.assertIs(load(), first)
            Image.new('RGB', (10, 10), (255, 0, 0)).save(path)
            self.assertEqual(load().getpixel((0, 0)), (255, 0, 0))

    def test_job_completion_refreshes_only_the_visible_preview(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from gui.app import HerbivoraApp

        app = SimpleNamespace(_tabs=SimpleNamespace(get=lambda: "4. Analysis"),
                              _refresh_carousel_for_tab=Mock(), _segment_tab=Mock())
        HerbivoraApp._refresh_active_preview(app, segment_show_results=True)
        app._refresh_carousel_for_tab.assert_called_once_with("4. Analysis")
        app._segment_tab.refresh_preview.assert_not_called()

    def test_script_preparation_runs_in_worker_before_launch(self):
        from gui.runner import JobRunner, JobStatus

        with TemporaryDirectory() as folder:
            script = Path(folder) / "job.py"
            script.write_text("import sys; print(sys.argv[1])", encoding="utf-8")
            entered = threading.Event()
            unblocked = threading.Event()
            finished = threading.Event()
            results, lines = [], []

            def prepare():
                entered.set()
                if not unblocked.wait(5):
                    raise RuntimeError("The caller did not return while preparation ran")
                return ["prepared value"]

            def done(result):
                results.append(result)
                finished.set()

            runner = JobRunner(lines.append, done)
            runner.run_script(script, [], prepare_args=prepare)
            self.assertTrue(entered.wait(5))
            self.assertTrue(runner.is_running)
            unblocked.set()
            self.assertTrue(finished.wait(15))
            self.assertEqual(results[0].status, JobStatus.SUCCESS)
            self.assertIn("prepared value", lines)

    def test_subprocess_reports_progress_before_exit_and_can_be_cancelled(self):
        from gui.runner import JobRunner, JobStatus

        with TemporaryDirectory() as folder:
            script = Path(folder) / "job.py"
            script.write_text("import time\nprint('refining')\ntime.sleep(30)\n", encoding="utf-8")
            progress, finished = threading.Event(), threading.Event()
            results = []

            def done(result):
                results.append(result)
                finished.set()

            runner = JobRunner(lambda line: progress.set() if line == "refining" else None, done)
            runner.run_script(script, [])
            try:
                self.assertTrue(progress.wait(8))
                self.assertTrue(runner.is_running)
                proc = runner._proc
            finally:
                runner.cancel()
                self.assertTrue(finished.wait(8))
            self.assertEqual(results[0].status, JobStatus.CANCELLED)
            self.assertIsNotNone(proc.poll())

    @unittest.skipUnless(os.getenv("HERBIVORA_REVIEW_GUI_TEST"), "Optional Tk smoke test")
    def test_damage_preview_loads_off_thread_and_discards_stale_request(self):
        import numpy as np
        from gui.state import ProjectState
        from gui.widgets.damage_editor import DamageEditorCarousel

        with TemporaryDirectory() as folder:
            root = tk.Tk()
            root.withdraw()
            worker_started, release = threading.Event(), threading.Event()
            main_thread = threading.get_ident()
            thread_ids = []
            try:
                paths = [Path(folder) / name for name in ("one_analyzed.jpg", "two_analyzed.jpg")]
                for path in paths:
                    path.touch()
                carousel = DamageEditorCarousel(root, ProjectState(output_dir=folder))
                rgb = np.zeros((4, 4, 3), dtype=np.uint8)
                mask = np.ones((4, 4), dtype=bool)

                def preview(path, out):
                    thread_ids.append(threading.get_ident())
                    if path == paths[0]:
                        worker_started.set()
                        release.wait(5)
                    return rgb, mask, mask, {}, Image.fromarray(rgb)

                with patch.object(carousel, "_load_damage_preview", side_effect=preview), \
                        patch.object(carousel, "_update_metrics_label"):
                    carousel.set_paths(paths)
                    self.assertTrue(worker_started.wait(3))
                    self.assertIsNone(carousel._analyzed_path)
                    carousel.next_image()
                    release.set()
                    deadline = time.monotonic() + 5
                    while carousel._preview_future is not None and time.monotonic() < deadline:
                        root.update()
                        time.sleep(.01)
                    self.assertEqual(carousel._analyzed_path, paths[1])
                    self.assertEqual(len(thread_ids), 2)
                    self.assertNotIn(main_thread, thread_ids)
            finally:
                release.set()
                root.destroy()

    @unittest.skipUnless(os.getenv('HERBIVORA_REVIEW_GUI_TEST'), 'Optional Tk smoke test')
    def test_navigation_reuses_source_snapshot_and_edit_buffer_is_private(self):
        with TemporaryDirectory() as folder:
            root = tk.Tk()
            root.withdraw()
            try:
                from gui.widgets.folder_picker import PathPickerRow

                picker = PathPickerRow(root, "Output")
                changed = []
                picker.set_change_callback(lambda: changed.append(picker.get()))
                picker.set(folder, notify=False)
                self.assertEqual(changed, [])
                picker.set(folder + "/other")
                self.assertEqual(changed, [folder + "/other"])
                paths = [Path(folder) / name for name in ('one.png', 'two.png')]
                for path in paths:
                    Image.new('RGB', (24, 24), 'blue').save(path)
                scans = []
                def provider():
                    scans.append(True)
                    return [path for path in paths if path.exists()]
                carousel = ImageCarousel(root, eraser_enabled=True)
                carousel.set_sources({'Test': provider})
                carousel.next_image()
                self.assertEqual(carousel.current_path, paths[1])
                carousel.prev_image()
                self.assertEqual(carousel.current_path, paths[0])
                self.assertEqual(len(scans), 1)
                edited = carousel._load_pil_from_path(paths[0])
                edited.putpixel((0, 0), (255, 0, 0))
                self.assertEqual(carousel._load_pil_from_path(paths[0]).getpixel((0, 0)), (0, 0, 255))
                paths[1].unlink()
                carousel.next_image()
                self.assertEqual(carousel.current_path, paths[0])
                self.assertEqual(len(scans), 2)
            finally:
                root.destroy()

