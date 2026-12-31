"""Project and GUI integration tests for the existing MobileSAM reviewer."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from gui.project_review import archived_session, project_session
from segmentation.leafsnap_review import Photo, Session, png, digest, rgb_digest


def photo(path, green=110):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (340, 210), "#f2f2f2")
    ImageDraw.Draw(image).ellipse((77, 58, 258, 152), fill=(31, green, 51))
    image.save(path, quality=93)


def binary():
    mask = np.zeros((210, 340), dtype=bool)
    mask[76:132, 100:240] = True
    return mask


class ProjectReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name)
        self.source = self.workspace / "input"
        self.output = self.workspace / "output"

    def test_startup_defaults_ignore_previous_processing_choices(self):
        from gui.state import ProjectState, load_config
        settings = self.workspace / "config.json"
        settings.write_text(json.dumps({"segmentation_method": "interactive_mobilesam",
                                        "multi_leaf_photos": True, "contour_morphology": "lobed",
                                        "mobilesam_model": "custom.pt"}), encoding="utf-8")
        with patch("gui.state._config_path", return_value=settings):
            state = load_config()
        self.assertEqual(state, ProjectState(mobilesam_model="custom.pt"))

    def test_classified_images_are_visible_to_native_analysis(self):
        from analyze_leaves import collect_leaf_pairs

        p1 = self.source / "lab/acer_rubrum/leaf.jpg"
        p2 = self.source / "field/quercus_rubra/leaf.jpg"
        photo(p1)
        photo(p2, 92)
        originals = {p: p.read_bytes() for p in (p1, p2)}
        session = project_session(self.source, self.output)
        for original in session.queue.values():
            session.decide(original, mask=binary(), points=[[165, 105, 1]])
        self.assertFalse(session.final.exists())
        self.assertEqual(session.incorporate(), (2, 0))
        self.assertEqual(len(collect_leaf_pairs(str(session.final))), 2)
        for entry in session.queue.values():
            native_rgb, native_mask, category_rgb, category_mask = (
                session.final / name for name in session.output_names(entry)
            )
            self.assertEqual(category_rgb.parent, session.final / "by_category" / entry.kind / entry.species)
            self.assertEqual(native_rgb.read_bytes(), category_rgb.read_bytes())
            self.assertEqual(native_mask.read_bytes(), category_mask.read_bytes())
            with Image.open(native_rgb) as rgb, Image.open(native_mask) as mask:
                self.assertEqual(rgb.size, (340, 210))
                np.testing.assert_array_equal(np.asarray(mask), binary() * 255)
                self.assertTrue(np.all(np.asarray(rgb)[~binary()] == 255))
        self.assertEqual(project_session(self.source, self.output).counts(), {"incorporada": 2})
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)

    def test_existing_herbivora_pairs_are_preserved(self):
        photo(self.source / "old.jpg")
        photo(self.source / "next.jpg", 135)
        session = project_session(self.source, self.source)
        old = session.queue["old.jpg"]
        rgb, mask = (session.final / n for n in session.output_names(old))
        for path, content in ((rgb, png(session.read(old))), (mask, png(binary().astype("uint8") * 255))):
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        snapshot = (rgb.read_bytes(), mask.read_bytes())
        session = project_session(self.source, self.source)
        self.assertEqual(session.states()["old.jpg"], "existing")
        with self.assertRaisesRegex(ValueError, "already exists"):
            session.decide(old, mask=binary(), points=[[165, 105, 1]])
        session.decide(session.queue["next.jpg"], mask=binary(), points=[[165, 105, 1]])
        self.assertEqual(session.incorporate(), (1, 0))
        self.assertEqual(snapshot, (rgb.read_bytes(), mask.read_bytes()))
        self.assertEqual(project_session(self.source, self.source).counts(), {"existing": 1, "incorporada": 1})

    def test_reopens_a_moved_leafsnap_session(self):
        name = "lab/acer_rubrum/leaf.jpg"
        original = self.source / name
        photo(original)
        with Image.open(original) as image:
            rgb = np.asarray(image.convert("RGB"))
        docs = self.workspace / "documentation"
        folder = docs / "segmentacion_herbivora"
        folder.mkdir(parents=True)
        inventory = folder / "informe_por_imagen.csv"
        pending = folder / "revision_manual.csv"
        row = {"archivo": name, "tipo": "lab", "especie": "acer_rubrum",
               "sha256": digest(original.read_bytes()), "sha256_rgb": rgb_digest(rgb),
               "estado": "pendiente_revision"}
        for path in (inventory, pending):
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, list(row))
                writer.writeheader()
                writer.writerow(row)
        reports = docs / "mobilesam_interactivo"
        session = Session(self.source, pending, inventory, self.output, reports)
        original_photo = Photo.from_row(row, self.source)
        session.decide(original_photo, mask=binary(), points=[[165, 105, 1]])
        self.assertEqual(session.incorporate(), (1, 0))
        renamed = docs.rename(self.workspace / "moved")
        resumed = archived_session(renamed / "mobilesam_interactivo" / "sesion.sqlite3")
        self.assertEqual(resumed.counts(), {"incorporada": 1})
        self.assertEqual(resumed.output_names(original_photo), original_photo.destinations())

    def test_selected_queue_is_isolated_and_resumable(self):
        for name in ("a.jpg", "b.jpg", "c.jpg"):
            photo(self.source / name)
        batch = project_session(self.source, self.output)
        batch.decide(batch.queue["b.jpg"], mask=binary(), points=[[160, 100, 1]])
        selected = project_session(self.source, self.output, ["a.jpg"])
        self.assertEqual(list(selected.queue), ["a.jpg"])
        selected.decide(selected.queue["a.jpg"], mask=binary(), points=[[160, 100, 1]])
        self.assertEqual(selected.incorporate(), (1, 0))
        self.assertEqual(project_session(self.source, self.output).counts(), {"existing": 1, "aceptada": 1, "pendiente": 1})
        subset = project_session(self.source, self.output, ["c.jpg", "b.jpg"])
        again = project_session(self.source, self.output, ["b.jpg", "c.jpg"])
        self.assertEqual(subset.reports, again.reports)
        self.assertEqual(len(again.queue), 2)

    @unittest.skipUnless(os.getenv("HERBIVORA_REVIEW_GUI_TEST"), "Live GUI and MobileSAM smoke test")
    def test_run_opens_native_reviewer_and_publication_closes_it(self):
        from gui.app import HerbivoraApp
        from gui.main import _ensure_tcl_tk_env
        from gui.paths import SEGMENT_METHOD_LABELS
        from gui.state import ProjectState

        _ensure_tcl_tk_env()
        photo(self.source / "lab/acer_rubrum/leaf_a.jpg")
        photo(self.source / "field/acer_rubrum/leaf_b.jpg", 97)
        blue_photo = self.source / "field/acer_rubrum/leaf_b.jpg"
        with Image.open(blue_photo) as opened:
            image = opened.copy()
        ImageDraw.Draw(image).ellipse((16, 16, 48, 48), fill=(12, 42, 217))
        image.save(blue_photo, quality=95)
        expected = ProjectState(input_dir=str(self.source), output_dir=str(self.output))
        with patch("gui.app.load_config", return_value=expected), patch("gui.app.save_config"):
            app = HerbivoraApp()
            app.deiconify()
            self.addCleanup(lambda: app.destroy() if app.winfo_exists() else None)
            tab = app._segment_tab
            combo = tab._segmentation_method
            option = SEGMENT_METHOD_LABELS["interactive_mobilesam"]
            self.assertIn(option, combo.cget("values"))
            app._tabs.set("2. Segmentation")

            def wait(condition):
                deadline = time.monotonic() + 90
                while not condition() and time.monotonic() < deadline:
                    app.update()
                    time.sleep(.02)
                self.assertTrue(condition())

            with patch.object(tab, "_ensure_interactive_models_async"), \
                    patch.object(tab, "preload_birefnet_models_async"), \
                    patch("gui.leafsnap_review.messagebox.showinfo"), \
                    patch("gui.leafsnap_review.messagebox.showwarning",
                          side_effect=lambda title, text, **kw: self.fail(f"{title}: {text}")), \
                    patch("gui.project_review.messagebox.showerror",
                          side_effect=lambda title, text, **kw: self.fail(f"{title}: {text}")):
                combo._dropdown_callback(option)
                app.update()
                self.assertIsNone(tab._review_launcher)
                tab._run_button.invoke()
                launcher = tab._review_launcher
                self.assertIsNotNone(launcher)
                wait(lambda: launcher.review is not None)
                viewer = launcher.review
                self.assertTrue(viewer.root.title().endswith("Interactive Segmentation"))
                self.assertEqual(viewer.root.master, app)
                if os.name == "nt":
                    self.assertEqual(viewer.root.state(), "zoomed")
                self.assertIn("Pending 2", viewer.totals.get())
                viewer.mode.set("scale")
                viewer.change_mode()
                viewer.model.device_choice = os.environ["HERBIVORA_REVIEW_GUI_TEST"]
                viewer.model.limit_cpu_threads = True
                viewer.forward.invoke()
                self.assertEqual(viewer.index, 1)
                viewer.back.invoke()
                self.assertEqual(viewer.index, 0)
                def click_canvas(button, px, py):
                    wait(lambda: 0 in viewer.geometry and viewer.canvases[0].winfo_ismapped())
                    canvas = viewer.canvases[0]
                    x, y, w, h = viewer.geometry[0]
                    canvas.event_generate(button, x=x + round(px*w/340), y=y + round(py*h/210))
                    app.update()
                click_canvas("<Button-1>", 165, 105)
                wait(lambda: bool(viewer.candidates))
                click_canvas("<Button-3>", 8, 8)
                wait(lambda: bool(viewer.candidates))
                self.assertEqual(len(viewer.points), 2)
                self.assertFalse(viewer.candidates[0][0][8, 8])
                self.assertTrue(viewer.accept_button.instate(("disabled",)))
                viewer.geometry[0] = (0, 0, 340, 210)
                viewer.click(SimpleNamespace(x=32, y=32), 0, "scale")
                wait(lambda: viewer.circle is not None)
                viewer.diameter_text.set("0")
                self.assertTrue(viewer.accept_button.instate(("disabled",)))
                viewer.diameter_text.set("8,5")
                viewer.batch_diameter.set(True)
                viewer.diameter_changed()
                viewer.zoom_at(SimpleNamespace(x=165, y=105), 0, True)
                self.assertGreater(viewer.zoom, 1.0)
                viewer.fit_views()
                self.assertEqual(viewer.zoom, 1.0)
                original = viewer.photo
                viewer.forward.invoke()
                draft = viewer.session.draft(original)
                self.assertEqual(len(draft["points"]), 2)
                self.assertIsNotNone(draft["circle"])
                with patch("gui.leafsnap_review.simpledialog.askstring", return_value="Inspect petiole"):
                    viewer.defer()
                self.assertIn(viewer.photo.path, viewer.session.deferred_paths())
                viewer.back.invoke()
                wait(lambda: bool(viewer.candidates))
                self.assertEqual(viewer.get_diameter_mm(), 8.5)
                candidate, score = viewer.candidates[viewer.selected]
                candidate = candidate.copy()
                cx, cy = map(round, viewer.circle["center_px"])
                candidate[cy, cx] = True
                viewer.candidates[viewer.selected] = candidate, score
                expected_mask = viewer.preview_mask().copy()
                self.assertFalse(expected_mask[cy, cx])
                self.assertTrue(viewer.accept_button.instate(("!disabled",)))
                viewer.accept_button.invoke()
                viewer.skip_button.invoke()
                self.assertFalse(viewer.session.final.exists())
                from tkinter import ttk
                dialog = next(child for child in viewer.root.winfo_children()
                              if child.winfo_class() == "Toplevel")
                action_row = next(widget for widget in dialog.winfo_children()[0].winfo_children()
                                  if isinstance(widget, ttk.Frame))
                next(widget for widget in action_row.winfo_children()
                     if widget.cget("text") == "Process and Add").invoke()
                wait(lambda: not viewer.batch)
                self.assertEqual(viewer.session.counts(), {"incorporada": 1, "omitida": 1})
                mask_path = viewer.session.final / viewer.session.output_names(original)[1]
                with Image.open(mask_path) as mask:
                    np.testing.assert_array_equal(np.asarray(mask) > 0, expected_mask)
                self.assertIsNone(viewer.session.draft(original))
                self.assertEqual(viewer.session.get_setting("batch_diameter_mm"), "8.5")
                wait(lambda: not launcher.active)
                self.assertTrue(app.winfo_exists())
                self.assertEqual(tab._carousel.current_source_key, "Leaves (white_bg)")
                self.assertTrue(tab._carousel.current_path.is_file())
                with patch.object(tab, "_mobile_scale_defaults", return_value=("", 6.0)):
                    tab._open_review(photo_name="lab/acer_rubrum/leaf_a.jpg")
                    wait(lambda: launcher.review is not None)
                    viewer = launcher.review
                    self.assertTrue(viewer.single)
                    self.assertFalse(viewer.forward.winfo_manager())
                    wait(lambda: 0 in viewer.geometry)
                    with patch.object(viewer.model, "predict", side_effect=RuntimeError("test inference failure")), patch(
                        "gui.leafsnap_review.messagebox.showerror"
                    ) as error:
                        click_canvas("<Button-1>", 160, 103)
                        self.assertEqual(len(viewer.points), 1)
                        wait(lambda: error.called)
                        self.assertIn("test inference failure", viewer.status.get())
                    viewer.clear()
                    self.assertFalse(viewer.points)
                    click_canvas("<Button-1>", 160, 103)
                    wait(lambda: bool(viewer.candidates))
                    self.assertTrue(viewer.accept_button.instate(("disabled",)))
                    viewer.close()
                    wait(lambda: not launcher.active)
                    session_file = viewer.session.final / viewer.session.output_names(viewer.photo)[1]
                    self.assertFalse(session_file.exists())
                    tab._open_review(photo_name="lab/acer_rubrum/leaf_a.jpg")
                    wait(lambda: launcher.review is not None)
                    viewer = launcher.review
                    viewer.mode.set("leaf")
                    viewer.change_mode()
                    wait(lambda: bool(viewer.candidates))
                    viewer.undo()
                    self.assertFalse(viewer.points)
                    wait(lambda: 0 in viewer.geometry)
                    click_canvas("<Button-1>", 165, 105)
                    wait(lambda: bool(viewer.candidates))
                    viewer.accept_button.invoke()
                    wait(lambda: not launcher.active)
                    self.assertTrue(session_file.is_file())
                    self.assertFalse(tab._carousel._point_click_active)
                    self.assertFalse(tab._warn_banner.winfo_manager())
                    self.assertEqual(tab._carousel.current_source_key, "Leaves (white_bg)")
                for method in ("intact", "birefnet_mobilesam"):
                    combo._dropdown_callback(SEGMENT_METHOD_LABELS[method])
                    self.assertEqual(app._state.segmentation_method, method)
                    self.assertFalse(launcher.active)


if __name__ == "__main__":
    unittest.main()


