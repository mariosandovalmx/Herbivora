"""LeafSnap review regression tests. Set HERBIVORA_REVIEW_GUI_TEST=cuda or cpu for live SAM."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from segmentation import leafsnap_review as flow


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "originals"
        self.final = self.root / "finales"
        self.reports = self.root / "reports"
        self.inventory = self.root / "all.csv"
        self.pending = self.root / "pending.csv"
        self.rows = [
            self.make_photo("lab/acer_rubrum/one.jpg", 121),
            self.make_photo("field/acer_rubrum/two.jpg", 94),
            self.make_photo("field/acer_rubrum/three.jpg", 121),
            self.make_photo("lab/quercus_rubra/four.jpg", 152),
        ]
        self.write_manifest()
        self.session = self.session_from_disk()
        self.mask = np.zeros((210, 340), dtype=bool)
        self.mask[75:134, 97:241] = True

    def make_photo(self, name, green):
        photo = self.source / name
        photo.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (340,210), (242,242,242))
        ImageDraw.Draw(image).ellipse((77, 58, 258, 152), fill=(31,green,51))
        image.save(photo, quality=92)
        with Image.open(photo) as decoded:
            rgb = np.asarray(decoded.convert("RGB"))
        kind, species, _ = name.split("/")
        return dict(archivo=name, tipo=kind, especie=species, estado="pendiente_revision",
                    sha256=flow.digest(photo.read_bytes()), sha256_rgb=flow.rgb_digest(rgb), imagen="", mascara="")

    def write_manifest(self):
        for path in (self.pending,self.inventory):
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)

    def session_from_disk(self):
        return flow.Session(self.source, self.pending, self.inventory, self.final, self.reports)

    def accept(self, photo):
        self.session.decide(photo, mask=self.mask, points=[[162,105,1],[5,5,0]], candidate=2, score=.95)

    def test_resume_batch_dedup_and_preserve_originals(self):
        for i in (0,1,2):
            self.accept(list(self.session.queue.values())[i])
        self.session.decide(list(self.session.queue.values())[3])
        self.session.cursor(self.rows[1]["archivo"])
        self.session.write_reports()
        self.session = self.session_from_disk()
        self.assertEqual(self.session.cursor(), self.rows[1]["archivo"])
        self.assertEqual(self.session.counts(), {"aceptada":3,"omitida":1})
        self.assertFalse(self.final.exists())
        self.assertEqual(self.session.incorporate(), (2,1))
        self.assertEqual(self.session.counts(), {"aceptada":1,"omitida":1,"incorporada":2})
        results = {}
        for name, photo in self.session.queue.items():
            self.assertEqual(flow.digest((self.source / name).read_bytes()), photo.sha)
            if self.session.states()[name] == "incorporada":
                image, mask = (self.final / p for p in photo.destinations())
                with Image.open(image) as rgb, Image.open(mask) as bw:
                    np.testing.assert_array_equal(np.asarray(bw), self.mask * 255)
                    expected = photo.read(self.source).copy()
                    expected[~self.mask] = 255
                    np.testing.assert_array_equal(np.asarray(rgb),expected)
                results[image] = image.read_bytes()
        self.assertEqual(self.session.incorporate(), (0,1))
        self.assertTrue(all(path.read_bytes() == value for path,value in results.items()))
        self.assertTrue(any("Exact duplicate" in r["error"]
                            for r in flow.read_csv(self.reports / "registro_errores.csv")))

    def test_duplicate_with_conflicting_species_requires_review(self):
        self.rows[2] = self.make_photo("field/quercus_rubra/three.jpg",121)
        self.write_manifest()
        self.session = self.session_from_disk()
        self.accept(list(self.session.queue.values())[0])
        self.accept(list(self.session.queue.values())[2])
        self.assertEqual(self.session.incorporate(), (0,2))
        self.assertEqual(list(self.final.rglob("*.png")), [])

    def test_io_failure_rolls_back_and_can_resume(self):
        photo = next(iter(self.session.queue.values()))
        self.accept(photo)
        create = flow.create_exclusive
        def fail_mask(path, payload):
            if path.name.endswith("_mask.png"):
                raise OSError("fallo simulado en la máscara")
            create(path, payload)
        with patch.object(flow, "create_exclusive", fail_mask):
            self.assertEqual(self.session.incorporate(), (0,1))
        self.assertEqual(list(self.final.rglob("*.png")), [])
        self.assertEqual(self.session.review(photo.path)["state"], "aceptada")
        self.assertEqual(self.session_from_disk().incorporate(), (1,0))

    def test_catalog_fallback_preserves_inventory_coordinates_and_hash(self):
        catalog = self.root / "catalog"
        self.source.rename(catalog)
        fallback = flow.Session(self.source, self.pending, self.inventory, self.final,
                                self.root / "fallback_reports", fallback=catalog)
        photo = next(iter(fallback.queue.values()))
        rgb = fallback.read(photo)
        self.assertEqual(rgb.shape, (210,340,3))
        damaged = catalog / photo.path
        damaged.write_bytes(b"imagen distinta")
        with self.assertRaisesRegex(OSError, "SHA-256"):
            fallback.read(photo)

    def test_preexisting_png_is_not_overwritten(self):
        photo = next(iter(self.session.queue.values()))
        self.accept(photo)
        target = self.final / photo.destinations()[0]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existente")
        with self.assertRaisesRegex(ValueError,"unregistered file"):
            self.session.incorporate()
        self.assertEqual(target.read_bytes(),b"existente")
        self.assertEqual(self.session.review(photo.path)["state"],"aceptada")

    def test_classification_mismatch_is_blocked(self):
        self.rows[0]["especie"] = "quercus_rubra"
        self.write_manifest()
        photo = next(iter(self.session_from_disk().queue.values()))
        self.assertTrue(photo.issue)
        with self.assertRaisesRegex(ValueError,"type or species"):
            self.accept(photo)

    def test_reuses_existing_dataset_manifest(self):
        name = self.rows[-1]["archivo"]
        photo = self.session.queue[name]
        target, mask_path = (self.final / p for p in photo.destinations())
        mask_path.parent.mkdir(parents=True)
        target.write_bytes(flow.png(photo.read(self.source)))
        mask_path.write_bytes(flow.png(self.mask.astype(np.uint8)*255))
        self.rows[-1].update(estado="aprobada_automatica", imagen="finales/"+photo.destinations()[0],
                             mascara="finales/"+photo.destinations()[1])
        self.write_manifest()
        before = target.read_bytes(),mask_path.read_bytes()
        self.session = self.session_from_disk()
        self.accept(next(iter(self.session.queue.values())))
        self.assertEqual(self.session.incorporate(), (1,0))
        self.assertEqual((target.read_bytes(),mask_path.read_bytes()),before)

    @unittest.skipUnless(os.getenv("HERBIVORA_REVIEW_GUI_TEST"), "Optional Tk smoke test")
    def test_gui_enter_accepts_and_opens_the_next_photo(self):
        import tkinter as tk
        from gui.leafsnap_review import ReviewWindow
        from gui.main import _ensure_tcl_tk_env

        _ensure_tcl_tk_env()
        root = tk.Tk()
        app = ReviewWindow(root, self.session, SimpleNamespace(predict=lambda *_: [(self.mask, .9)]))
        self.addCleanup(app.close)
        root.update()
        root.focus_force()

        def press(key):
            root.update()
            root.focus_get().event_generate(key, when="tail")
            root.update()

        def click_leaf():
            app.geometry[0] = (0, 0, 340, 210)
            app.click(SimpleNamespace(x=165, y=105), 0, "hoja")

        def wait_for_candidates():
            deadline = time.monotonic() + 30
            while not app.candidates and time.monotonic() < deadline:
                root.update()
                time.sleep(.02)
            self.assertTrue(app.candidates)

        first = app.index
        click_leaf()
        press("<Return>")  # The mask is not ready yet, so nothing is accepted.
        self.assertEqual((app.index, self.session.counts().get("aceptada", 0)), (first, 0))
        wait_for_candidates()
        app.combo.focus_set()
        press("<Return>")  # A focused list or field keeps Enter.
        self.assertEqual(app.index, first)
        click_leaf()
        wait_for_candidates()
        press("<Return>")
        self.assertNotEqual(app.index, first)
        self.assertEqual(self.session.counts()["aceptada"], 1)
        self.assertTrue(app.accept_button.winfo_manager())
        second = app.index
        press("<Return>")  # No clicks on the new photo yet.
        self.assertEqual((app.index, self.session.counts()["aceptada"]), (second, 1))

    @unittest.skipUnless(os.getenv("HERBIVORA_REVIEW_GUI_TEST"), "Smoke Tk + MobileSAM optativo")
    def test_gui_clicks_cache_candidates_resume_confirmation_and_publication(self):
        import tkinter as tk
        from gui.leafsnap_review import PromptModel, ReviewWindow
        from gui.main import _ensure_tcl_tk_env
        from ultralytics.models.sam.predict import Predictor

        def wait(root, condition):
            deadline = time.monotonic() + 90
            while not condition() and time.monotonic() < deadline:
                root.update()
                time.sleep(.025)
            self.assertTrue(condition())

        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)

        _ensure_tcl_tk_env()
        root = tk.Tk()
        root.withdraw()
        model = PromptModel(device=os.environ["HERBIVORA_REVIEW_GUI_TEST"])
        calls = []
        encoder = Predictor.get_im_features
        def counted(predictor, im):
            calls.append(True)
            return encoder(predictor,im)
        def mark(window, x, y, tool):
            window.geometry[0] = (0,0,340,210)
            window.click(SimpleNamespace(x=x,y=y),0,tool)
        with patch.object(Predictor,"get_im_features",counted):
            app = ReviewWindow(root,self.session,model)
            mark(app,171,104,"hoja")
            wait(root,lambda: len(app.candidates)>1)
            mark(app,8,8,"fondo")
            wait(root,lambda: len(app.candidates)>1)
            self.assertEqual(len(app.points),2)
            mark(app,8,8,"quitar")
            wait(root,lambda: len(app.candidates)>1)
            self.assertEqual(len(app.points),1)
            mark(app,8,8,"fondo")
            wait(root,lambda: len(app.candidates)>1)
            self.assertEqual(len(calls),1)
            self.assertTrue(app.candidates[0][0][104,171])
            self.assertFalse(app.candidates[0][0][8,8])
            app.combo.current(1)
            app.choose()
            expected = app.candidates[1][0].copy()
            app.accept_button.invoke()
            self.assertEqual(app.index,1)
            app.close()
        self.assertFalse(self.final.exists())
        session = self.session_from_disk()
        root = tk.Tk()
        root.withdraw()
        resumed = ReviewWindow(root,session,model)
        self.assertEqual(resumed.index,1)
        resumed.back.invoke()
        self.assertEqual(resumed.saved_candidate,2)
        np.testing.assert_array_equal(resumed.candidates[0][0],expected)
        resumed.forward.invoke()
        for _ in range(3):
            resumed.skip_button.invoke()
        modal = next(w for w in root.winfo_children() if isinstance(w,tk.Toplevel))
        widgets = list(descendants(modal))
        message = next(w.cget("text") for w in widgets if isinstance(w,tk.ttk.Label))
        for part in ("Reviewed · 4","Accepted · 1",
                     "Skipped · 3","Pending · 0"):
            self.assertIn(part,message)
        next(w for w in widgets if isinstance(w,tk.ttk.Button) and w.cget("text")=="Cancel").invoke()
        self.assertFalse(self.final.exists())
        resumed.finish.invoke()
        modal = next(w for w in root.winfo_children() if isinstance(w,tk.Toplevel))
        with patch("gui.leafsnap_review.messagebox.showinfo"):
            next(w for w in descendants(modal) if isinstance(w,tk.ttk.Button)
                 and w.cget("text")=="Process and Add").invoke()
            wait(root,lambda: not resumed.batch)
        self.assertEqual(session.counts(),{"incorporada":1,"omitida":3})
        photo = next(iter(session.queue.values()))
        image, mask = (self.final / name for name in photo.destinations())
        with Image.open(mask) as bw, Image.open(image) as rgb:
            np.testing.assert_array_equal(np.asarray(bw),expected * 255)
            self.assertTrue(np.all(np.asarray(rgb)[~expected]==255))
        resumed.close()


if __name__ == "__main__":
    unittest.main()

