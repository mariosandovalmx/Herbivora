"""Connect Herbivora project paths and archived LeafSnap sessions to the review window."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageOps

from gui.leafsnap_review import PromptModel, ReviewWindow
from gui.paths import list_images, segmentation_dir
from segmentation.leafsnap_review import Photo, Session, digest, relative_path, rgb_digest


def project_session(source: Path, output: Path, photo_names=None) -> Session:
    source, output = source.resolve(), output.resolve()
    inputs = list_images(source)
    if not source.is_dir():
        raise ValueError(f"The project input folder does not exist: {source}")
    flat_stems = Counter(path.stem.casefold() for path in inputs)
    for kind in ("field", "lab"):
        folder = source / kind
        if folder.is_dir():
            for species in sorted(folder.iterdir()):
                if species.is_dir():
                    inputs.extend(list_images(species))
    if not inputs:
        raise ValueError("No project photos found. Use a folder of images or a lab/field/species dataset.")
    binding = str(source)
    if photo_names is not None:
        selected = set(photo_names)
        inputs = [p for p in inputs if p.relative_to(source).as_posix() in selected]
        if not inputs or len(inputs) != len(selected):
            raise ValueError("Select images from the project input folder or its lab/field species folders.")
        binding += "\n" + json.dumps(sorted(selected))
    photos = []
    for path in inputs:
        rel = path.relative_to(source)
        kind, species = rel.parts[:2] if len(rel.parts) == 3 else ("", "")
        name = rel.as_posix()
        file_hash = pixel_hash = issue = ""
        try:
            relative_path(name, source)
            if not kind and flat_stems[path.stem.casefold()] > 1:
                raise ValueError("This filename has the same stem as another project photo. Use unique stems.")
            raw = path.read_bytes()
            file_hash = digest(raw)
            with Image.open(io.BytesIO(raw)) as image:
                pixel_hash = rgb_digest(np.asarray(ImageOps.exif_transpose(image).convert("RGB")))
        except (OSError, ValueError) as exc:
            issue = str(exc)
        photos.append(Photo(name, kind, species, file_hash, pixel_hash, issue))
    review_id = digest(binding.encode())[:12]
    return Session(source, None, None, segmentation_dir(output), output / f".interactive_review-{review_id}",
                   project_photos=photos)


def archived_session(db_path: Path) -> Session:
    """Resolve a moved documentation folder without rewriting the historic binding."""
    if db_path.name.lower() != "sesion.sqlite3":
        raise ValueError("Select the sesion.sqlite3 file in the LeafSnap review folder.")
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM settings WHERE key='config'").fetchone()
    if row is None:
        raise ValueError("This database does not contain a LeafSnap review.")
    config = json.loads(row[0])
    if len(config) != 6 or config[0] == "project-v1":
        raise ValueError("Choose a LeafSnap session database. Open project reviews from their Project settings.")
    source, pending, inventory, final, duplicates, fallback = (
        None if value in (None, "None") else Path(value) for value in config
    )
    records = db_path.parent.parent / "segmentacion_herbivora"
    pending = pending if pending.is_file() else records / pending.name
    inventory = inventory if inventory.is_file() else records / inventory.name
    if duplicates is not None and not duplicates.is_file():
        duplicates = records / duplicates.name
    if not final.is_dir():
        raise ValueError(f"The recorded final dataset folder is unavailable: {final}")
    session = Session(source, pending, inventory, final, db_path.parent, duplicates, fallback,
                      archived_config=row[0])
    with session.connect() as db:
        for decision in db.execute("SELECT path,sha FROM reviews"):
            photo = session.queue.get(decision["path"])
            if photo is None or photo.sha != decision["sha"]:
                raise ValueError("The current LeafSnap manifests do not match the saved review decisions.")
    return session


class ReviewLauncher:
    """One native review window on the application's existing Tk event loop."""
    def __init__(self, parent, on_publish, on_close):
        self.parent = parent
        self.on_publish = on_publish
        self.on_close = on_close
        self.window = None
        self.review = None
        self.model = None

    @property
    def active(self):
        return self.window is not None and self.window.winfo_exists()

    def open_project(self, source, output, weights, diameter_mm=6.0, *, photo_name=None, photo_names=None, scale_defaults=None):
        if self.active:
            self.window.lift()
        elif source is None or output is None:
            messagebox.showinfo("Interactive Segmentation",
                                "Select the input and output folders on the Project tab.",
                                parent=self.parent)
        else:
            names = (photo_name,) if photo_name else photo_names
            self._open(lambda: project_session(source, output, names), weights, diameter_mm,
                       photo_name=photo_name, scale_defaults=scale_defaults, close_on_success=True)

    def _open(self, prepare, weights, diameter_mm=6.0, *, photo_name=None, scale_defaults=None,
              close_on_success=False):
        window = self.window = tk.Toplevel(self.parent)
        window.title("Herbivora — Interactive Segmentation")
        window.transient(self.parent)
        window.geometry("490x130")
        window.grab_set()
        progress = ttk.Label(window, text="Opening the interactive segmentation review…", padding=18)
        progress.pack(fill="both", expand=True)
        # No nested event loop and no subprocess. The worker never touches Tk.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Interactive review setup")
        future = executor.submit(prepare)
        executor.shutdown(wait=False)
        after_id = None

        def cancel():
            if after_id is not None:
                window.after_cancel(after_id)
            future.cancel()
            window.destroy()

        def poll():
            nonlocal after_id
            after_id = None
            if not future.done():
                after_id = window.after(50, poll)
                return
            try:
                session = future.result()
                if photo_name in session.queue:
                    session.cursor(photo_name)
                progress.destroy()
                if self.model is None or self.model.weights != (weights or None):
                    self.model = PromptModel(weights or None, limit_cpu_threads=False)
                self.review = ReviewWindow(window, session, self.model,
                                           on_publish=lambda: self.on_publish(session.has_published_scale()), mode="",
                                           diameter_mm=diameter_mm, scale_defaults=scale_defaults, close_on_success=close_on_success)
            except Exception as exc:
                window.destroy()
                messagebox.showerror("Could Not Open Interactive Segmentation", str(exc), parent=self.parent)

        def closed(event):
            if event.widget is window:
                if self.review and self.review.future and not self.review.future.done():
                    self.model = None  # The old worker still owns this predictor.
                self.review = self.window = None
                self.parent.after_idle(self.on_close)

        window.bind("<Destroy>", closed, add="+")
        window.protocol("WM_DELETE_WINDOW", cancel)
        after_id = window.after(20, poll)

    def close(self):
        """Return False if a review is still finishing an operation."""
        if self.active:
            self.window.tk.call(self.window.protocol("WM_DELETE_WINDOW"))
        return not self.active

