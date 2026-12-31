"""Sequential human review of the pending LeafSnap queue in Herbivora."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from time import perf_counter
from pathlib import Path
import tkinter as tk
import warnings
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk

from segmentation.leafsnap_review import STATE_LABELS, Session


class PromptModel:
    """Disk checkpoint once, and one cached image embedding at a time."""
    def __init__(self, weights=None, device="auto", *, limit_cpu_threads=True):
        self.limit_cpu_threads = limit_cpu_threads
        self.weights = weights
        self.device_choice = device
        self.predictor = None
        self.image_key = None
        self.device = None

    def predict(self, key, rgb, points):
        started = perf_counter()
        import torch
        from segmentation.birefnet_mobilesam.utils.segmentation_utils import get_device, load_mobilesam
        from ultralytics.models.sam.predict import Predictor

        if self.predictor is None:
            device = get_device() if self.device_choice == "auto" else torch.device(self.device_choice)
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Select CPU or restart the standalone tool with --device cpu.")
            if device.type == "cpu" and self.limit_cpu_threads:
                torch.set_num_threads(min(4, torch.get_num_threads()))
            sam = load_mobilesam(device, self.weights)
            predictor = Predictor(overrides={"device": str(device), "imgsz": 1024, "task": "segment",
                                             "mode": "predict", "verbose": False, "save": False})
            predictor.setup_model(model=sam.model, verbose=False)
            self.predictor, self.device = predictor, str(device)
        predictor = self.predictor
        with torch.inference_mode():
            fresh = self.image_key != key
            if fresh:
                self.image_key = None
                predictor.set_image(np.ascontiguousarray(rgb[:, :, ::-1]))
                self.image_key = key
            masks, boxes = predictor.inference_features(
                predictor.features, rgb.shape[:2], dst_shape=predictor.imgsz,
                points=np.array([[(x, y) for x, y, _ in points]], dtype=np.float32),
                labels=np.array([[label for _, _, label in points]], dtype=np.int32),
                multimask_output=True,
            )
        self.last_timing = ("first prediction" if fresh else "additional points", perf_counter() - started)
        if masks is None:
            return []
        candidates = [(mask, float(score)) for mask, score in
                      zip(masks.cpu().numpy(), boxes[:, 4].cpu().numpy()) if mask.any()]
        return sorted(candidates, key=lambda item: item[1], reverse=True)


class ReviewWindow:
    def __init__(self, root, session, model, *, on_publish=None, mode="leaf", diameter_mm=6.0,
                 scale_defaults=None, close_on_success=False):
        self.root, self.session, self.model = root, session, model
        self.on_publish = on_publish
        self.close_on_success = close_on_success
        self.scale_defaults = scale_defaults
        self.mode = tk.StringVar(root, mode)
        self.diameter_text = tk.StringVar(root, f"{diameter_mm:g}")
        self.batch_diameter = tk.BooleanVar(root, session.get_setting("batch_diameter_mm") is not None)
        if self.batch_diameter.get():
            self.diameter_text.set(session.get_setting("batch_diameter_mm"))
        self.calibration_text = tk.StringVar(root)
        self.zoom = 1.0
        self.view_center = (.5, .5)
        self.drag_origin = None
        self.draft_dirty = False
        self.deferred_reason = ""
        self.draft_candidate = 0
        self.load_seconds = 0.0
        self.circle = None
        self.scale_busy = False
        self.names = list(session.queue)
        self.single = session.project and len(self.names) == 1
        self.states = session.states()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="MobileSAM")
        self.future = self.timer = self.prediction_poll = None
        self.generation = 0
        self.batch = False
        self.closing = False
        self.close_after_batch = False
        self.reports_dirty = False
        self.index = None
        self.rgb = None
        self.points = []
        self.candidates = []
        self.selected = 0
        self.saved_candidate = None
        self.geometry = {}
        self.rendered = {}
        self.redraw_pending = None
        self.display_rgb = None
        self.display_mask = None
        self.position = tk.StringVar(root)
        self.detail = tk.StringVar(root)
        self.totals = tk.StringVar(root)
        self.status = tk.StringVar(root)
        self.tool = tk.StringVar(root, "hoja")
        self.choice = tk.StringVar(root)
        root.title("Herbivora — Interactive Segmentation")
        root.geometry("1260x780")
        root.minsize(850, 510)
        if isinstance(root, tk.Toplevel):
            root.transient("")
        try:
            root.state("zoomed")
        except tk.TclError:
            try:
                root.attributes("-zoomed", True)
            except tk.TclError:
                root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")
        root.protocol("WM_DELETE_WINDOW", self.close)
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill="both", expand=True)
        title = ttk.Frame(frame)
        title.pack(fill="x")
        ttk.Label(title, textvariable=self.position, font=("Segoe UI", 22, "bold")).pack(side="left")
        ttk.Label(title, textvariable=self.totals).pack(side="right")
        ttk.Label(frame, textvariable=self.detail).pack(anchor="w", pady=(5, 5))
        self.progress = ttk.Progressbar(frame, maximum=max(1, len(self.names)))
        self.progress.pack(fill="x", pady=(0, 12))
        views = ttk.Frame(frame)
        views.pack(fill="both", expand=True)
        mode_bar = ttk.Frame(frame)
        mode_bar.pack(fill="x", pady=(0, 6), before=views)
        for label, value in (("Only Leaf", "leaf"), ("Leaf + Scale", "scale")):
            ttk.Radiobutton(mode_bar, text=label, value=value, variable=self.mode,
                            command=self.change_mode).pack(side="left", padx=4)
        self.diameter_panel = ttk.Frame(mode_bar)
        ttk.Label(self.diameter_panel, text="Real circle diameter (mm)").pack(side="left", padx=(10, 6))
        self.diameter_entry = ttk.Entry(self.diameter_panel, textvariable=self.diameter_text, width=8)
        self.diameter_entry.pack(side="left")
        batch_option = ttk.Checkbutton(self.diameter_panel, text="Use for batch", variable=self.batch_diameter,
                        command=self.diameter_changed)
        if not self.single:
            batch_option.pack(side="left", padx=6)
        ttk.Label(self.diameter_panel, textvariable=self.calibration_text).pack(side="left", padx=6)
        self.diameter_text.trace_add("write", self.diameter_changed)
        self.canvases = []
        for column, label in enumerate(("Original — add points", "Mask Overlay", "White Background")):
            panel = ttk.LabelFrame(views, text=label, padding=4)
            panel.grid(row=0, column=column, sticky="nsew", padx=3)
            views.columnconfigure(column, weight=1, uniform="view")
            canvas = tk.Canvas(panel, background="#171d21", highlightthickness=0, width=1, height=1)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", lambda _event: self.schedule_redraw())
            if column != 2:
                canvas.bind("<Button-1>", lambda event, i=column: self.click(event, i, self.tool.get()))
                canvas.bind("<Button-3>", lambda event, i=column: self.click(event, i, "fondo"))
            canvas.bind("<MouseWheel>", lambda event, i=column: self.zoom_at(event, i, event.delta > 0))
            canvas.bind("<Button-4>", lambda event, i=column: self.zoom_at(event, i, True))
            canvas.bind("<Button-5>", lambda event, i=column: self.zoom_at(event, i, False))
            canvas.bind("<ButtonPress-2>", lambda event, i=column: self.start_pan(event, i))
            canvas.bind("<B2-Motion>", self.pan)
            self.canvases.append(canvas)
        views.rowconfigure(0, weight=1)
        tools = ttk.Frame(frame)
        tools.pack(fill="x", pady=(10, 6))
        self.controls = []
        for label, value in (("Foreground Point (+)", "hoja"), ("Background Point (−)", "fondo"), ("Remove Point", "quitar"), ("Blue Circle", "scale")):
            button = ttk.Radiobutton(tools, text=label, variable=self.tool, value=value)
            button.pack(side="left", padx=(0, 10))
            self.controls.append(button)
        self.undo_button = ttk.Button(tools, text="Undo", command=self.undo)
        self.undo_button.pack(side="left", padx=3)
        self.clear_button = ttk.Button(tools, text="Reset Selection", command=self.clear)
        self.clear_button.pack(side="left", padx=3)
        candidates = ttk.Frame(frame)
        candidates.pack(fill="x")
        ttk.Label(candidates, text="Candidate").pack(side="left", padx=(0, 5))
        self.combo = ttk.Combobox(candidates, textvariable=self.choice, state="disabled", width=17)
        self.combo.pack(side="left")
        self.combo.bind("<<ComboboxSelected>>", self.choose)
        ttk.Label(frame, textvariable=self.status, wraplength=800).pack(anchor="w", pady=(2, 6))
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.back = ttk.Button(actions, text="Previous", command=lambda: self.move(-1))
        self.back.pack(side="left")
        self.forward = ttk.Button(actions, text="Next", command=lambda: self.move(1))
        self.forward.pack(side="left", padx=5)
        self.pending_button = ttk.Button(actions, text="Next Pending", command=self.next_pending)
        self.pending_button.pack(side="left")
        ttk.Button(actions, text="Fit Views", command=self.fit_views).pack(side="left", padx=5)
        decisions = ttk.Frame(frame)
        decisions.pack(fill="x", pady=(4, 0))
        self.finish = ttk.Button(decisions, text="Review Before Processing…", command=self.confirm)
        self.finish.pack(side="right", padx=(5, 0))
        self.accept_button = ttk.Button(decisions, text="Accept and Next", command=self.accept)
        self.accept_button.pack(side="right", padx=5)
        self.skip_button = ttk.Button(decisions, text="Skip", command=self.skip)
        self.skip_button.pack(side="right")
        self.defer_button = ttk.Button(decisions, text="Review Later", command=self.defer)
        self.defer_button.pack(side="left")
        if self.single:
            for widget in (self.back, self.forward, self.pending_button, self.finish,
                           self.skip_button, self.defer_button, self.progress):
                widget.pack_forget()
            self.accept_button.configure(text="Accept")
            ttk.Button(decisions, text="Cancel", command=self.close).pack(side="right")
        for key, action in (("<Return>", self.accept), ("<KP_Enter>", self.accept),
                            ("<Control-Return>", self.accept), ("<Alt-Right>", lambda: self.move(1)),
                            ("<Alt-Left>", lambda: self.move(-1)), ("<Control-z>", self.undo),
                            ("<Control-bracketright>", lambda: self.cycle_candidate(1)),
                            ("<Control-bracketleft>", lambda: self.cycle_candidate(-1))):
            root.bind(key, lambda event, callback=action: self.shortcut(event, callback))
        self.apply_fonts(frame)
        self.update_diameter_panel()
        previous = session.cursor()
        if self.names:
            pending = [n for n in self.names if self.states.get(n, "pendiente") == "pendiente"]
            target = previous if previous in (pending or self.names) else (pending or self.names)[0]
            self.open(self.names.index(target))
        else:
            self.position.set("No photos to review")
            self.refresh()

    @property
    def photo(self):
        return self.session.queue[self.names[self.index]] if self.index is not None else None

    def apply_fonts(self, parent):
        style = ttk.Style(self.root)
        for child in parent.winfo_children():
            kind = child.winfo_class()
            if kind in {"TButton", "TCheckbutton", "TRadiobutton", "TLabelframe", "TLabel"}:
                if kind != "TLabel" or not child.cget("font"):
                    name = "MobileSAM." + kind
                    style.configure(name, font=("Segoe UI", 15))
                    style.configure("MobileSAM.TLabelframe.Label", font=("Segoe UI", 15, "bold"))
                    child.configure(style=name)
            elif kind in {"TEntry", "TCombobox"}:
                child.configure(font=("Segoe UI", 15))
                if kind == "TCombobox":
                    child.option_add("*TCombobox*Listbox.font", ("Segoe UI", 15))
            self.apply_fonts(child)

    def get_diameter_mm(self):
        try:
            value = float(self.diameter_text.get().strip().replace(",", "."))
        except ValueError:
            return None
        return value if math.isfinite(value) and value > 0 else None

    def diameter_changed(self, *_):
        diameter = self.get_diameter_mm()
        if self.mode.get() == "scale" and diameter is None:
            self.status.set("Enter a positive circle diameter in millimeters.")
        if not self.batch_diameter.get() or diameter is not None:
            self.session.set_setting("batch_diameter_mm", f"{diameter:g}" if self.batch_diameter.get() else None)
        if self.editable:
            self.draft_dirty = True
        self.refresh()

    def update_diameter_panel(self):
        if self.mode.get() == "scale":
            self.diameter_panel.pack(side="left")
        else:
            self.diameter_panel.pack_forget()

    def change_mode(self):
        self.update_diameter_panel()
        if self.mode.get() == "leaf" and self.tool.get() == "scale":
            self.tool.set("hoja")
        self.status.set(
            "Enter the real diameter, select the leaf, then use Blue Circle to mark the sticker."
            if self.mode.get() == "scale" else "Left-click the leaf. Right-click the background.")
        if self.editable:
            self.draft_dirty = True
        self.update_candidates()

    @property
    def editable(self):
        return (not self.scale_busy and not self.batch and self.photo is not None and self.rgb is not None and
                not self.photo.issue and self.states.get(self.photo.path) not in {"incorporada", "existing"})

    def open(self, index):
        if self.batch or not 0 <= index < len(self.names):
            return
        self.save_draft()
        self.invalidate()
        self.index = index
        photo = self.photo
        self.session.cursor(photo.path)
        self.rgb, self.points, self.candidates, self.selected = None, [], [], 0
        self.display_rgb = self.display_mask = None
        self.saved_candidate = None
        self.deferred_reason = ""
        self.draft_candidate = 0
        self.zoom, self.view_center = 1.0, (.5, .5)
        self.circle = self.session.circle(photo.path)
        if self.scale_defaults is not None:
            mode, diameter_mm = self.scale_defaults(photo.path)
            self.mode.set(mode)
            if not self.batch_diameter.get():
                self.diameter_text.set(f"{diameter_mm:g}")
            self.update_diameter_panel()
            if mode != "scale" and self.tool.get() == "scale":
                self.tool.set("hoja")
        if self.circle and self.circle.get("known_diameter_mm") and not self.batch_diameter.get():
            self.diameter_text.set(f"{self.circle['known_diameter_mm']:g}")
        self.geometry.clear()
        self.status.set(photo.issue or "Left-click the leaf to add a foreground point. Right-click the background to add a background point.")
        try:
            if not photo.issue:
                started = perf_counter()
                self.rgb = self.session.read(photo)
                self.load_seconds = perf_counter() - started
                record = self.session.review(photo.path)
                if record and record["mask"]:
                    if record["sha"] != photo.sha:
                        raise ValueError("The saved approval belongs to a different version of this photo.")
                    with Image.open(io.BytesIO(record["mask"])) as mask:
                        data = np.asarray(mask) == 255
                    if data.shape != self.rgb.shape[:2]:
                        raise ValueError("The saved mask has different dimensions from the original photo.")
                    self.points = json.loads(record["points"])
                    self.candidates = [(data, record["score"])]
                    self.saved_candidate = record["candidate"]
                    self.status.set("Approval saved. You can inspect the mask or adjust its points.")
                if self.states.get(photo.path) in {"incorporada", "existing"}:
                    self.status.set("Already segmented. To replace it, use Re-analyze this photo in Segmentation.")
        except Exception as exc:
            self.rgb = None
            self.reports_dirty = True
            self.session.error(photo.path, "reading input", exc)
            self.status.set(str(exc))
        if not self.mode.get() and self.editable:
            self.status.set("Mark the leaf. Choose Only Leaf or Leaf + Scale before accepting.")
        draft = self.session.draft(photo) if self.rgb is not None else None
        if draft and self.states.get(photo.path) not in {"incorporada", "existing"}:
            self.points = draft["points"]
            self.circle = draft["circle"]
            self.mode.set(draft["mode"])
            if not self.batch_diameter.get():
                self.diameter_text.set(draft["diameter"])
            self.deferred_reason = draft.get("reason", "")
            self.update_diameter_panel()
            self.changed()
            self.draft_candidate = draft.get("candidate", 0)
            if self.deferred_reason:
                self.status.set(f"Review later: {self.deferred_reason}")
        self.draft_dirty = False
        self.update_candidates()

    def refresh(self):
        diameter = self.get_diameter_mm()
        removed = 0
        if self.circle and self.mode.get() == "scale" and self.candidates:
            removed = int(self.candidates[self.selected][0].sum() - self.preview_mask().sum())
        self.calibration_text.set(
            f"{self.circle['diameter_px']:.1f} px · {(diameter / self.circle['diameter_px']) ** 2:.6g} mm²/px²"
            + (f" · Circle removes {removed:,} leaf px" if removed else "")
            if self.circle and diameter else ""
        )
        counts = self.session.counts()
        resolved = len(self.names) - counts["pendiente"]
        self.progress.configure(value=resolved)
        totals = (f"Accepted {counts['aceptada'] + counts['incorporada']}    "
                  f"Pending {counts['pendiente']}    Skipped {counts['omitida']}    "
                  f"Added {counts['incorporada']}")
        if counts["existing"]:
            totals += f"    Already segmented {counts['existing']}"
        self.totals.set("" if self.single else totals)
        if self.photo:
            self.position.set("Review photo" if self.single else f"Photo {self.index + 1} of {len(self.names)}")
            state = self.states.get(self.photo.path, "pendiente")
            self.detail.set(f"{self.photo.path}   ·   {STATE_LABELS[state]}")
        buttons = [
            (self.back, not self.batch and self.index is not None and self.index > 0),
            (self.forward, not self.batch and self.index is not None and self.index < len(self.names)-1),
            (self.pending_button, not self.batch and bool(counts["pendiente"])),
            (self.finish, not self.batch and bool(counts["aceptada"])),
            (self.accept_button, self.editable and bool(self.mode.get()) and bool(self.candidates) and
             (self.mode.get() != "scale" or (self.circle is not None and self.get_diameter_mm() is not None))),
            (self.skip_button, not self.batch and self.photo is not None and
             self.states.get(self.photo.path) not in {"incorporada", "existing"}),
            (self.defer_button, self.editable and self.states.get(self.photo.path, "pendiente") == "pendiente"),
            (self.undo_button, self.editable and bool(self.points)),
            (self.clear_button, self.editable and bool(self.points)),
        ]
        buttons.extend((button, self.editable and (i != 3 or self.mode.get() == "scale"))
                       for i, button in enumerate(self.controls))
        for button, enabled in buttons:
            button.configure(state="normal" if enabled else "disabled")
        self.combo.configure(state="readonly" if len(self.candidates) > 1 and not self.batch else "disabled")

    def paint(self, index):
        if index >= len(self.canvases):
            return
        canvas = self.canvases[index]
        canvas.delete("all")
        self.rendered.pop(index, None)
        self.geometry.pop(index, None)
        if self.rgb is None:
            return
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        h, w = self.rgb.shape[:2]
        scale = min(cw / w, ch / h) * self.zoom
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        def offset(view, extent, center):
            return (view - extent) // 2 if extent <= view else min(0, max(view - extent, round(view / 2 - center * extent)))

        x0, y0 = offset(cw, width, self.view_center[0]), offset(ch, height, self.view_center[1])
        self.geometry[index] = (x0, y0, width, height)
        if not self.candidates and index == 2:
            canvas.create_text(cw / 2, ch / 2, text="Waiting for a mask", fill="#d4e2e3", font=("Segoe UI", 15))
            return
        left, top = max(0, x0), max(0, y0)
        right, bottom = min(cw, x0 + width), min(ch, y0 + height)
        size = (max(1, right - left), max(1, bottom - top))
        box = ((left-x0)*w/width, (top-y0)*h/height, (right-x0)*w/width, (bottom-y0)*h/height)
        if self.display_rgb is None:
            self.display_rgb = Image.fromarray(self.rgb)
        image = self.display_rgb.resize(size, Image.Resampling.BILINEAR, box=box)
        if index and self.candidates:
            if self.display_mask is None:
                self.display_mask = Image.fromarray(self.preview_mask().astype(np.uint8) * 255)
            alpha = self.display_mask.resize(size, Image.Resampling.NEAREST, box=box)
            if index == 1:
                tint = Image.blend(image, Image.new("RGB", image.size, "#24e7aa"), .43)
                image = Image.composite(tint, image, alpha)
            else:
                image = Image.composite(image, Image.new("RGB", image.size, "white"), alpha)
        self.rendered[index] = ImageTk.PhotoImage(image, master=self.root)
        canvas.create_image(left, top, anchor="nw", image=self.rendered[index])
        if index < 2 and self.mode.get() == "scale" and self.circle:
            cx, cy = self.circle["center_px"]
            radius = self.circle["diameter_px"] / 2
            canvas.create_oval(x0 + (cx-radius)*width/w, y0 + (cy-radius)*height/h,
                               x0 + (cx+radius)*width/w, y0 + (cy+radius)*height/h,
                               outline="#58c9ff", width=3)
        if index < 2:
            for px, py, label in self.points:
                x, y = x0 + (px + .5) * width / w, y0 + (py + .5) * height / h
                canvas.create_oval(x-5,y-5,x+5,y+5, fill="#15834b" if label else "#c62836", outline="white")
                canvas.create_text(x,y,text="+" if label else "−",fill="white")

    def preview_mask(self):
        mask = self.candidates[self.selected][0]
        if self.mode.get() == "scale" and self.circle:
            from gui.interactive_sam_session import _subtract_circle_from_mask

            return _subtract_circle_from_mask(mask, *self.circle["center_px"], self.circle["diameter_px"])
        return mask

    def schedule_redraw(self):
        if self.redraw_pending is None and not self.closing:
            self.redraw_pending = self.root.after_idle(self.render_scheduled_views)

    def render_scheduled_views(self):
        self.redraw_pending = None
        self.redraw()

    def redraw(self):
        for index in range(len(self.canvases)):
            self.paint(index)

    def fit_views(self):
        self.zoom, self.view_center = 1.0, (.5, .5)
        self.redraw()

    def zoom_at(self, event, index, inward):
        if index not in self.geometry:
            return
        x, y, w, h = self.geometry[index]
        self.view_center = (min(1., max(0., (event.x-x)/w)), min(1., max(0., (event.y-y)/h)))
        self.zoom = max(1., min(8., self.zoom * (1.25 if inward else .8)))
        self.schedule_redraw()

    def start_pan(self, event, index):
        if index in self.geometry:
            x, y, w, h = self.geometry[index]
            canvas = self.canvases[index]
            self.drag_origin = (event.x, event.y, w, h, (canvas.winfo_width()/2-x)/w,
                                (canvas.winfo_height()/2-y)/h)

    def pan(self, event):
        if self.drag_origin is not None and self.zoom > 1:
            x, y, w, h, cx, cy = self.drag_origin
            self.view_center = (min(1., max(0., cx-(event.x-x)/w)), min(1., max(0., cy-(event.y-y)/h)))
            self.schedule_redraw()

    def shortcut(self, event, action):
        if event.widget.winfo_class() not in {"TEntry", "Entry", "TCombobox", "Text"}:
            action()
            return "break"

    def cycle_candidate(self, offset):
        if self.candidates:
            self.combo.current((self.selected + offset) % len(self.candidates))
            self.choose()

    def save_draft(self):
        if self.photo is None or not self.draft_dirty:
            return
        self.session.save_draft(self.photo, {"points": self.points, "circle": self.circle,
                                            "mode": self.mode.get(), "diameter": self.diameter_text.get(),
                                            "candidate": self.selected, "reason": self.deferred_reason})
        self.draft_dirty = False

    def defer(self):
        if not self.editable or self.states.get(self.photo.path, "pendiente") != "pendiente":
            return
        reason = simpledialog.askstring("Review Later", "Reason for deferring this photo:", parent=self.root)
        if reason is not None:
            self.deferred_reason = reason.strip() or "Requires another review"
            self.draft_dirty = True
            self.save_draft()
            self.reports_dirty = True
            self.status.set(f"Review later: {self.deferred_reason}")
            if self.index < len(self.names)-1:
                self.move(1)

    def update_candidates(self):
        self.display_mask = None
        values = [f"{i+1} · {score:.3f}" if score is not None else f"{i+1} · saved"
                  for i, (_, score) in enumerate(self.candidates)]
        self.combo.configure(values=values)
        self.choice.set(values[self.selected] if values else "")
        self.schedule_redraw()
        self.refresh()

    def choose(self, _event=None):
        index = self.combo.current()
        if 0 <= index < len(self.candidates):
            self.selected = index
            self.draft_dirty = self.editable
            self.update_candidates()
            if _event is not None:
                self.canvases[0].focus_set()  # Leave the list so Enter accepts.

    def click(self, event, index, tool):
        if not self.editable:
            self.root.bell()
            return
        self.canvases[index].focus_set()  # Enter then accepts, even after typing a diameter.
        if index not in self.geometry:
            self.paint(index)
        if index not in self.geometry:
            return
        x0, y0, width, height = self.geometry[index]
        if not (x0 <= event.x < x0 + width and y0 <= event.y < y0 + height):
            return
        h, w = self.rgb.shape[:2]
        x, y = int((event.x-x0) * w / width), int((event.y-y0) * h / height)
        if tool == "scale":
            if self.mode.get() == "scale" and self.future is None and self.timer is None:
                self.start_scale(x, y)
            return
        if tool == "quitar":
            if not self.points:
                return
            i = min(range(len(self.points)), key=lambda j: ((self.points[j][0]-x)*width/w)**2 +
                    ((self.points[j][1]-y)*height/h)**2)
            px, py, _ = self.points[i]
            if ((px-x)*width/w)**2 + ((py-y)*height/h)**2 > 18**2:
                return
            self.points.pop(i)
        else:
            self.points = [p for p in self.points if p[:2] != [x,y]]
            self.points.append([x, y, int(tool == "hoja")])
        self.changed()

    def start_scale(self, x, y):
        if self.get_diameter_mm() is None:
            self.status.set("Enter a positive circle diameter in millimeters.")
            self.diameter_entry.focus_set()
            return
        self.scale_busy = True
        self.status.set(
            "Loading MobileSAM…" if getattr(self.model, "predictor", True) is None
            else "Segmenting the blue reference circle…"
        )
        self.update_candidates()
        photo = self.photo
        self.future = self.pool.submit(self.model.predict, (photo.path, photo.sha), self.rgb,
                                       ((x, y, 1),))
        self.prediction_poll = self.root.after(35, lambda: self.poll_scale(photo.path, x, y))

    def poll_scale(self, name, x, y):
        self.prediction_poll = None
        if not self.future.done():
            self.prediction_poll = self.root.after(35, lambda: self.poll_scale(name, x, y))
            return
        future, self.future = self.future, None
        self.scale_busy = False
        if self.photo.path != name:
            self.refresh()
            return
        try:
            from gui.interactive_sam_session import _circle_from_mask

            circles = [_circle_from_mask(mask, 1.0, image_hw=self.rgb.shape[:2])
                       for mask, _ in future.result() if mask[y, x]]
            valid = [circle for circle in circles if circle["found"] and not circle["low_confidence"]]
            if valid:
                self.circle = max(valid, key=lambda circle: circle["circularity"])
                self.draft_dirty = True
            else:
                self.status.set("No usable circle found. The previous selection was kept.")
                self.update_candidates()
                return
            self.status.set(
                f"Blue circle selected · {self.circle['diameter_px']:.1f} px. Click again to refine it."
                if self.circle else "No circular reference found. Click near the center of the blue sticker.")
        except Exception as exc:
            self.reports_dirty = True
            self.session.error(name, "blue circle", exc)
            self.status.set(f"Could not segment the blue circle: {exc}")
        self.update_candidates()

    def undo(self):
        if self.editable and self.points:
            self.points.pop()
            self.changed()

    def clear(self):
        if self.editable and self.points:
            self.points.clear()
            self.changed()

    def invalidate(self):
        self.generation += 1
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def changed(self):
        self.draft_dirty = self.editable
        self.invalidate()
        self.candidates, self.selected = [], 0
        self.saved_candidate = None
        if any(p[2] for p in self.points):
            self.status.set(f"{len(self.points)} point(s) registered. MobileSAM is generating masks…")
            self.timer = self.root.after(90, self.start_prediction)
        else:
            self.status.set("Add at least one foreground point on the leaf.")
        self.update_candidates()

    def start_prediction(self):
        self.timer = None
        if self.closing or not self.editable or not any(p[2] for p in self.points):
            return
        if self.future is not None:
            self.timer = self.root.after(75, self.start_prediction)
            return
        photo = self.photo
        generation = self.generation
        if getattr(self.model, "predictor", True) is None:
            self.status.set("Loading MobileSAM…")
        self.future = self.pool.submit(self.model.predict, (photo.path, photo.sha), self.rgb,
                                      tuple(tuple(point) for point in self.points))
        self.prediction_poll = self.root.after(35, lambda: self.poll_prediction(generation, photo.path))

    def poll_prediction(self, generation, name):
        self.prediction_poll = None
        if self.closing:
            return
        if not self.future.done():
            self.prediction_poll = self.root.after(35, lambda: self.poll_prediction(generation, name))
            return
        future, self.future = self.future, None
        try:
            candidates = future.result()
        except Exception as exc:
            self.reports_dirty = True
            self.session.error(name, "MobileSAM", exc)
            if generation == self.generation:
                self.status.set(f"MobileSAM initialization or prediction failed: {exc}")
                messagebox.showerror("MobileSAM Error", self.status.get(), parent=self.root)
            return
        if generation == self.generation:
            self.candidates = candidates
            self.selected = min(self.draft_candidate, max(0, len(candidates) - 1))
            self.draft_candidate = 0
            self.status.set("Review the mask and choose a candidate before accepting."
                            if candidates else "MobileSAM returned no mask. Adjust the points and try again.")
            timing = getattr(self.model, "last_timing", None)
            if timing:
                self.status.set(f"{self.status.get()} Load: {self.load_seconds:.2f}s · {timing[0]}: {timing[1]:.2f}s")
            self.update_candidates()

    def move(self, offset):
        if self.index is not None:
            self.open(self.index + offset)

    def next_pending(self):
        if self.index is None:
            return False
        deferred = self.session.deferred_paths()
        indices = [(self.index + offset) % len(self.names) for offset in range(1, len(self.names) + 1)]
        for index in sorted(indices, key=lambda i: self.names[i] in deferred):
            if self.states.get(self.names[index], "pendiente") == "pendiente":
                self.open(index)
                return True
        return False

    def decided(self):
        self.states = self.session.states()
        if not self.next_pending():
            self.refresh()
            self.confirm()

    def accept(self):
        if not self.editable or not self.mode.get() or not self.candidates:
            return
        circle = self.circle if self.mode.get() == "scale" else None
        if self.mode.get() == "scale" and (circle is None or self.get_diameter_mm() is None):
            return
        try:
            mask, score = self.preview_mask(), self.candidates[self.selected][1]
            if circle:
                diameter = self.get_diameter_mm()
                mm_per_px = diameter / circle["diameter_px"]
                circle = dict(circle, known_diameter_mm=diameter,
                              mm_per_px=mm_per_px, mm2_per_px2=mm_per_px ** 2)
            self.session.decide(self.photo, mask=mask, points=self.points, circle=circle,
                                candidate=self.saved_candidate or self.selected + 1, score=score)
            self.draft_dirty = False
            self.reports_dirty = True
            self.status.set("Approval saved.")
            if self.single:
                self.start_batch()
            else:
                self.decided()
        except Exception as exc:
            self.failure("saving approval", exc)

    def skip(self):
        if self.batch or self.photo is None:
            return
        try:
            self.session.decide(self.photo)
            self.draft_dirty = False
            self.reports_dirty = True
            self.invalidate()
            self.decided()
        except Exception as exc:
            self.failure("skipping photo", exc)

    def failure(self, phase, exc):
        self.reports_dirty = True
        self.session.error(self.photo.path if self.photo else "", phase, exc)
        self.status.set(str(exc))
        messagebox.showerror("Herbivora", str(exc), parent=self.root)

    def confirm(self):
        if self.batch:
            return
        counts = self.session.counts()
        dialog = tk.Toplevel(self.root)
        dialog.title("Ready to Process")
        dialog.transient(self.root)
        dialog.grab_set()
        frame = ttk.Frame(dialog, padding=18)
        frame.pack(fill="both", expand=True)
        number = counts["aceptada"]
        text = (f"Reviewed · {len(self.names) - counts['pendiente'] - counts['existing']}\n"
                f"Accepted · {counts['aceptada'] + counts['incorporada']}\n"
                f"Skipped · {counts['omitida']}\n"
                f"Pending · {counts['pendiente']}\n"
                f"Already added · {counts['incorporada']}\n\n"
                f"Generate the binary masks and white-background images for {number} accepted photos and add them to the final dataset?\n"
                "Processing uses the latest masks saved with Accept and Next.")
        ttk.Label(frame, text=text, justify="left", wraplength=620).pack(anchor="w", pady=(0, 14))
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        def run():
            dialog.destroy()
            self.start_batch()
        def review():
            dialog.destroy()
            if not self.next_pending() and self.index is not None:
                self.open(self.index)
        ttk.Button(actions, text="Process and Add", command=run,
                   state="normal" if number else "disabled").pack(side="left")
        cancel = ttk.Button(actions, text="Cancel", command=dialog.destroy)
        cancel.pack(side="left", padx=6)
        ttk.Button(actions, text="Review Again", command=review).pack(side="left")
        self.apply_fonts(frame)
        cancel.focus_set()

    def start_batch(self):
        self.invalidate()
        self.batch = True
        self.refresh()
        self.status.set("Validating and adding accepted photos…")
        future = self.pool.submit(self.session.incorporate)
        self.root.after(75, lambda: self.poll_batch(future))

    def poll_batch(self, future):
        if not future.done():
            self.root.after(75, lambda: self.poll_batch(future))
            return
        self.batch = False
        self.states = self.session.states()
        self.refresh()
        try:
            done, failed = future.result()
            self.reports_dirty = False
            if done and self.on_publish:
                self.on_publish()
            self.status.set(f"Added {done} · Errors {failed}. See the review logs for details.")
            if self.close_on_success and done and not failed:
                self.close_after_batch = True
            elif not self.close_after_batch:
                if failed:
                    messagebox.showwarning("Segmentation Needs Review", self.status.get(), parent=self.root)
                else:
                    messagebox.showinfo("Segmentation Completed", self.status.get(), parent=self.root)
        except Exception as exc:
            if self.close_after_batch:
                self.reports_dirty = True
                self.session.error("", "publishing batch", exc)
            else:
                self.failure("publishing batch", exc)
        finally:
            if self.close_after_batch:
                self.close()

    def close(self):
        if self.batch:
            self.close_after_batch = True
            self.status.set("This window will close when processing finishes.")
            return
        try:
            self.save_draft()
            if self.reports_dirty or not (self.session.reports / "registro_segmentaciones.csv").exists():
                self.session.write_reports()
        except Exception as exc:
            warnings.warn(f"Could not export review reports: {exc}", RuntimeWarning)
        self.closing = True
        if self.redraw_pending is not None:
            self.root.after_cancel(self.redraw_pending)
            self.redraw_pending = None
        self.invalidate()
        if self.prediction_poll is not None:
            self.root.after_cancel(self.prediction_poll)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "pending", "inventory", "final", "reports"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--duplicates", type=Path)
    parser.add_argument("--fallback-source", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    from gui.main import _ensure_tcl_tk_env
    _ensure_tcl_tk_env()
    session = Session(args.source, args.pending, args.inventory, args.final, args.reports,
                      args.duplicates, args.fallback_source)
    import os
    os.environ.setdefault("YOLO_CONFIG_DIR", str(session.reports / "runtime"))
    session.write_reports()
    root = tk.Tk()
    ReviewWindow(root, session, PromptModel(args.weights, args.device))
    root.mainloop()


if __name__ == "__main__":
    main()


