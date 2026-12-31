"""Flat-folder inventory and persistent per-stage progress."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import sqlite3
import tkinter as tk
from tkinter import ttk

from PIL import Image

from gui.calibration import calibration_label, read_json
from gui.pipeline import _load_circle_overrides, _scale_for_crop, scale_json_path
from gui.batch_journal import BatchJournal, batch_database, file_stamp, flat_inventory, output_exists
from image_io import is_image_path
from gui.paths import analyzed_dir, canonical_leaf_id, leaf_roi_preview_dir, mask_path_for_white_bg, segmentation_dir, white_bg_dir

STAGES = ("Segmentation", "Contour", "Analysis")
STATUSES = ("All", "Pending", "Review", "Advisory", "Failed", "Done", "Existing", "Running", "Interrupted", "Blocked", "Stale")


def inspect_inputs(source):
    inventory = []
    for path, issue in flat_inventory(source):
        if not issue:
            try:
                with Image.open(path) as image:
                    image.load()
            except (OSError, ValueError) as exc:
                issue = f"Unreadable image: {exc}"
        inventory.append((path, issue, file_stamp(path)))
    return inventory


_ENCLOSED_NOTES = {
    "unverified_background_at_enclosed_gaps": "Could not verify background through enclosed gaps",
    "ambiguous_enclosed_tissue": "Could not distinguish tissue from background in enclosed gaps",
}


@lru_cache(maxsize=256)
def _segmentation_issue(image, mask, image_stamp, mask_stamp):
    # Stamps invalidate the check when a photo is replaced or reprocessed.
    if not image_stamp or not mask_stamp:
        return "Segmented image or mask is missing"
    try:
        with Image.open(image) as segmented, Image.open(mask) as saved_mask:
            segmented.load()
            if segmented.size != saved_mask.size:
                return "Segmented image and mask have different dimensions"
            if saved_mask.convert("L").getextrema()[1] <= 127:
                return "Segmentation mask is empty"
    except (OSError, ValueError) as exc:
        return f"Could not read segmentation output: {exc}"
    return ""


def work_rows(inventory, output, records, active_stage):
    derivatives = {}
    folder = white_bg_dir(output)
    if folder.is_dir():
        for path in sorted(folder.iterdir(), key=lambda p: (len(p.name), p.name)):
            if path.is_file() and is_image_path(path):
                derivatives.setdefault(canonical_leaf_id(path.stem).casefold(), path)
    contour = leaf_roi_preview_dir(output)
    analyzed = analyzed_dir(output)
    for original, issue, stamp in inventory:
        record = records.get(("Segmentation", original.name))
        native = folder / record[3] if record and record[3] else derivatives.get(
            canonical_leaf_id(original.stem).casefold())
        stem = native.stem if native else ""
        names = (original.name, native.name if native else "", native.name if native else "")
        artifact = (native, contour / "overlays" / f"{stem}_leaf_overlay.jpg",
                    analyzed / f"{stem}_analyzed.jpg")
        status = []
        detail = []
        for index, stage in enumerate(STAGES):
            current = records.get((stage, names[index]))
            valid = bool(artifact[index] and output_exists(artifact[index]))
            if index == 0 and valid:
                valid = output_exists(mask_path_for_white_bg(native, output))
            if issue:
                label, reason = "Blocked", issue
            elif current:
                label, reason, signature, _ = current
                dependency = stamp if index == 0 else file_stamp(native)
                if signature[0] != dependency:
                    label, reason = "Stale", "Input changed since processing"
                elif index == 2 and signature[1] != file_stamp(mask_path_for_white_bg(native, output)):
                    label, reason = "Stale", "Contour mask changed. Run Analysis again."
                elif label == "Done" and not valid:
                    label, reason = "Stale", f"Saved {stage.lower()} output is missing"
                elif index and status[0] == "Stale":
                    label, reason = "Stale", "Original photo or segmentation changed"
                elif label == "Ready to copy":
                    label, reason = ("Running" if active_stage == stage else "Interrupted"), "Contour ready to save"
                elif label == "Running" and active_stage != stage:
                    label, reason = "Interrupted", "Resume this stage"
            else:
                label, reason = ("Existing", "Output found; processing parameters not recorded") if valid else ("Pending", "")
            if index == 0 and label == "Review":
                mask = mask_path_for_white_bg(native, output) if native else None
                problem = _segmentation_issue(
                    native, mask, tuple(file_stamp(native) or ()), tuple(file_stamp(mask) or ()),
                )
                reasons = {item.strip() for item in reason.split(",")} if reason else set()
                if problem:
                    label, reason = "Failed", f"{problem}. {reason}".strip()
                elif record[3] and reasons and reasons <= _ENCLOSED_NOTES.keys():
                    label = "Advisory"
                    reason = "; ".join(_ENCLOSED_NOTES[item] for item in sorted(reasons))
            status.append(label)
            detail.append(reason)
        yield original, status, detail, artifact


class BatchBoard(tk.Toplevel):
    def __init__(self, parent, source, output, active_stage, open_photo, cancel, *, restore=None, scale_state=None):
        super().__init__(parent)
        self.title("Herbivora — Batch inventory and review")
        self.geometry("1020x570")
        self.minsize(740, 380)
        self.source, self.output = source, output
        self.active_stage, self.open_photo = active_stage, open_photo
        self.scale_state = scale_state
        self.journal = batch_database(source, output)
        self.inventory = []
        self.rows = {}
        self.snapshot = None
        self.stage_snapshot = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.loaded = False
        self.render_key = None
        self.summary = tk.StringVar(value="Checking images…")
        ttk.Label(self, text=f"Input  {source}\nResults  {output}", padding=8).pack(anchor="w")
        ttk.Label(self, textvariable=self.summary, padding=8).pack(anchor="w")
        self.progress = ttk.Progressbar(self, mode="determinate")
        self.progress.pack(fill="x", padx=8, pady=(0, 8))
        filters = ttk.Frame(self, padding=(8, 0, 8, 6))
        filters.pack(fill="x")
        self.stage = tk.StringVar(value=STAGES[0])
        self.status = tk.StringVar(value=STATUSES[0])
        self.query = tk.StringVar()
        for label, var, values in (("Stage", self.stage, STAGES), ("Status", self.status, (*STATUSES, "Scale review") if scale_state else STATUSES)):
            ttk.Label(filters, text=label).pack(side="left", padx=(0, 4))
            ttk.Combobox(filters, textvariable=var, values=values, state="readonly", width=16).pack(side="left", padx=(0, 12))
        ttk.Label(filters, text="Filename").pack(side="left", padx=(0, 4))
        ttk.Entry(filters, textvariable=self.query).pack(side="left", padx=(0, 8), fill="x", expand=True)
        ttk.Button(filters, text="Refresh inventory", command=self.scan).pack(side="right")

        area = ttk.Frame(self, padding=(8, 0, 8, 0))
        area.pack(fill="both", expand=True)
        self.table = ttk.Treeview(area, columns=("photo", "segment", "contour", "analysis", "detail"),
                                  show="headings", selectmode="browse")
        for column, label, width in zip(self.table["columns"],
                                        ("Original photo", *STAGES, "Details for selected stage"),
                                        (230, 100, 90, 90, 360)):
            self.table.heading(column, text=label)
            self.table.column(column, width=width, stretch=column in ("photo", "detail"))
        scroll = ttk.Scrollbar(area, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.table.bind("<Double-1>", lambda _event: self.open_selected())
        actions = ttk.Frame(self, padding=8)
        actions.pack(fill="x")
        ttk.Button(actions, text="Open selected photo", command=self.open_selected).pack(side="left")
        if restore:
            ttk.Button(actions, text="Restore saved batch settings", command=restore).pack(side="left", padx=8)
        self.stop = ttk.Button(actions, text="Stop current job", command=cancel)
        self.stop.pack(side="right")
        self.scan()
        self.poll_id = self.after(700, self.refresh)
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    def scan(self):
        if hasattr(self, "future") and not self.future.done():
            return
        self.loaded = False
        self.summary.set("Checking images…")
        self.future = self.executor.submit(inspect_inputs, self.source)
        self.stage_snapshot = None

    def refresh(self):
        self.poll_id = self.after(700, self.refresh)
        active = self.active_stage()
        self.stop.configure(state="normal" if active else "disabled")
        if not self.loaded:
            if not self.future.done():
                return
            try:
                self.inventory = self.future.result()
            except OSError as exc:
                self.summary.set(str(exc))
                return
            self.loaded = True
        stage_snapshot = self.stage_snapshot
        want_scale = self.status.get() == "Scale review"
        if stage_snapshot is None:
            self.stage_snapshot = self.executor.submit(self.read_rows, active, want_scale)
        elif stage_snapshot.done():
            try:
                self.snapshot = stage_snapshot.result()
            except sqlite3.OperationalError:
                pass
            except OSError as exc:
                self.summary.set(str(exc))
                return
            self.stage_snapshot = self.executor.submit(self.read_rows, active, want_scale)
        if self.snapshot is None:
            return
        rows, scales = self.snapshot
        stage = self.stage.get()
        index = STAGES.index(stage)
        counts = Counter(row[1][index] for row in rows)
        available = sum(not issue for _, issue, _ in self.inventory)
        progress = f"\nRunning {active}" if active else ""
        totals = "  ·  ".join(f"{label} {counts[label]}" for label in STATUSES[1:] if counts[label])
        finished = counts["Done"] + counts["Advisory"] + counts["Review"] + counts["Failed"] + counts["Existing"]
        self.progress.configure(maximum=max(1, available), value=finished)
        self.summary.set(f"{len(rows)} photos  ·  {available} readable without name conflicts{progress}\n{stage}  ·  {totals}")
        scale_filter = self.status.get() == "Scale review"
        filtered = [
            row for row in rows if self.query.get().casefold() in row[0].name.casefold()
            and (scales.get(row[0].name, {}).get("calibration_status") in {"review", "failed", "invalid", "not_detected"} if scale_filter
                 else self.status.get() in ("All", row[1][index]))
        ]
        values = {
            row[0].name: (row[0].name, *row[1], calibration_label(scales[row[0].name]) if scale_filter
                          else row[2][index])
            for row in filtered
        }
        self.rows = {row[0].name: row for row in filtered}
        if self.render_key == values:
            return
        previous = self.render_key
        self.render_key = values
        if previous is not None and previous.keys() == values.keys():
            for name, row in values.items():
                if previous[name] != row:
                    self.table.item(name, values=row)
            return
        selection = self.table.selection()
        offset = self.table.yview()[0]
        self.table.delete(*self.table.get_children())
        for name, row in values.items():
            self.table.insert("", "end", iid=name, values=row)
        if selection and selection[0] in values:
            self.table.selection_set(selection[0])
        self.table.yview_moveto(offset)

    def read_rows(self, active, want_scale=False):
        rows = list(work_rows(self.inventory, self.output, BatchJournal.snapshot(self.journal), active))
        scales = {}
        state = self.scale_state() if want_scale and self.scale_state else None
        if state is not None:
            overrides = _load_circle_overrides(self.output)
            reports = read_json(scale_json_path(self.output))
            for source, _, _, artifacts in rows:
                crop = artifacts[0]
                if crop is None or not crop.is_file():
                    continue
                meta = read_json(segmentation_dir(self.output) / "metadata" / f"{canonical_leaf_id(crop.stem)}.json")
                override = overrides.get(source.stem, {})
                result = _scale_for_crop(state, meta, override)
                saved = reports.get(crop.name, {})
                if (not override and result["calibration_status"] in {"review", "failed", "invalid", "not_detected"} and isinstance(saved, dict)
                        and saved.get("calibration_source") == "original_photo"
                        and saved.get("calibration_status") == "calibrated"
                        and saved.get("calibration_diameter_mm") == state.birefnet_known_diameter_mm):
                    result = saved
                scales[source.name] = result
        return rows, scales

    def open_selected(self):
        selection = self.table.selection()
        if selection:
            original, statuses, _, artifacts = self.rows[selection[0]]
            stage = "Segmentation" if self.status.get() == "Scale review" else self.stage.get()
            index = STAGES.index(stage)
            self.open_photo(stage, original, artifacts[index], statuses[index])

    def destroy(self):
        if hasattr(self, "poll_id"):
            self.after_cancel(self.poll_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().destroy()
