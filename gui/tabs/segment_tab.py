"""Segmentation Tab — BiRefNet + MobileSAM, Otsu+LAB, and Leaf-UNet methods."""

from __future__ import annotations

from pathlib import Path
from tkinter import messagebox, simpledialog

import customtkinter as ctk

from gui.calibration import calibration_label, positive_number, read_json
from gui.paths import (
    canonical_leaf_id,
    segmentation_dir,
    BIREFNET_DEFAULTS,
    FASTSAM_PETRI_DEFAULTS,
    PIPELINE_RESOLUTION,
    SEGMENT_METHOD_GROUPS,
    SEGMENT_METHOD_LABELS,
)
from gui.pipeline import (
    _scale_for_crop,
    photo_scale_override,
    scale_json_path,
    after_fastsam_merge,
    build_birefnet_args,
    build_intact_args,
    build_fastsam_args,
    build_whitebg_args,
    needs_fastsam_step,
    prepare_fastsam_dirs,
    script_path,
)
from gui.image_sources import segment_sources
from gui.state import ProjectState
from gui.widgets.grouped_menu import group_dropdown
from gui.widgets.image_carousel import ImageCarousel
from gui.widgets.split_pane import SplitPane
from gui.widgets.info_button import InfoButton

# Distinct SAM preview colors for multi-leaf clicks on the same photo.
_MULTI_LEAF_PREVIEW_COLORS: tuple[tuple[int, int, int], ...] = (
    (135, 206, 250),
    (144, 238, 144),
    (255, 182, 193),
    (255, 218, 185),
    (221, 160, 221),
    (255, 255, 153),
)


class SegmentTab(ctk.CTkFrame):
    def __init__(self, master, state: ProjectState, on_change, **kwargs) -> None:
        super().__init__(master, **kwargs)
        self._state = state
        self._on_change = on_change
        self._run_cb = None
        self._review_launcher = None
        self._review_allowed = lambda: True
        self._low_confidence_stems: list[str] = []
        self._pick_dot_stem: str | None = None
        self._pick_dot_diameter_mm = None
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        split = SplitPane(self)
        split.grid(row=0, column=0, sticky="nsew")

        scroll = ctk.CTkScrollableFrame(split)
        scroll.grid_columnconfigure(0, weight=1)

        right_panel = ctk.CTkFrame(split, fg_color="transparent")
        right_panel.grid_rowconfigure(1, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)

        self._warn_banner = ctk.CTkFrame(right_panel, fg_color=("#fff3cd", "#4a3c1d"))
        self._warn_banner.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 0))
        self._warn_banner.grid_columnconfigure(0, weight=1)
        self._warn_label = ctk.CTkLabel(
            self._warn_banner,
            text="",
            anchor="w",
            justify="left",
            wraplength=380,
        )
        self._warn_label.grid(row=0, column=0, sticky="w", padx=8, pady=6)
        self._leaf_tool_btn = ctk.CTkButton(
            self._warn_banner,
            text="Leaf",
            width=72,
            command=lambda: self._on_click_tool("leaf"),
        )
        self._leaf_tool_btn.grid(row=0, column=1, padx=(4, 0), pady=6)
        self._leaf_tool_btn.grid_remove()
        self._scale_tool_btn = ctk.CTkButton(
            self._warn_banner,
            text="Scale",
            width=72,
            command=lambda: self._on_click_tool("scale"),
        )
        self._scale_tool_btn.grid(row=0, column=2, padx=(4, 0), pady=6)
        self._scale_tool_btn.grid_remove()
        self._mark_scale_btn = ctk.CTkButton(
            self._warn_banner,
            text="Mark scale",
            width=110,
            command=self._on_mark_scale_circle,
        )
        self._mark_scale_btn.grid(row=0, column=3, padx=(4, 0), pady=6)
        self._mark_scale_btn.grid_remove()
        self._warn_btn = ctk.CTkButton(
            self._warn_banner, text="Adjust blue dot", width=140,
            command=self._on_adjust_blue_dot,
        )
        self._warn_btn.grid(row=0, column=4, padx=8, pady=6)
        self._warn_banner.grid_remove()
        self._pick_dot_interactive = False
        self._click_tool = "leaf"

        self._carousel = ImageCarousel(
            right_panel,
            title="Segmentation",
            eraser_enabled=False,
            eraser_source_key="Leaves (white_bg)",
            output_root_provider=lambda: self._state.output_path(),
            show_job_status=True,
            show_filename=False,
        )
        self._carousel.grid(row=1, column=0, sticky="nsew")
        self._carousel.set_pick_dot_callback(self._on_pick_dot_picked)
        self._carousel.set_point_click_callback(None)
        self._carousel.set_image_changed_callback(self._on_carousel_image_changed)
        self._carousel.set_source_changed_callback(self._on_carousel_source_changed)

        action_bar = ctk.CTkFrame(right_panel, fg_color="transparent")
        action_bar.grid(row=2, column=0, sticky="ew", padx=8, pady=(4, 8))
        action_bar.grid_columnconfigure(0, weight=1)
        action_bar.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            action_bar,
            text="Re-analyze this photo",
            height=36,
            fg_color=("#2d8a4e", "#1f6b3a"),
            hover_color=("#256e3e", "#18562f"),
            text_color="white",
            command=self._on_reanalyze_click,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            action_bar,
            text="Delete this photo",
            height=36,
            fg_color=("#c0392b", "#922b21"),
            hover_color=("#a93226", "#7b241c"),
            text_color="white",
            command=self._on_delete_photo,
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        scale_bar = ctk.CTkFrame(right_panel)
        scale_bar.grid(row=3, column=0, sticky="ew", padx=8, pady=(0, 8))
        self._photo_scale_status = ctk.CTkLabel(scale_bar, text="", anchor="w", wraplength=560)
        self._photo_scale_status.pack(fill="x", padx=6)
        self._correct_scale_btn = ctk.CTkButton(
            scale_bar, text="Correct scale", command=self._on_adjust_blue_dot, width=120,
        )

        split.set_left(scroll)
        split.set_right(right_panel)

        ctk.CTkLabel(
            scroll, text="Segmentation", font=ctk.CTkFont(size=18, weight="bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 12))

        row_method = ctk.CTkFrame(scroll, fg_color="transparent")
        row_method.grid(row=1, column=0, sticky="ew", pady=4)
        ctk.CTkLabel(row_method, text="Segmentation method:").pack(side="left")
        self._segmentation_method = ctk.CTkComboBox(
            row_method,
            values=[
                SEGMENT_METHOD_LABELS[key] for keys in SEGMENT_METHOD_GROUPS.values() for key in keys
            ],
            command=self._on_method_change,
            width=270,
        )
        self._segmentation_method.set("BiRefNet + MobileSAM [RECOMMENDED]")
        group_dropdown(self._segmentation_method, {
            title: [SEGMENT_METHOD_LABELS[key] for key in keys] for title, keys in SEGMENT_METHOD_GROUPS.items()
        })
        self._segmentation_method.pack(side="left", padx=8)
        InfoButton(
            row_method,
            title="Segmentation method",
            message=(
                "AUTO\n\n"
                "BiRefNet + MobileSAM [Default]: Highest edge precision for serrated/lobed leaves. "
                "Detects blue reference dot automatically for mm² calibration. Requires GPU + internet (first run downloads models ~200 MB).\n\n"
                "Otsu + LAB [FAST]: Classical computer-vision method. "
                "No GPU or model download required. Best for clean white-background photos of intact green leaves.\n\n"
                "MobileSAM automatic: Segments one leaf per photo without clicks. MobileSAM and the paper "
                "color keep small holes open and keep necrotic tissue. BiRefNet runs only when a photo needs a "
                "second check. Best for one leaf on plain paper. Check the photos marked Review, and correct them "
                "with Re-analyze this photo and Interactive segmentation.\n\n"
                "MANUAL\n\n"
                "Interactive segmentation: Open the MobileSAM review window, mark foreground and "
                "background points, and approve masks before processing.\n\n"
                "Press Run segmentation to review the photos in the Project input folder. "
                "In the reviewer, select Only Leaf or Leaf + Scale before accepting.\n\n"
                "Multi-leaf photos: enable 'Multiple leaves per photo' on the Project tab "
                "— uses Interactive segmentation only. Click each separated leaf one by one "
                "with the Leaf tool; use Scale for the blue reference dot."
            ),
        ).pack(side="left", padx=4)
        self._multi_leaf_badge = ctk.CTkLabel(
            row_method,
            text="Multi-leaf ON",
            text_color=("#1f6aa5", "#5dade2"),
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self._multi_leaf_badge.pack(side="left", padx=(8, 0))
        self._multi_leaf_badge.pack_forget()

        self._interactive_frame = ctk.CTkFrame(scroll, fg_color=("gray92", "gray18"))
        self._interactive_frame.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self._interactive_frame.grid_columnconfigure(0, weight=1)
        self._multi_mode_label = ctk.CTkLabel(
            self._interactive_frame,
            text="Interactive click mode:",
            font=ctk.CTkFont(weight="bold"),
        )
        self._multi_mode_label.grid(row=0, column=0, sticky="w", padx=10, pady=(8, 2))
        mode_row = ctk.CTkFrame(self._interactive_frame, fg_color="transparent")
        mode_row.grid(row=1, column=0, sticky="w", padx=10, pady=(0, 8))
        self._cb_only_leaf = ctk.CTkCheckBox(
            mode_row,
            text="Only leaf",
            command=lambda: self._on_interactive_mode_change("leaf_only"),
        )
        self._cb_only_leaf.pack(side="left", padx=(0, 12))
        self._cb_leaf_scale = ctk.CTkCheckBox(
            mode_row,
            text="Leaf + scale",
            command=lambda: self._on_interactive_mode_change("leaf_scale"),
        )
        self._cb_leaf_scale.pack(side="left")
        InfoButton(
            mode_row,
            title="Interactive click mode",
            message=(
                "Only leaf: click once on the leaf. No scale reference — results in % damage only.\n\n"
                "Leaf + scale: use the Leaf / Scale buttons next to Clear selections. "
                "Leaf: click each green leaf. Scale: click the blue reference circle. "
                "Set the reference diameter for the batch in Project."
            ),
        ).pack(side="left", padx=8)
        self._multi_mode_row = mode_row
        self._interactive_frame.grid_remove()

        ctk.CTkLabel(
            scroll,
            text=f"",
            text_color="gray",
            anchor="w",
        ).grid(row=3, column=0, sticky="w", pady=(10, 4))

        adv_header = ctk.CTkFrame(scroll, fg_color="transparent")
        adv_header.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self._adv_toggle = ctk.CTkButton(
            adv_header,
            text="Advanced options  ▼",
            width=160,
            height=28,
            fg_color="transparent",
            border_width=1,
            anchor="w",
            command=self._toggle_advanced,
        )
        self._adv_toggle.pack(side="left")

        _hidden = ctk.CTkFrame(self, fg_color="transparent")
        self._build_fastsam_options(_hidden)

        self._birefnet_frame = ctk.CTkFrame(scroll, fg_color=("gray92", "gray18"))
        self._birefnet_frame.grid_columnconfigure(1, weight=1)
        self._build_birefnet_options(self._birefnet_frame)

        ctk.CTkLabel(
            scroll,
            text=(
                ""
            ),
            text_color="gray",
            wraplength=360,
            justify="left",
        ).grid(row=6, column=0, sticky="w", pady=8)

        self._run_button = ctk.CTkButton(
            scroll,
            text="Run segmentation",
            height=40,
            font=ctk.CTkFont(weight="bold"),
            command=self._on_run,
        )
        self._run_button.grid(row=7, column=0, sticky="ew", pady=(16, 4))

        self._reanalyze_cb = None
        self._interactive_finalize_cb = None
        self._photo_replacement = None
        self._replacement_reviewer = None
        self._replacement_dialog = None
        self._interactive_busy = False
        self._was_interactive = False
        self._multi_leaf_lock_active = False
        self._scale_click_from_button = False

        self._adv_visible = False
        self._birefnet_frame.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        if self._state.segment_advanced_expanded:
            self._show_advanced()
        else:
            self._hide_advanced()

    # ------------------------------------------------------------------
    # Re-analyze single photo
    # ------------------------------------------------------------------

    def set_reanalyze_callback(self, cb) -> None:
        self._reanalyze_cb = cb

    def set_interactive_finalize_callback(self, cb) -> None:
        """cb() starts in-process BiRefNet finalize of all click selections."""
        self._interactive_finalize_cb = cb

    def refresh_current_image(self) -> None:
        self._carousel.refresh()
        self._interactive_busy = False
        self._apply_interactive_ui()

    def cleanup_reanalyze_temp(self) -> None:
        if self._photo_replacement is not None:
            self._photo_replacement.close()
            self._photo_replacement = None

    def finish_reanalysis(self):
        replacement = self._photo_replacement
        crop = replacement.publish(self._replacement_method)
        output = self._state.output_path()
        if output is not None and output.resolve() == replacement.output:
            self.refresh_preview(show_results=True)
            self._carousel.select_path(crop)
        return crop

    def _find_source_file(self, input_dir: "Path", stem: str) -> "Path | None":
        from gui.paths import VALID_EXT
        for p in input_dir.iterdir():
            if p.stem == stem and p.suffix.lower() in VALID_EXT:
                return p
        return None

    def _on_reanalyze_click(self) -> None:
        if not self._reanalyze_cb or not self._review_allowed() or self._photo_replacement is not None:
            return
        if self._replacement_dialog is not None and self._replacement_dialog.winfo_exists():
            self._replacement_dialog.lift()
            return
        current = self._carousel.current_path
        output, input_dir = self._state.output_path(), self._state.input_path()
        if current is None or output is None or input_dir is None:
            messagebox.showwarning("Re-analyze this photo", "Select a photo in a configured project.")
            return
        source, _, _ = self._photo_scale_context(current)
        if source is None:
            from gui.paths import list_images
            from segmentation.leafsnap_review import project_photo_id

            leaf_id = canonical_leaf_id(current.stem.removesuffix("_mask"))
            for kind in ("lab", "field"):
                group = input_dir / kind
                if group.is_dir():
                    for species in group.iterdir():
                        source = next((path for path in list_images(species)
                                       if project_photo_id(path.relative_to(input_dir).as_posix()) == leaf_id), None)
                        if source:
                            break
                    if source:
                        break
        if source is None or not source.is_file():
            messagebox.showerror("Re-analyze this photo", f"Could not locate the original for {current.name}.")
            return
        if current.parent.name == "white_bg" and current.resolve().is_relative_to(segmentation_dir(output).resolve()):
            target = current
        else:
            from gui.paths import list_images, white_bg_dir

            leaf_id = source.stem if current == source else canonical_leaf_id(current.stem.removesuffix("_mask"))
            folder = (current.parent.parent / "white_bg"
                      if current.parent.name == "masks" and current.resolve().is_relative_to(segmentation_dir(output).resolve())
                      else white_bg_dir(output))
            matches = [path for path in list_images(folder) if canonical_leaf_id(path.stem) == leaf_id]
            if len(matches) > 1:
                messagebox.showwarning("Re-analyze this photo", "Select the specific image in Leaves (white_bg).")
                return
            if not matches:
                messagebox.showinfo("Re-analyze this photo", "This photo has no saved segmentation to replace.")
                return
            target = matches[0]
        self._choose_replacement_method(source, output, target)

    def _choose_replacement_method(self, source, output, target):
        groups = {title: {SEGMENT_METHOD_LABELS[key].split(" [")[0]: key for key in keys}
                  for title, keys in SEGMENT_METHOD_GROUPS.items()}
        labels = {label: key for members in groups.values() for label, key in members.items()}
        dialog = self._replacement_dialog = ctk.CTkToplevel(self.winfo_toplevel())
        dialog.title("Re-analyze this photo")
        dialog.geometry("425x175")
        dialog.resizable(False, False)
        dialog.transient(self.winfo_toplevel())
        ctk.CTkLabel(dialog, text=source.name, wraplength=390).pack(padx=14, pady=(12, 4))
        method = ctk.CTkOptionMenu(dialog, values=list(labels), width=310)
        group_dropdown(method, {title: list(members) for title, members in groups.items()})
        method.set(SEGMENT_METHOD_LABELS[self._state.validate_segmentation_method()].split(" [")[0])
        method.pack(pady=6)
        actions = ctk.CTkFrame(dialog, fg_color="transparent")
        actions.pack(pady=8)

        def apply():
            selected = labels[method.get()]
            dialog.destroy()
            self._start_photo_replacement(source, output, target, selected)

        ctk.CTkButton(actions, text="Cancel", width=100, command=dialog.destroy).pack(side="left", padx=5)
        ctk.CTkButton(actions, text="Apply to this photo", command=apply).pack(side="left", padx=5)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.bind("<Map>", lambda event: dialog.grab_set() if event.widget is dialog else None)

    def _start_photo_replacement(self, source, output, target, method):
        from dataclasses import replace
        from gui.photo_replacement import PhotoReplacement
        from gui.project_review import ReviewLauncher

        if self._review_launcher and self._review_launcher.active:
            self._review_launcher.window.lift()
            return
        if not self._review_allowed() or self._photo_replacement is not None:
            return
        try:
            replacement = self._photo_replacement = PhotoReplacement(source, output, target, self._state.input_path())
            self._replacement_method = method
            if method == "interactive_mobilesam":
                defaults = self._mobile_scale_defaults(source.name)
                self._replacement_reviewer = ReviewLauncher(
                    self.winfo_toplevel(), lambda _has_scale: self.finish_reanalysis(),
                    self.cleanup_reanalyze_temp,
                )
                self._replacement_reviewer.open_project(
                    replacement.input, replacement.staged_output, self._state.mobilesam_model, defaults[1],
                    photo_name=replacement.staged_source.name, scale_defaults=lambda _name: defaults,
                )
                return
            state = replace(self._state, input_dir=str(replacement.input), output_dir=str(replacement.staged_output))
            self._reanalyze_cb(method, replacement, state)
        except (OSError, ValueError) as exc:
            self.cleanup_reanalyze_temp()
            messagebox.showerror("Re-analyze this photo", str(exc))

    def _on_delete_photo(self) -> None:
        from gui.paths import mask_path_for_white_bg, work_white_bg_copy
        current = self._carousel.current_path
        if current is None:
            messagebox.showwarning("No image", "No image is currently displayed.")
            return
        if not messagebox.askyesno(
            "Delete photo",
            f"Remove '{current.name}' from the segmentation output?\n\n"
            "The leaf image and its mask will be deleted so this image is skipped "
            "in subsequent steps. The original source photo is not affected.",
            icon="warning",
        ):
            return
        out_root = self._state.output_path()
        current.unlink(missing_ok=True)
        if out_root is not None:
            mask_path_for_white_bg(current, out_root).unlink(missing_ok=True)
            work_white_bg_copy(out_root, current.name).unlink(missing_ok=True)
        self._carousel.refresh()

    def _is_multi_leaf_mode(self) -> bool:
        return bool(getattr(self._state, "multi_leaf_photos", False))

    def _apply_multi_leaf_method_lock(self) -> None:
        """Multi-leaf forces Interactive segmentation; disable automatic methods."""
        from gui.interactive_sam_session import get_session

        session = get_session()
        was_multi = getattr(self, "_multi_leaf_lock_active", False)
        multi = self._is_multi_leaf_mode()
        if multi:
            self._state.segmentation_method = "interactive_mobilesam"
            self._apply_method_label("interactive_mobilesam")
            self._segmentation_method.configure(
                values=[SEGMENT_METHOD_LABELS["interactive_mobilesam"]],
                state="disabled",
            )
            if not was_multi:
                session.selections.clear()
            self._multi_leaf_lock_active = True
            self._update_interactive_mode_panel()
            self._apply_interactive_ui()
        else:
            self._segmentation_method.configure(
                values=[SEGMENT_METHOD_LABELS[key] for keys in SEGMENT_METHOD_GROUPS.values() for key in keys],
                state="normal",
            )
            if was_multi:
                session.multi_leaves.clear()
                session.photo_circles.clear()
            self._multi_leaf_lock_active = False

    def _multi_leaf_preview_layers(self, path: Path | None) -> list[tuple]:
        from gui.interactive_sam_session import get_session

        if path is None:
            return []
        stem = path.stem
        layers = []
        for i, sel in enumerate(get_session().leaves_for_stem(stem)):
            if sel.mask is None or int(sel.mask.sum()) == 0:
                continue
            rgb = _MULTI_LEAF_PREVIEW_COLORS[i % len(_MULTI_LEAF_PREVIEW_COLORS)]
            layers.append((sel.mask, rgb, 0.45))
        return layers

    def _auto_detect_scale_for_current_photo(self, path: Path | None) -> None:
        """Multi-leaf + Leaf + scale: detect blue dot when opening a photo."""
        if not self._is_multi_leaf_mode() or not self._is_leaf_scale_mode():
            return
        source = self._resolve_interactive_source_file() if path else None
        if source is None:
            return
        from gui.interactive_sam_session import get_session

        session = get_session()
        known_mm = float(self._state.birefnet_known_diameter_mm)
        session.ensure_photo_circle(source, known_diameter_mm=known_mm)

    def _on_carousel_image_changed(self, path: Path | None) -> None:
        """Restore MobileSAM preview and show the current photo's calibration."""
        original, meta, override = self._refresh_photo_scale(path)
        if not self._is_interactive_method() or not self._is_multi_leaf_mode():
            self._carousel.clear_preview_mask()
            self._carousel.clear_scale_circle()
            if original and original == path and not self._pick_dot_stem:
                self._show_photo_circle(override, meta)
            return
        # Results / masks view: never show the light-blue SAM overlay
        if self._carousel.current_source_key != "Input photos":
            self._carousel.clear_preview_mask()
            self._carousel.clear_scale_circle()
            return
        from gui.interactive_sam_session import get_session

        session = get_session()
        if self._is_multi_leaf_mode():
            self._auto_detect_scale_for_current_photo(path)
            layers = self._multi_leaf_preview_layers(path)
            if layers:
                self._carousel.set_preview_masks(layers)
            else:
                self._carousel.clear_preview_mask()
        else:
            sel = session.selection_for_path(path)
            if sel is not None:
                self._carousel.set_preview_mask(sel.mask)
            else:
                self._carousel.clear_preview_mask()
        self._apply_scale_circle_overlay(path)
        self._update_interactive_banner()

    def _apply_scale_circle_overlay(self, path: Path | None) -> None:
        if not self._state.reports_physical_area() and not self._is_leaf_scale_mode():
            self._carousel.clear_scale_circle()
            return
        from gui.interactive_sam_session import get_session

        circle = get_session().circle_for_path(path)
        highlight = self._is_multi_leaf_mode() and self._is_leaf_scale_mode()
        if circle and circle.get("found"):
            cx, cy = circle["center_px"]
            self._carousel.set_scale_circle(
                float(cx), float(cy), float(circle["diameter_px"]), highlight=highlight
            )
        else:
            self._carousel.clear_scale_circle()

    def _interactive_click_mode(self) -> str:
        mode = getattr(self._state, "interactive_click_mode", "")
        return mode if mode in ("leaf_only", "leaf_scale") else "leaf_scale"

    def _is_leaf_scale_mode(self) -> bool:
        return self._interactive_click_mode() == "leaf_scale"

    def _refresh_click_tool_styles(self) -> None:
        leaf_on = getattr(self, "_click_tool", "leaf") == "leaf"
        idle_fg = ("gray85", "gray30")
        idle_hover = ("gray75", "gray38")
        idle_text = ("gray15", "gray90")
        self._leaf_tool_btn.configure(
            fg_color=("#2d8a4e", "#1f6b3a") if leaf_on else idle_fg,
            hover_color=("#256e3e", "#18562f") if leaf_on else idle_hover,
            text_color=("white", "white") if leaf_on else idle_text,
        )
        self._scale_tool_btn.configure(
            fg_color=("#1f6aa5", "#1a5276") if not leaf_on else idle_fg,
            hover_color=("#1a5c8d", "#154360") if not leaf_on else idle_hover,
            text_color=("white", "white") if not leaf_on else idle_text,
        )

    def _set_click_tools_visible(self, visible: bool, *, enabled: bool = True) -> None:
        if not hasattr(self, "_leaf_tool_btn"):
            return
        if visible:
            self._leaf_tool_btn.grid()
            self._scale_tool_btn.grid()
            state = "normal" if enabled else "disabled"
            self._leaf_tool_btn.configure(state=state)
            self._scale_tool_btn.configure(state=state)
            self._refresh_click_tool_styles()
        else:
            self._leaf_tool_btn.grid_remove()
            self._scale_tool_btn.grid_remove()

    def _on_click_tool(self, tool: str) -> None:
        if tool not in ("leaf", "scale"):
            tool = "leaf"
        if self._interactive_busy:
            return
        self._click_tool = tool
        self._pick_dot_interactive = False
        self._scale_click_from_button = False
        self._pick_dot_stem = None
        if tool == "scale":
            if not self._is_leaf_scale_mode():
                self._on_interactive_mode_change("leaf_scale")
        self._refresh_click_tool_styles()
        self._update_interactive_banner()
        if self._is_interactive_method():
            from gui.interactive_sam_session import get_session

            if not get_session().mobilesam_ready:
                self._ensure_interactive_models_async()
            self._carousel.enable_point_click_mode(
                get_session().mobilesam_ready and not self._interactive_busy
            )

    def _interactive_stage(self, path: Path | None) -> str:
        """Return 'leaf' | 'scale' | 'done' for the current interactive photo."""
        if not self._is_leaf_scale_mode():
            from gui.interactive_sam_session import get_session

            sel = get_session().selection_for_path(path)
            if sel is not None and sel.mask is not None and int(sel.mask.sum()) > 0:
                return "done"
            return "leaf"

        from gui.interactive_sam_session import get_session

        sel = get_session().selection_for_path(path)
        if sel is None or sel.mask is None or int(sel.mask.sum()) == 0:
            return "leaf"
        if not sel.has_circle:
            return "scale"
        return "done"

    def _set_interactive_checkboxes(self, mode: str) -> None:
        if mode == "leaf_only":
            self._cb_only_leaf.select()
            self._cb_leaf_scale.deselect()
        else:
            self._cb_leaf_scale.select()
            self._cb_only_leaf.deselect()

    def _on_interactive_mode_change(self, mode: str) -> None:
        if mode not in ("leaf_only", "leaf_scale"):
            mode = "leaf_scale"
        # Mutually exclusive: never leave both unchecked
        self._set_interactive_checkboxes(mode)
        self._state.interactive_click_mode = mode
        use_scale = mode == "leaf_scale"
        if not use_scale:
            self._carousel.clear_scale_circle()
            if getattr(self, "_click_tool", "leaf") == "scale":
                self._click_tool = "leaf"
        elif self._is_multi_leaf_mode():
            path = self._carousel.current_path
            self._auto_detect_scale_for_current_photo(path)
            self._apply_scale_circle_overlay(path)
        self._update_interactive_banner()
        self._on_change()

    def _update_interactive_mode_panel(self) -> None:
        if self._is_interactive_method():
            if self._is_multi_leaf_mode():
                self._multi_mode_label.grid()
                self._multi_mode_row.grid()
            else:
                self._multi_mode_label.grid_remove()
                self._multi_mode_row.grid_remove()
            self._set_interactive_checkboxes(self._interactive_click_mode())
            self._interactive_frame.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        else:
            self._interactive_frame.grid_remove()

    def _ensure_interactive_models_async(self) -> None:
        """Load MobileSAM once in a background thread when entering method C."""
        import threading
        from gui.interactive_sam_session import get_session

        session = get_session()
        if session.is_loading_sam:
            return

        weights = self._state.mobilesam_model or None

        def worker() -> None:
            try:
                session.ensure_mobilesam(log=None, weights=weights)
                self.after(0, self._on_mobilesam_loaded)
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_mobilesam_load_failed(err))

        # Fast path: already loaded with the requested weights
        try:
            if session.mobilesam_ready:
                session.ensure_mobilesam(log=None, weights=weights)
                self._on_mobilesam_loaded()
                return
        except Exception:
            pass

        self._warn_label.configure(text="Loading MobileSAM (once)… please wait.")
        self._mark_scale_btn.grid_remove()
        self._set_click_tools_visible(True, enabled=False)
        self._warn_btn.configure(text="…", state="disabled")
        self._warn_banner.grid()
        threading.Thread(target=worker, daemon=True).start()

    def _on_mobilesam_loaded(self) -> None:
        if not (self._is_interactive_method() and self._is_multi_leaf_mode()):
            return
        self._update_interactive_banner()
        self._carousel.enable_point_click_mode(True)

    def _on_mobilesam_load_failed(self, err: str) -> None:
        if not (self._is_interactive_method() and self._is_multi_leaf_mode()):
            return
        messagebox.showerror("MobileSAM load failed", err)
        self._warn_label.configure(text=f"MobileSAM failed to load: {err}")
        self._mark_scale_btn.grid_remove()
        self._set_click_tools_visible(True, enabled=False)
        self._warn_btn.configure(text="Retry", state="normal", command=self._ensure_interactive_models_async)
        self._warn_banner.grid()

    def _update_interactive_banner(self) -> None:
        from gui.interactive_sam_session import get_session

        session = get_session()
        n = session.n_selected
        ready = session.mobilesam_ready
        use_scale = self._is_leaf_scale_mode()
        multi = self._is_multi_leaf_mode()
        tool = getattr(self, "_click_tool", "leaf")
        tool_line = (
            "Tool: Scale — click the blue reference circle."
            if tool == "scale"
            else "Tool: Leaf — click each green leaf (one object per click)."
        )
        self._mark_scale_btn.grid_remove()
        if not ready:
            loading = session.is_loading_sam
            self._warn_label.configure(text="Loading MobileSAM… please wait." if loading else
                                       "Run segmentation opens the review window.")
            self._set_click_tools_visible(True, enabled=not loading)
            self._warn_btn.grid_remove()
        elif multi:
            path = self._carousel.current_path
            stem_n = len(session.leaves_for_stem(path.stem)) if path else 0
            if use_scale:
                circle = session.circle_for_path(path)
                if circle and circle.get("found"):
                    scale_line = (
                        f"Scale marked: d={circle['diameter_px']:.0f}px"
                    )
                else:
                    scale_line = "Scale: click Scale, then the blue circle"
                self._warn_label.configure(
                    text=(
                        f"{tool_line}\n"
                        f"{scale_line}\n"
                        f"This photo: {stem_n} leaf click(s)  ·  Total: {n}  ·  "
                        f"then Run segmentation"
                    )
                )
            else:
                self._warn_label.configure(
                    text=(
                        f"{tool_line}\n"
                        f"This photo: {stem_n} leaf click(s)  ·  Total: {n}  ·  "
                        f"then Run segmentation"
                    )
                )
            self._set_click_tools_visible(True, enabled=True)
            self._warn_btn.configure(
                text="Clear selections",
                state="normal",
                command=self._clear_interactive_selections,
            )
        elif not use_scale:
            self._warn_label.configure(
                text=(
                    f"{tool_line}\n"
                    f"Only leaf — Selected: {n}  ·  then Run"
                )
            )
            self._set_click_tools_visible(True, enabled=True)
        else:
            path = self._carousel.current_path
            stage = self._interactive_stage(path)
            circle = session.circle_for_path(path)
            if circle and circle.get("found"):
                conf = "low-conf" if circle.get("low_confidence") else "ok"
                scale_note = f"scale d={circle['diameter_px']:.0f}px ({conf})"
            elif stage == "scale":
                scale_note = "scale not marked yet"
            else:
                scale_note = "scale optional — use Scale"
            self._warn_label.configure(
                text=(
                    f"{tool_line}\n"
                    f"{scale_note}  ·  Selected: {n}  ·  then Run"
                )
            )
            self._set_click_tools_visible(True, enabled=True)
        if ready:
            self._warn_btn.grid()
            if multi:
                pass  # warn_btn configured in multi branch above
            else:
                self._warn_btn.configure(
                    text="Clear selections",
                    state="normal",
                    command=self._clear_interactive_selections,
                )
        self._warn_banner.grid()

    def _clear_interactive_selections(self) -> None:
        from gui.interactive_sam_session import get_session

        get_session().clear_selections()
        self._carousel.clear_preview_mask()
        self._carousel.clear_scale_circle()
        self._update_interactive_banner()

    def _resolve_interactive_source_file(self) -> Path | None:
        current = self._carousel.current_path
        if current is None:
            return None
        input_dir = Path(self._state.input_dir) if self._state.input_dir else None
        if not input_dir or not input_dir.is_dir():
            return None
        if current.parent.resolve() == input_dir.resolve() and current.is_file():
            return current
        from gui.paths import canonical_leaf_id

        stem = current.stem
        if stem.endswith("_mask"):
            stem = stem[:-5]
        stem = canonical_leaf_id(stem)
        return self._find_source_file(input_dir, stem)

    def _on_mark_scale_circle(self) -> None:
        """Interactive: one click on the blue sticker → MobileSAM fits the circle."""
        if not self._is_leaf_scale_mode():
            messagebox.showinfo(
                "Scale reference off",
                "Select \"Leaf + scale\" in the Interactive click mode to mark the blue sticker.",
            )
            return
        if self._interactive_busy:
            return
        source_file = self._resolve_interactive_source_file()
        if source_file is None:
            messagebox.showwarning(
                "No image",
                "Open an Input photo and configure the input folder first.",
            )
            return
        from gui.interactive_sam_session import get_session

        if not get_session().mobilesam_ready:
            self._ensure_interactive_models_async()
            messagebox.showinfo(
                "Loading model",
                "MobileSAM is still loading. Wait a moment and try Mark scale again.",
            )
            return

        self._pick_dot_stem = source_file.stem
        self._pick_dot_interactive = True  # Mark-scale mode (SAM click)
        self._scale_click_from_button = True
        self._carousel.enable_pick_dot_mode(False)
        self._carousel.enable_point_click_mode(True)
        self._mark_scale_btn.grid_remove()
        self._warn_label.configure(
            text=f"Mark scale: click the blue sticker in '{source_file.name}'."
        )
        self._warn_btn.configure(
            text="Cancel",
            state="normal",
            command=self._on_cancel_mark_scale,
        )
        self._warn_banner.grid()

    def _on_cancel_mark_scale(self) -> None:
        self._pick_dot_stem = None
        self._pick_dot_interactive = False
        self._scale_click_from_button = False
        self._mark_scale_btn.configure(text="Mark scale", command=self._on_mark_scale_circle)
        self._carousel.enable_pick_dot_mode(False)
        self._apply_interactive_ui()

    def _on_interactive_point_click(self, x: float, y: float) -> None:
        if self._interactive_busy:
            return
        if not (self._is_interactive_method() and self._is_multi_leaf_mode()):
            return

        # Scale tool (or legacy Mark-scale): route click to MobileSAM circle fit
        if getattr(self, "_click_tool", "leaf") == "scale" or (
            self._pick_dot_interactive and self._pick_dot_stem is not None
        ):
            self._on_mark_scale_sam_click(x, y)
            return

        source_file = self._resolve_interactive_source_file()
        if source_file is None:
            input_dir = Path(self._state.input_dir) if self._state.input_dir else None
            if not input_dir or not input_dir.is_dir():
                messagebox.showerror(
                    "Input folder not set", "Configure the input folder in tab 1 first."
                )
            else:
                messagebox.showerror(
                    "Source not found",
                    f"Could not find original image for click in:\n{input_dir}",
                )
            return

        # Multi-leaf: each click adds another leaf on this photo
        if self._is_multi_leaf_mode():
            from gui.interactive_sam_session import get_session

            session = get_session()
            if not session.mobilesam_ready:
                self._ensure_interactive_models_async()
                messagebox.showinfo(
                    "Loading model",
                    "MobileSAM is still loading. Wait a moment and click again.",
                )
                return
            self._interactive_busy = True
            self._carousel.enable_point_click_mode(False)
            self._warn_label.configure(text=f"Selecting leaf in {source_file.name}…")
            known_mm = float(self._state.birefnet_known_diameter_mm)
            use_scale = self._is_leaf_scale_mode()

            import threading

            def worker_multi() -> None:
                try:
                    sel = session.predict_multi_leaf_click(
                        source_file,
                        x,
                        y,
                        apply_photo_circle=use_scale,
                        known_diameter_mm=known_mm,
                    )
                    self.after(0, lambda s=sel: self._on_interactive_preview_done(s, None))
                except Exception as e:
                    self.after(0, lambda err=str(e): self._on_interactive_preview_done(None, err))

            threading.Thread(target=worker_multi, daemon=True).start()
            return

        from gui.interactive_sam_session import get_session

        session = get_session()
        if not session.mobilesam_ready:
            self._ensure_interactive_models_async()
            messagebox.showinfo(
                "Loading model",
                "MobileSAM is still loading. Wait a moment and click again.",
            )
            return

        self._interactive_busy = True
        self._carousel.enable_point_click_mode(False)
        self._warn_label.configure(text=f"Selecting leaf in {source_file.name}…")
        known_mm = float(self._state.birefnet_known_diameter_mm)

        import threading

        def worker() -> None:
            try:
                sel = session.predict_click(
                    source_file,
                    x,
                    y,
                    known_diameter_mm=known_mm,
                    detect_circle=False,
                )
                self.after(0, lambda s=sel: self._on_interactive_preview_done(s, None))
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_interactive_preview_done(None, err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_mark_scale_sam_click(self, x: float, y: float) -> None:
        source_file = self._resolve_interactive_source_file()
        if source_file is None:
            self._on_cancel_mark_scale()
            return

        from gui.interactive_sam_session import get_session

        session = get_session()
        if self._pick_dot_stem is None:
            self._pick_dot_stem = source_file.stem
        self._interactive_busy = True
        self._carousel.enable_point_click_mode(False)
        self._warn_label.configure(text=f"MobileSAM fitting scale circle in {source_file.name}…")
        known_mm = float(self._state.birefnet_known_diameter_mm)

        import threading

        def worker() -> None:
            try:
                circle = session.predict_scale_click(
                    source_file, x, y, known_diameter_mm=known_mm
                )
                self.after(0, lambda c=circle: self._on_mark_scale_sam_done(c, None))
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_mark_scale_sam_done(None, err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_mark_scale_sam_done(self, circle: dict | None, err: str | None) -> None:
        from gui.pipeline import save_circle_override
        from gui.interactive_sam_session import get_session

        self._interactive_busy = False
        stem = self._pick_dot_stem
        out_root = self._state.output_path()
        keep_scale_tool = getattr(self, "_click_tool", "leaf") == "scale"

        if err:
            messagebox.showerror("Scale MobileSAM error", err)
            self._carousel.enable_point_click_mode(True)
            self._pick_dot_stem = None
            self._pick_dot_interactive = False
            self._scale_click_from_button = False
            self._update_interactive_banner()
            return

        if not circle or not circle.get("found"):
            reason = (circle or {}).get("reason", "unknown")
            self._carousel.enable_point_click_mode(True)
            self._pick_dot_stem = None
            self._pick_dot_interactive = False
            self._scale_click_from_button = False
            self._warn_label.configure(
                text=(
                    f"Scale click failed ({reason}). "
                    f"Keep Scale selected and click the blue circle again."
                )
            )
            self._warn_btn.configure(
                text="Clear selections",
                state="normal",
                command=self._clear_interactive_selections,
            )
            self._set_click_tools_visible(True, enabled=True)
            self._warn_banner.grid()
            return

        # Success
        self._pick_dot_stem = None
        self._pick_dot_interactive = False
        self._scale_click_from_button = False
        if keep_scale_tool:
            self._click_tool = "scale"

        cx, cy = circle["center_px"]
        d = float(circle["diameter_px"])
        if stem is not None and out_root is not None:
            try:
                save_circle_override(out_root, stem, float(cx), float(cy), d)
            except Exception:
                pass

        path = self._carousel.current_path
        if self._is_multi_leaf_mode():
            layers = self._multi_leaf_preview_layers(path)
            if layers:
                self._carousel.set_preview_masks(layers)
            else:
                self._carousel.clear_preview_mask()
            self._apply_scale_circle_overlay(path)
        else:
            sel = get_session().selection_for_path(path)
            if sel is not None:
                self._carousel.set_preview_mask(sel.mask)
            self._carousel.set_scale_circle(float(cx), float(cy), d)
        self._apply_interactive_ui()

    def _on_interactive_preview_done(self, sel, err: str | None) -> None:
        self._interactive_busy = False
        if not (self._is_interactive_method() and self._is_multi_leaf_mode()):
            return
        self._carousel.enable_point_click_mode(True)
        if err:
            messagebox.showerror("MobileSAM error", err)
            self._update_interactive_banner()
            return
        if sel is not None:
            if self._is_multi_leaf_mode():
                path = self._carousel.current_path
                layers = self._multi_leaf_preview_layers(path)
                if layers:
                    self._carousel.set_preview_masks(layers)
                else:
                    self._carousel.clear_preview_mask()
                self._apply_scale_circle_overlay(path)
            else:
                self._carousel.set_preview_mask(sel.mask)
                if self._is_leaf_scale_mode() and sel.has_circle:
                    self._carousel.set_scale_circle(
                        sel.circle_cx, sel.circle_cy, sel.circle_diameter
                    )
                else:
                    self._carousel.clear_scale_circle()
        self._update_interactive_banner()

    def collect_interactive_finalize_kwargs(self) -> dict:
        """State snapshot for the background BiRefNet finalize job."""
        self.sync_to_state()
        out = self._state.output_path()
        from gui.paths import segmentation_dir

        return {
            "output_dir": segmentation_dir(out) if out else None,
            "project_root": out,
            "known_diameter_mm": float(self._state.birefnet_known_diameter_mm),
            "hybrid_mode": str(self._state.birefnet_hybrid_mode),
            "seg_resolution": int(self._state.birefnet_seg_resolution),
            "output_size": int(self._state.segmentation_output_size()),
            "agreement_threshold": float(self._state.birefnet_agreement_threshold),
            "remove_blue": self._is_leaf_scale_mode(),
        }

    def collect_birefnet_batch_kwargs(self, input_override: Path | None = None, *, multi: bool = False) -> dict:
        """State snapshot for in-process BiRefNet + MobileSAM (method A)."""
        self.sync_to_state()
        out = self._state.output_path()
        from gui.paths import segmentation_dir

        inp = input_override if input_override is not None else self._state.input_path()
        return {
            "input_dir": inp,
            "output_dir": segmentation_dir(out) if out else None,
            "known_diameter_mm": float(self._state.birefnet_known_diameter_mm),
            "hybrid_mode": str(self._state.birefnet_hybrid_mode),
            "seg_resolution": int(self._state.birefnet_seg_resolution),
            "output_size": self._state.segmentation_output_size() if multi else 0,
            "agreement_threshold": float(self._state.birefnet_agreement_threshold),
            "remove_blue": self._state.reports_physical_area(),
            "mobilesam_weights": self._state.mobilesam_model or None,
        }

    def preload_birefnet_models_async(self) -> None:
        """Warm-load BiRefNet + MobileSAM in the background (method A)."""
        import threading
        from gui.interactive_sam_session import get_session

        session = get_session()
        if not self._is_birefnet_method():
            return
        if session.birefnet_ready and session.mobilesam_ready:
            return
        if session.is_loading_sam or session.is_loading_birefnet:
            return

        weights = self._state.mobilesam_model or None

        def worker() -> None:
            try:
                session.ensure_mobilesam(log=None, weights=weights)
                session.ensure_birefnet(log=None)
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------

    def _build_birefnet_options(self, parent: ctk.CTkFrame) -> None:
        pad = {"padx": 10, "pady": 3, "sticky": "w"}
        row = 0

        ctk.CTkLabel(
            parent,
            text="BiRefNet + MobileSAM tuning",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=row, column=0, columnspan=3, **pad)
        row += 1

        ctk.CTkLabel(parent, text="Merge mode:").grid(
            row=row, column=0, padx=(10, 4), pady=3, sticky="w"
        )
        self._birefnet_mode = ctk.CTkComboBox(
            parent,
            values=["evidence", "birefnet_primary", "mobilesam_primary", "intersection", "union"],
            width=180,
        )
        self._birefnet_mode.grid(row=row, column=1, padx=4, pady=3, sticky="w")
        InfoButton(
            parent,
            title="Merge mode",
            message=(
                "BiRefNet provides precise leaf edges; MobileSAM selects which object is the leaf "
                "(e.g. excludes the blue reference dot).\n\n"
                "evidence (default): score BiRefNet, MobileSAM, and an adaptive background prior; recover dark or pale tissue instead of cutting it at the SAM mask. Low-confidence images are marked for review.\n"
                "birefnet_primary: legacy fusion. BiRefNet edges restricted to the SAM leaf; can cut a two-tone leaf in half.\n"
                "mobilesam_primary: SAM defines the leaf; BiRefNet refines the boundary band.\n"
                "intersection: keep overlap only (AND) — strictest; may shrink edges.\n"
                "union: keep either mask (OR) — most inclusive; may add background."
            ),
        ).grid(row=row, column=2, padx=4, pady=3, sticky="w")
        row += 1

        ctk.CTkLabel(
            parent,
            text=(
                "evidence (default): prior-guided fusion for white or yellow backgrounds.\n"
                "birefnet_primary: legacy SAM-gated edges — reversible, but can clip a leaf.\n"
                "mobilesam_primary: SAM body + BiRefNet edge refine — if BiRefNet picks extras.\n"
                "intersection: overlap only (AND) — strictest; may clip borders.\n"
                "union: either mask (OR) — largest; may include artifacts."
            ),
            text_color="gray",
            wraplength=400,
            justify="left",
            anchor="w",
        ).grid(row=row, column=0, columnspan=3, padx=10, pady=(0, 6), sticky="w")
        row += 1

        self._birefnet_agreement = self._adv_entry(
            parent, row, "Agreement threshold:", "flag if IoU < threshold"
        )
        row += 1

        reset_row = ctk.CTkFrame(parent, fg_color="transparent")
        reset_row.grid(row=row, column=0, columnspan=3, sticky="ew", padx=10, pady=(8, 10))
        ctk.CTkButton(
            reset_row,
            text="Reset BiRefNet defaults",
            width=160,
            command=self._reset_birefnet_defaults,
        ).pack(side="left")

    def _build_fastsam_options(self, parent: ctk.CTkFrame) -> None:
        pad = {"padx": 10, "pady": 3, "sticky": "w"}
        row = 0

        ctk.CTkLabel(
            parent,
            text="FastSAM tuning",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=row, column=0, columnspan=3, **pad)
        row += 1

        self._max_leaves = self._adv_entry(parent, row, "Max leaves per photo:", "(empty = no limit)")
        row += 1

        self._stressed = ctk.CTkCheckBox(parent, text="Stressed / yellow-green leaves")
        self._stressed.grid(row=row, column=0, columnspan=2, **pad)
        row += 1

        self._strict_crop = ctk.CTkCheckBox(
            parent, text="Strict crop (foliage-only bbox; excludes blue dot at edges)"
        )
        self._strict_crop.grid(row=row, column=0, columnspan=2, **pad)
        row += 1

        self._reject_dark = ctk.CTkCheckBox(parent, text="Reject dark debris / artifacts")
        self._reject_dark.grid(row=row, column=0, columnspan=2, **pad)
        row += 1

        ctk.CTkLabel(parent, text="Filter thresholds", font=ctk.CTkFont(weight="bold")).grid(
            row=row, column=0, columnspan=3, **pad
        )
        row += 1

        self._min_overlap = self._adv_entry(parent, row, "Min green overlap:", "0.16 recommended")
        row += 1
        self._dark_ratio = self._adv_entry(parent, row, "Dark artifact ratio:", "lower = stricter")
        row += 1
        self._dark_value = self._adv_entry(parent, row, "Dark value threshold:", "HSV V, default 62")
        row += 1
        self._crop_margin = self._adv_entry(parent, row, "Crop margin (px):", "")
        row += 1
        self._max_area = self._adv_entry(parent, row, "Max mask area ratio:", "reject Petri dish")
        row += 1

        ctk.CTkLabel(parent, text="Model inference", font=ctk.CTkFont(weight="bold")).grid(
            row=row, column=0, columnspan=3, **pad
        )
        row += 1

        self._conf = self._adv_entry(parent, row, "Confidence:", "")
        row += 1
        self._prior_dilate = self._adv_entry(parent, row, "Green prior dilate (px):", "damaged leaf edges")
        row += 1

        reset_row = ctk.CTkFrame(parent, fg_color="transparent")
        reset_row.grid(row=row, column=0, columnspan=3, sticky="ew", padx=10, pady=(8, 10))
        ctk.CTkButton(
            reset_row,
            text="Reset Petri defaults",
            width=160,
            command=self._reset_petri_defaults,
        ).pack(side="left")

    def _adv_entry(
        self, parent: ctk.CTkFrame, row: int, label: str, hint: str
    ) -> ctk.CTkEntry:
        ctk.CTkLabel(parent, text=label).grid(row=row, column=0, padx=(10, 4), pady=3, sticky="w")
        entry = ctk.CTkEntry(parent, width=70)
        entry.grid(row=row, column=1, padx=4, pady=3, sticky="w")
        if hint:
            ctk.CTkLabel(parent, text=hint, text_color="gray").grid(
                row=row, column=2, padx=4, pady=3, sticky="w"
            )
        return entry

    def _toggle_advanced(self) -> None:
        if self._adv_visible:
            self._hide_advanced()
        else:
            self._show_advanced()
        self._state.segment_advanced_expanded = self._adv_visible
        self._on_change()

    def _show_advanced(self) -> None:
        self._adv_visible = True
        self._adv_toggle.configure(text="Advanced options  ▲")
        self._update_advanced_panels()

    def _hide_advanced(self) -> None:
        self._adv_visible = False
        self._adv_toggle.configure(text="Advanced options  ▼")
        self._update_advanced_panels()

    def _reset_petri_defaults(self) -> None:
        for key, value in FASTSAM_PETRI_DEFAULTS.items():
            if hasattr(self._state, key):
                setattr(self._state, key, value)
        self._apply_method_label(FASTSAM_PETRI_DEFAULTS["segmentation_method"])
        self.load_from_state()
        self._on_change()

    def _apply_method_label(self, method: str) -> None:
        self._segmentation_method.set(
            SEGMENT_METHOD_LABELS.get(str(method), SEGMENT_METHOD_LABELS["birefnet_mobilesam"])
        )

    def _is_birefnet_method(self) -> bool:
        label = self._segmentation_method.get().lower()
        return "birefnet" in label or "interactive" in label

    def _is_intact_method(self) -> bool:
        return "otsu" in self._segmentation_method.get().lower()

    def _is_automatic_method(self) -> bool:
        return "automatic" in self._segmentation_method.get().lower()

    def _is_interactive_method(self) -> bool:
        # Combobox only — avoids keeping the Interactive panel visible after
        # switching away while state still says interactive_mobilesam.
        return "interactive" in self._segmentation_method.get().lower()

    def _reset_birefnet_defaults(self) -> None:
        for key, value in BIREFNET_DEFAULTS.items():
            if hasattr(self._state, key):
                setattr(self._state, key, value)
        self._state.segmentation_method = "birefnet_mobilesam"
        self._apply_method_label("birefnet_mobilesam")
        self.load_from_state()
        self._on_change()

    def _update_advanced_panels(self) -> None:
        self._update_interactive_mode_panel()
        if self._is_intact_method() or self._is_interactive_method() or self._is_automatic_method():
            self._adv_toggle.configure(state="disabled")
            self._birefnet_frame.grid_remove()
            return
        self._adv_toggle.configure(state="normal")
        if not self._adv_visible:
            self._birefnet_frame.grid_remove()
            return
        if self._is_birefnet_method():
            self._birefnet_frame.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        else:
            self._birefnet_frame.grid_remove()

    def set_run_callback(self, cb) -> None:
        self._run_cb = cb

    def set_run_enabled(self, enabled: bool) -> None:
        self._run_button.configure(state="normal" if enabled else "disabled")

    def set_review_guard(self, allowed) -> None:
        self._review_allowed = allowed

    def _open_review(self, *, photo_name=None) -> None:
        if self._replacement_reviewer and self._replacement_reviewer.active:
            self._replacement_reviewer.window.lift()
            return
        if not self._review_allowed() or self._interactive_busy:
            messagebox.showinfo("Interactive Segmentation", "Wait for the current job to finish.",
                                parent=self.winfo_toplevel())
            return
        if self._review_launcher is None:
            from gui.project_review import ReviewLauncher

            self._review_launcher = ReviewLauncher(
                self.winfo_toplevel(), self._review_published, self._review_closed,
            )
        self._review_launcher.open_project(
            self._state.input_path(), self._state.output_path(), self._state.mobilesam_model,
            self._state.birefnet_known_diameter_mm, photo_name=photo_name,
            scale_defaults=self._mobile_scale_defaults,
        )

    def _mobile_scale_defaults(self, photo_name):
        out = self._state.output_path()
        override = photo_scale_override(out, Path(photo_name).stem) if out is not None else {}
        mode = self._state.batch_scale_mode()
        if mode == "none" or override.get("method") == "no_scale":
            choice = "leaf"
        elif override or mode == "blue":
            choice = "scale"
        elif mode == "mixed":
            meta = read_json(segmentation_dir(out) / "metadata" / f"{Path(photo_name).stem}.json") if out else {}
            choice = "scale" if (meta.get("circle") or {}).get("found") else ""
        else:
            choice = "leaf"
        diameter = positive_number(override.get("known_diameter_mm")) or self._state.birefnet_known_diameter_mm
        return choice, diameter

    def _review_published(self, has_scale=False) -> None:
        self.refresh_preview(show_results=True)
        viewer = self._review_launcher.review
        if viewer and viewer.single:
            self._carousel.select_path(viewer.session.final / viewer.session.output_names(viewer.photo)[0])
        self._on_change()

    def _review_closed(self) -> None:
        if self._carousel.current_source_key != "Input photos":
            self._carousel.enable_point_click_mode(False)
            return
        self._apply_interactive_ui()

    def close_review(self) -> bool:
        return all(launcher is None or launcher.close() for launcher in
                   (self._replacement_reviewer, self._review_launcher))

    def _on_method_change(self, _val=None) -> None:
        # Sync method first so UI helpers see the new selection
        self.sync_to_state()
        self._apply_multi_leaf_method_lock()
        self._update_advanced_panels()
        self._refresh_multi_leaf_badge()
        if self._is_interactive_method():
            mode = self._interactive_click_mode()
            self._state.interactive_click_mode = mode
            self._set_interactive_checkboxes(mode)
            self._on_change()
        self.refresh_preview()
        method = self._state.validate_segmentation_method()
        if method == "birefnet_mobilesam":
            # Defer so the main window paints before model warm-load contends for CPU/disk.
            self.after(400, self.preload_birefnet_models_async)
        elif method == "intact":
            from gui.interactive_sam_session import reset_session

            reset_session(release_models=True)

    def _refresh_multi_leaf_badge(self) -> None:
        if not hasattr(self, "_multi_leaf_badge"):
            return
        if self._state.multi_leaf_photos:
            self._multi_leaf_badge.pack(side="left", padx=(8, 0))
        else:
            self._multi_leaf_badge.pack_forget()

    def _apply_interactive_ui(self) -> None:
        """Show input photos + click banner when Interactive method is selected."""
        if self._pick_dot_stem is not None:
            return
        self._update_interactive_mode_panel()
        interactive = self._is_interactive_method()
        self._carousel.set_point_click_callback(
            self._on_interactive_point_click if interactive and self._is_multi_leaf_mode() else None
        )
        if interactive and not self._is_multi_leaf_mode():
            self._carousel.enable_point_click_mode(False)
            self._carousel.clear_preview_mask()
            self._set_click_tools_visible(False)
            self._mark_scale_btn.grid_remove()
            self._warn_banner.grid_remove()
            return
        if interactive:
            if self._review_launcher is not None and self._review_launcher.active:
                self._carousel.enable_point_click_mode(False)
                return
            self._was_interactive = True
            self._update_interactive_banner()
            from gui.interactive_sam_session import get_session

            self._carousel.enable_point_click_mode(
                get_session().mobilesam_ready and not self._interactive_busy
            )
            # Restore overlay for current image if already selected
            self._on_carousel_image_changed(self._carousel.current_path)
        else:
            if self._was_interactive:
                from gui.interactive_sam_session import get_session, reset_session

                # Methods A and D reuse the same in-GUI models — keep them warm.
                if self._state.validate_segmentation_method() in ("birefnet_mobilesam", "mobilesam_auto"):
                    get_session().clear_selections()
                else:
                    reset_session(release_models=True)
                self._was_interactive = False
            self._carousel.enable_point_click_mode(False)
            self._carousel.clear_preview_mask()
            self._carousel.clear_scale_circle()
            self._mark_scale_btn.grid_remove()
            self._set_click_tools_visible(False)
            if not self._low_confidence_stems:
                self._warn_banner.grid_remove()

    def _hide_interactive_banner(self) -> None:
        if self._is_interactive_method():
            self._warn_banner.grid_remove()
        else:
            self._warn_banner.grid_remove()

    def _set_entry(self, entry: ctk.CTkEntry, value: str) -> None:
        entry.delete(0, "end")
        entry.insert(0, value)

    def load_from_state(self) -> None:
        self._apply_method_label(self._state.validate_segmentation_method())
        self._refresh_multi_leaf_badge()

        self._set_entry(
            self._max_leaves,
            "" if self._state.fastsam_max_leaves is None else str(self._state.fastsam_max_leaves),
        )
        self._set_entry(self._min_overlap, str(self._state.fastsam_min_overlap))
        self._set_entry(self._dark_ratio, str(self._state.fastsam_dark_ratio_threshold))
        self._set_entry(self._dark_value, str(self._state.fastsam_dark_value_threshold))
        self._set_entry(self._crop_margin, str(self._state.fastsam_component_margin_px))
        self._set_entry(self._max_area, str(self._state.fastsam_max_area_ratio))
        self._set_entry(self._conf, str(self._state.fastsam_conf))
        self._set_entry(self._prior_dilate, str(self._state.fastsam_prior_dilate_px))

        for cb, val in (
            (self._stressed, self._state.stressed_leaves),
            (self._strict_crop, self._state.fastsam_strict_crop),
            (self._reject_dark, self._state.reject_dark_artifacts),
        ):
            if val:
                cb.select()
            else:
                cb.deselect()

        self._birefnet_mode.set(self._state.birefnet_hybrid_mode)
        self._set_entry(self._birefnet_agreement,
                        str(self._state.birefnet_agreement_threshold))
        self._state.apply_fixed_pipeline_resolution()

        mode = getattr(self._state, "interactive_click_mode", "")
        if mode == "leaf_only":
            self._set_interactive_checkboxes("leaf_only")
        elif mode == "leaf_scale":
            self._set_interactive_checkboxes("leaf_scale")
        else:
            self._cb_only_leaf.deselect()
            self._cb_leaf_scale.deselect()

        if self._state.segment_advanced_expanded:
            self._show_advanced()
        else:
            self._hide_advanced()

        self._on_method_change()
        self.refresh_preview()

    def refresh_preview(self, *, show_results: bool = False) -> None:
        interactive = self._is_interactive_method()
        if show_results:
            default_key = "Leaves (white_bg)"
        elif interactive:
            default_key = "Input photos"
        else:
            output = self._state.output_path()
            default_key = "Leaves (white_bg)" if output and segmentation_dir(output).exists() else "Input photos"
        self._carousel.set_sources(
            segment_sources(self._state, include_input=True),
            default_key=default_key,
        )
        self._update_low_confidence_banner()
        if show_results:
            self._show_post_run_results_ui()
        else:
            self._apply_interactive_ui()

    def _show_post_run_results_ui(self) -> None:
        """After Run: show Leaves (white_bg), drop SAM overlays, pause click mode."""
        self._carousel.clear_preview_mask()
        self._carousel.clear_scale_circle()
        self._carousel.enable_point_click_mode(False)
        if not self._is_interactive_method() or not self._is_multi_leaf_mode():
            self._apply_interactive_ui()
            return
        from gui.interactive_sam_session import get_session

        n = get_session().n_selected
        mode_note = (
            "Leaf + scale"
            if self._is_leaf_scale_mode()
            else "Only leaf"
        )
        self._warn_label.configure(
            text=(
                f"Done — viewing Leaves (white_bg).\n"
                f"{mode_note}  ·  selections kept: {n}  ·  Back to Input to add more"
            )
        )
        if self._is_leaf_scale_mode():
            self._mark_scale_btn.configure(
                text="Mark scale",
                command=self._on_mark_scale_circle,
                state="disabled",
            )
            self._mark_scale_btn.grid()
        else:
            self._mark_scale_btn.grid_remove()
        self._set_click_tools_visible(False)
        self._warn_btn.configure(
            text="Back to Input",
            state="normal",
            command=self._back_to_input_photos,
        )
        self._warn_banner.grid()

    def _back_to_input_photos(self) -> None:
        if not self._carousel.select_source("Input photos"):
            self.refresh_preview(show_results=False)

    def _on_carousel_source_changed(self, key: str) -> None:
        if not self._is_interactive_method():
            return
        if self._pick_dot_stem is not None:
            return
        if key == "Input photos":
            self._apply_interactive_ui()
        else:
            self._carousel.clear_preview_mask()
            self._carousel.clear_scale_circle()
            self._carousel.enable_point_click_mode(False)
            self._show_post_run_results_ui()

    def _update_low_confidence_banner(self) -> None:
        import json
        from gui.paths import segmentation_dir
        from gui.pipeline import has_circle_override

        self._low_confidence_stems = []
        out_root = self._state.output_path()
        if out_root is not None:
            meta_dir = segmentation_dir(out_root) / "metadata"
            if meta_dir.is_dir():
                for mf in sorted(meta_dir.glob("*.json")):
                    try:
                        meta = json.loads(mf.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    stem = meta.get("image_id", mf.stem)
                    if not self._state.reports_physical_area() or has_circle_override(out_root, stem):
                        continue
                    circle = meta.get("circle")
                    if circle is None:
                        # Backend does not look for the dot itself (whitebg/intact);
                        # scale comes from the separate scan, so nothing to flag.
                        continue
                    if not circle.get("found") or circle.get("low_confidence"):
                        self._low_confidence_stems.append(stem)

        if self._pick_dot_stem is not None:
            # Leave Mark-scale / Adjust-blue-dot messaging alone.
            return
        if self._is_interactive_method():
            # Interactive banner takes precedence.
            return

        notes = []
        if self._low_confidence_stems:
            n = len(self._low_confidence_stems)
            notes.append(f"Blue dot detection uncertain in {n} image(s) — scale may be wrong.")
        if not notes:
            self._warn_banner.grid_remove()
            return
        self._warn_label.configure(text=" ".join(notes))
        self._warn_btn.configure(text="Review", state="disabled")
        self._warn_banner.grid()

    def _photo_scale_context(self, path):
        output, input_dir = self._state.output_path(), self._state.input_path()
        if path is None or output is None or input_dir is None:
            return None, {}, {}
        stem = path.stem if path.parent == input_dir else canonical_leaf_id(path.stem.removesuffix("_mask"))
        meta = read_json(segmentation_dir(output) / "metadata" / f"{stem}.json")
        source_name = meta.get("source_image_name")
        source = path if path.parent == input_dir else (
            self._find_source_file(input_dir, Path(source_name).stem if source_name else stem)
        )
        if source is None and "_leaf_" in stem:
            source = self._find_source_file(input_dir, stem.rsplit("_leaf_", 1)[0])
        override = photo_scale_override(output, source.stem) if source else {}
        return source, meta, override

    def _refresh_photo_scale(self, path):
        source, meta, override = self._photo_scale_context(path)
        if not hasattr(self, "_photo_scale_status"):
            return source, meta, override
        record = _scale_for_crop(self._state, meta, override) if source else {}
        if source and not override and path != source and record.get("calibration_status") in {"review", "failed", "invalid", "not_detected"}:
            saved = read_json(scale_json_path(self._state.output_path())).get(path.name, {})
            if (isinstance(saved, dict) and saved.get("calibration_source") == "original_photo"
                    and saved.get("calibration_diameter_mm") == self._state.birefnet_known_diameter_mm):
                record = saved
        if source:
            scale_status = f"{source.name} · {calibration_label(record)}"
        else:
            scale_status = path.name if path else "Select a photo to review its scale."
        self._photo_scale_status.configure(text=scale_status)
        if self._state.batch_scale_mode() == "blue":
            self._correct_scale_btn.pack(side="left", padx=4, pady=4)
            self._correct_scale_btn.configure(state="normal" if source and not self._pick_dot_stem else "disabled")
        else:
            self._correct_scale_btn.pack_forget()
        return source, meta, override

    def _show_photo_circle(self, override, meta):
        if override.get("method") == "no_scale" or self._state.batch_scale_mode() == "none":
            return
        circle = override or meta.get("circle") or {}
        center = circle.get("center_px") or circle.get("center")
        diameter = positive_number(circle.get("diameter_px"))
        if center and diameter:
            basis = [1.0, 1.0] if override else meta.get("pre_ratio", [1.0, 1.0])
            if len(basis) >= 2 and basis[0] > 0 and basis[1] > 0:
                self._carousel.set_scale_circle(center[0] / basis[0], center[1] / basis[1], diameter / basis[0])

    def _on_adjust_blue_dot(self) -> None:
        if self._state.batch_scale_mode() != "blue":
            return
        current = self._carousel.current_path
        source_file, _, override = self._photo_scale_context(current)
        if source_file is None or not self._review_allowed() or self._pick_dot_stem:
            return
        value = simpledialog.askfloat(
            "Circle diameter", "Real diameter of the reference circle in millimeters",
            initialvalue=override.get("known_diameter_mm") or self._state.birefnet_known_diameter_mm,
            minvalue=0.001, parent=self.winfo_toplevel(),
        )
        if positive_number(value) is None:
            return
        self._pick_dot_diameter_mm = value
        self._pick_dot_return = current
        self._pick_dot_source_key = self._carousel.current_source_key
        stem = source_file.stem
        self._pick_dot_stem = stem
        self._pick_dot_interactive = False
        self._carousel.set_paths([source_file], empty_message="")
        self._carousel.enable_pick_dot_mode(True)
        self._mark_scale_btn.grid_remove()
        self._set_click_tools_visible(False)
        self._warn_label.configure(
            text=f"Click-drag on the blue/dark reference dot in '{stem}' (center to edge), then release."
        )
        self._warn_btn.configure(text="Cancel", command=self._on_cancel_pick_dot)
        self._warn_banner.grid()

    def _on_cancel_pick_dot(self) -> None:
        self._carousel.enable_pick_dot_mode(False)
        self._pick_dot_stem = None
        self._pick_dot_interactive = False
        self._scale_click_from_button = False
        self._mark_scale_btn.configure(text="Mark scale", command=self._on_mark_scale_circle)
        self._restore_scale_view()

    def _restore_scale_view(self):
        self.refresh_preview(show_results=self._pick_dot_source_key == "Leaves (white_bg)")
        self._carousel.select_source(self._pick_dot_source_key)
        if self._pick_dot_return is not None:
            self._carousel.select_path(self._pick_dot_return)

    def _on_pick_dot_picked(self, cx: float, cy: float, diameter_px: float) -> None:
        from gui.pipeline import save_circle_override

        stem = self._pick_dot_stem
        out_root = self._state.output_path()
        self._carousel.enable_pick_dot_mode(False)
        self._pick_dot_stem = None
        self._pick_dot_interactive = False
        self._scale_click_from_button = False
        self._mark_scale_btn.configure(text="Mark scale", command=self._on_mark_scale_circle)
        if stem is None or out_root is None:
            return

        if self._state.batch_scale_mode() != "blue" or positive_number(diameter_px) is None:
            self._restore_scale_view()
            return
        save_circle_override(out_root, stem, cx, cy, diameter_px, self._pick_dot_diameter_mm)
        self._restore_scale_view()
        messagebox.showinfo(
            "Blue dot updated",
            f"Circle saved for '{stem}' ({diameter_px:.1f} px). Run Analysis to update the measurement.",
        )

    def sync_to_state(self) -> None:
        sel_method = self._segmentation_method.get().lower()
        if "interactive" in sel_method:
            self._state.segmentation_method = "interactive_mobilesam"
        elif "automatic" in sel_method:
            self._state.segmentation_method = "mobilesam_auto"
        elif "birefnet" in sel_method:
            self._state.segmentation_method = "birefnet_mobilesam"
        elif "otsu" in sel_method:
            self._state.segmentation_method = "intact"
        else:
            self._state.segmentation_method = "birefnet_mobilesam"

        if self._state.segmentation_method == "interactive_mobilesam":
            if bool(self._cb_only_leaf.get()) and not bool(self._cb_leaf_scale.get()):
                mode = "leaf_only"
            elif bool(self._cb_leaf_scale.get()):
                mode = "leaf_scale"
            else:
                mode = self._interactive_click_mode()
            self._state.interactive_click_mode = mode

        ml = self._max_leaves.get().strip()
        self._state.fastsam_max_leaves = int(ml) if ml else None

        defaults = FASTSAM_PETRI_DEFAULTS
        self._state.stressed_leaves = bool(self._stressed.get())
        self._state.fastsam_strict_crop = bool(self._strict_crop.get())
        self._state.reject_dark_artifacts = bool(self._reject_dark.get())
        self._state.normalize_bg = True
        self._state.fastsam_min_overlap = self._parse_float(
            self._min_overlap, float(defaults["fastsam_min_overlap"])
        )
        self._state.fastsam_dark_ratio_threshold = self._parse_float(
            self._dark_ratio, float(defaults["fastsam_dark_ratio_threshold"])
        )
        self._state.fastsam_dark_value_threshold = self._parse_int(
            self._dark_value, int(defaults["fastsam_dark_value_threshold"])
        )
        self._state.fastsam_component_margin_px = self._parse_int(
            self._crop_margin, int(defaults["fastsam_component_margin_px"])
        )
        self._state.fastsam_max_area_ratio = self._parse_float(
            self._max_area, float(defaults["fastsam_max_area_ratio"])
        )
        self._state.fastsam_conf = self._parse_float(self._conf, float(defaults["fastsam_conf"]))
        self._state.fastsam_prior_dilate_px = self._parse_int(
            self._prior_dilate, int(defaults["fastsam_prior_dilate_px"])
        )

        bdefaults = BIREFNET_DEFAULTS
        self._state.birefnet_hybrid_mode = self._birefnet_mode.get()
        self._state.birefnet_agreement_threshold = self._parse_float(
            self._birefnet_agreement,
            float(bdefaults["birefnet_agreement_threshold"]),
        )
        self._state.apply_fixed_pipeline_resolution()

        self._state.segment_advanced_expanded = self._adv_visible
        self._on_change()

    @staticmethod
    def _parse_int(entry: ctk.CTkEntry, fallback: int) -> int:
        try:
            return int(entry.get().strip())
        except ValueError:
            return fallback

    @staticmethod
    def _parse_float(entry: ctk.CTkEntry, fallback: float) -> float:
        try:
            return float(entry.get().strip())
        except ValueError:
            return fallback

    def _validate(self) -> bool:
        self.sync_to_state()
        if not self._state.input_dir or not Path(self._state.input_dir).is_dir():
            messagebox.showerror(
                "Input folder not set",
                "No input folder is configured.\n\n"
                "Go to tab  1. Project  and select the folder containing your leaf photos.\n"
                "The output folder will be set automatically.",
            )
            return False
        if not self._state.output_dir:
            messagebox.showerror(
                "Output folder not set",
                "No output folder is configured.\n\n"
                "Go to tab  1. Project  and select the input folder first.",
            )
            return False
        return True

    def _on_run(self) -> None:
        if self._state.skip_segmentation:
            messagebox.showinfo(
                "Segmentation disabled",
                "Segmentation is disabled.\n\n"
                "Use the 'Skip segmentation' option on the Project tab, "
                "or uncheck it to run segmentation.",
            )
            return
        self.sync_to_state()
        if self._state.validate_segmentation_method() == "interactive_mobilesam":
            from gui.interactive_sam_session import get_session

            session = get_session()
            if not self._is_multi_leaf_mode():
                self._open_review()
                return
            if session.n_selected == 0:
                messagebox.showinfo("Multiple leaves", "Select each leaf in the input photo first.")
                return
            if self._state.output_path() is None:
                messagebox.showerror(
                    "Output folder not set", "Configure the output folder in tab 1 first."
                )
                return
            if not self._interactive_finalize_cb:
                return
            n = session.n_selected
            multi = self._is_multi_leaf_mode()
            mode = self._interactive_click_mode()
            if mode == "leaf_scale":
                if multi:
                    missing_scale = sum(
                        1
                        for stem in session.multi_leaves
                        if session.multi_leaves[stem]
                        and not session.photo_circles.get(stem, {}).get("found")
                    )
                else:
                    missing_scale = sum(
                        1
                        for sel in session.selections.values()
                        if sel.mask is not None
                        and sel.mask.size > 1
                        and int(sel.mask.sum()) > 0
                        and not sel.has_circle
                    )
                if missing_scale > 0:
                    if not messagebox.askyesno(
                        "Missing scale detection",
                        f"{missing_scale} photo(s) have leaf click(s) but no blue scale marked.\n\n"
                        "Use the Scale button and click the blue circle, or Continue anyway "
                        "(those photos will have no mm² calibration).",
                    ):
                        self._apply_interactive_ui()
                        return
                if multi:
                    confirm_msg = (
                        f"Run BiRefNet on {n} leaf selection(s)?\n\n"
                        "Mode: Multi-leaf + scale (interactive).\n"
                        "Models stay loaded in memory (loaded once)."
                    )
                else:
                    confirm_msg = (
                        f"Run BiRefNet on {n} selected photo(s)?\n\n"
                        "Mode: Leaf + scale.\n"
                        "Models stay loaded in memory (loaded once)."
                    )
            else:
                if multi:
                    confirm_msg = (
                        f"Run BiRefNet on {n} leaf selection(s)?\n\n"
                        "Mode: Multi-leaf, only leaf (no scale reference).\n"
                        "Models stay loaded in memory (loaded once)."
                    )
                else:
                    confirm_msg = (
                        f"Run BiRefNet on {n} selected photo(s)?\n\n"
                        "Mode: Only leaf (no scale reference).\n"
                        "Models stay loaded in memory (loaded once)."
                    )
            if not messagebox.askyesno("Finalize interactive selections", confirm_msg):
                return
            self._interactive_finalize_cb()
            return
        if not self._validate() or not self._run_cb:
            return
        self._run_cb()

    def build_pipeline_steps(self, log) -> list[tuple[str, Path, list[str]]]:
        steps: list[tuple[str, Path, list[str]]] = []
        method = self._state.validate_segmentation_method()
        if method == "intact":
            steps.append(
                (
                    "Intact Leaves Segmentation (segment_intact)",
                    script_path("segmentation/segment_intact.py"),
                    build_intact_args(self._state),
                )
            )
            self._prep = None
            self._needs_merge = False
            return steps

        if method == "hybrid":
            steps.append(
                (
                    "Hybrid Single Leaf Segmentation (Otsu + Canny)",
                    script_path("segmentation/segment_intact.py"),
                    build_hybrid_args(self._state),
                )
            )
            self._prep = None
            self._needs_merge = False
            return steps

        if method in ("birefnet_mobilesam", "interactive_mobilesam"):
            # Interactive batch path should not be reached; GUI blocks Run.
            # Kept here so full-pipeline callers that somehow set the method
            # still invoke the same BiRefNet script (without point priors).
            steps.append(
                (
                    "BiRefNet + MobileSAM Segmentation (high precision)",
                    script_path("segmentation/birefnet_mobilesam/run_pipeline.py"),
                    build_birefnet_args(self._state),
                )
            )
            self._prep = None
            self._needs_merge = False
            return steps

        # Unreachable with the current method combobox (v1.0).
        from tkinter import messagebox, simpledialog
        messagebox.showerror(
            "Unsupported method",
            f"Segmentation method '{method}' is not available in this version.\n"
            "Choose BiRefNet + MobileSAM, Intact Leaves, or Interactive segmentation.",
        )
        self._prep = None
        self._needs_merge = False
        return []

    def after_sequence(self, log) -> None:
        if getattr(self, "_needs_merge", False):
            after_fastsam_merge(self._state, log)
        self.refresh_preview()
