"""Main Herbivora GUI Window."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
import sqlite3
from tkinter import font as tkfont, messagebox
from tkinter import ttk

import customtkinter as ctk

from gui.pipeline import (
    build_analyze_args,
    build_skip_segmentation_args,
    build_whitebg_args,
    needs_skip_segmentation_prep,
    run_scale_detection,
    script_path,
)
from gui.runner import JobResult, JobRunner, JobStatus
from gui.state import ProjectState, load_config, save_config
from gui.tabs.analyze_tab import AnalyzeTab
from gui.tabs.contour_tab import ContourTab
from gui.tabs.project_tab import ProjectTab
from gui.tabs.segment_tab import SegmentTab
from gui.widgets.log_panel import LogPanel
from gui.widgets.split_pane import MainSplitPane
from gui.widgets.tooltip import HoverTooltip


class HerbivoraApp(ctk.CTk):
    def __init__(self) -> None:
        # Theme must be set before the CTk window is constructed; otherwise the
        # root keeps the default palette and then visibly recolors (icon can drop).
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("green")

        # Scale controls with their text to keep labels inside their bounds.
        ctk.set_widget_scaling(1.25)
        super().__init__()
        for name in tkfont.names(self):
            font = tkfont.nametofont(name, root=self)
            size = int(font.cget("size"))
            if size:
                font.configure(size=round(size * 1.25))
        self.option_add("*Menu.font", "TkMenuFont")
        self.option_add("*TCombobox*Listbox.font", "TkTextFont")
        style = ttk.Style(self)
        row_height = tkfont.nametofont("TkDefaultFont", root=self).metrics("linespace")
        style.configure("Treeview", rowheight=row_height + 8)
        self.title("Herbivora — Leaf Damage Analysis")
        self.geometry("1320x820")
        self.minsize(1000, 700)

        from gui.icons import apply_window_icon, load_header_image
        from gui.splash import show_splash_toplevel

        # Splash as Toplevel on this same CTk root. Do NOT withdraw the root:
        # CustomTkinter sets _withdraw_called_before_window_exists and then
        # skips deiconify in mainloop(), so the GUI never appears.
        build_splash = show_splash_toplevel(self)
        try:
            apply_window_icon(self)

            self._state = load_config()
            self._log_queue = SimpleQueue()
            self._job_completions = SimpleQueue()
            self._runner = JobRunner(self._on_log, self._on_job_done)
            self._after_fastsam = False
            self._after_contour = False
            self._chain_contour = False
            self._chain_analyze = False
            self._skip_segmentation_prep = False
            self._active_job_panel: str | None = None

            self.grid_rowconfigure(1, weight=1)
            self.grid_columnconfigure(0, weight=1)

            top_bar = ctk.CTkFrame(self, fg_color="transparent")
            top_bar.grid(row=0, column=0, sticky="ew", padx=16, pady=(6, 0))

            self._main_split = MainSplitPane(self)
            self._main_split.grid(row=1, column=0, sticky="nsew")

            self._left_wrap = ctk.CTkFrame(self._main_split)
            self._left_wrap.grid_rowconfigure(0, weight=1)
            self._left_wrap.grid_columnconfigure(0, weight=1)

            header_img = load_header_image(32)
            if header_img is not None:
                self._header_icon_img = header_img  # keep reference
                ctk.CTkLabel(top_bar, text="", image=header_img, width=32).grid(
                    row=0, column=0, padx=(0, 8)
                )
            ctk.CTkLabel(
                top_bar,
                text="Herbivora",
                font=ctk.CTkFont(size=14, weight="bold"),
            ).grid(row=0, column=1)

            ctk.CTkButton(
                top_bar, text="Cite Herbivora", command=self._open_citation,
                width=115, height=26, fg_color="transparent", border_width=1,
            ).grid(row=0, column=2, padx=(8, 12))

            self._show_log_btn = ctk.CTkButton(
                top_bar,
                text="Show Log",
                width=130,
                height=26,
                command=self._toggle_log,
            )
            self._show_log_btn.grid(row=0, column=5, padx=6)

            self._tabs = ctk.CTkTabview(self._left_wrap)
            self._tabs.grid(row=0, column=0, sticky="nsew", padx=8, pady=(4, 8))
            self._batch_board = None
            self._restored_batch = None
            self._closing_after_job = False
            batch_tooltip = HoverTooltip(top_bar, align_right=True)
            reopen_batch_btn = ctk.CTkButton(
                top_bar, text="Reopen last batch", command=self._resume_last_batch, width=150,
            )
            reopen_batch_btn.grid(row=0, column=4, padx=6)
            batch_tooltip.attach(reopen_batch_btn, "Restores the last batch and opens its review. No processing starts.")
            review_batch_btn = ctk.CTkButton(
                top_bar, text="Review current batch", command=self._open_batch_board, width=170,
            )
            review_batch_btn.grid(row=0, column=3, padx=6)
            batch_tooltip.attach(review_batch_btn, "Shows progress for the current Project folders. No processing starts.")
            self._tabs.add("1. Project")
            self._tabs.add("2. Segmentation")
            self._tabs.add("3. Contour / ROI")
            self._tabs.add("4. Analysis")
            self._tabs.configure(command=self._on_tab_changed)

            self._project_tab = ProjectTab(
                self._tabs.tab("1. Project"), self._state, self._on_state_change,
                job_active=lambda: self._runner.is_running or self._active_job_panel is not None,
            )
            self._project_tab.pack(fill="both", expand=True)
            self._project_tab.set_skip_segmentation_callback(self._on_skip_segmentation_changed)

            self._segment_tab = SegmentTab(
                self._tabs.tab("2. Segmentation"), self._state, self._on_state_change
            )
            self._segment_tab.pack(fill="both", expand=True)
            self._segment_tab.set_review_guard(
                lambda: not self._runner.is_running and self._active_job_panel is None
            )
            self._segment_tab.set_run_callback(self._run_segmentation)
            self._segment_tab.set_reanalyze_callback(self._on_reanalyze)
            self._segment_tab.set_interactive_finalize_callback(self._run_interactive_finalize)
            self._is_reanalyze = False
            self._is_interactive_finalize = False

            self._contour_tab = ContourTab(
                self._tabs.tab("3. Contour / ROI"), self._state, self._on_state_change
            )
            self._contour_tab.pack(fill="both", expand=True)
            self._contour_tab.set_run_callback(self._run_contour)

            self._analyze_tab = AnalyzeTab(
                self._tabs.tab("4. Analysis"), self._state, self._on_state_change
            )
            self._analyze_tab.pack(fill="both", expand=True)
            self._analyze_tab.set_run_callback(self._run_analyze)

            self._segment_tab._carousel.set_stop_callback(self._runner.cancel)
            self._contour_tab._carousel.set_stop_callback(self._runner.cancel)
            self._analyze_tab._carousel.set_stop_callback(self._runner.cancel)

            self._main_split.set_tabs(self._left_wrap)

            self._log_panel = LogPanel(self._main_split)
            self._log_panel.set_cancel_callback(self._runner.cancel)
            self._log_panel.set_toggle_callback(self._toggle_log)
            self._main_split.set_log(self._log_panel)
            self._log_poll = self.after(40, self._drain_logs)

            self._load_all_tabs()
            self._update_tab_access()
            try:
                from torch_device import describe_runtime_device

                self._log_panel.append(describe_runtime_device())
            except Exception:
                pass
            self.protocol("WM_DELETE_WINDOW", self._on_close)
        finally:
            build_splash.close()

        self.lift()
        self.update_idletasks()
        # Let Tk deliver geometry changes through its normal Configure events.
        self.after(120, self._apply_window_zoom)

    def _open_citation(self) -> None:
        from gui.citation import installed_citation
        from gui.paths import bundle_root

        dialog = getattr(self, "_citation_dialog", None)
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            dialog.focus_set()
            return
        try:
            citation, bibtex = installed_citation(bundle_root())
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Cite Herbivora", f"Could not read citation information: {exc}", parent=self)
            return

        dialog = self._citation_dialog = ctk.CTkToplevel(self)
        dialog.title("Cite Herbivora")
        dialog.transient(self)
        dialog.resizable(False, False)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        ctk.CTkLabel(dialog, text="Recommended citation", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=14, pady=(12, 4),
        )
        preview = ctk.CTkTextbox(dialog, width=420, height=125, wrap="word")
        preview.pack(padx=14)
        preview.insert("1.0", citation)
        preview.configure(state="disabled")

        row = ctk.CTkFrame(dialog, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(8, 12))
        status = ctk.CTkLabel(row, text="")
        status.pack(side="left")

        def copy(text: str, message: str) -> None:
            self.clipboard_clear()
            self.clipboard_append(text)
            status.configure(text=message)

        ctk.CTkButton(row, text="Copy BibTeX", width=100, command=lambda: copy(bibtex, "BibTeX copied")).pack(
            side="right",
        )
        ctk.CTkButton(
            row, text="Copy citation", width=100, command=lambda: copy(citation, "Citation copied"),
        ).pack(side="right", padx=(0, 6))
        dialog.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() - dialog.winfo_reqwidth()) // 2
        y = self.winfo_rooty() + (self.winfo_height() - dialog.winfo_reqheight()) // 2
        dialog.geometry(f"+{x}+{y}")
        dialog.focus_set()

    def _batch_location(self):
        source, output = self._state.input_path(), self._state.output_path()
        if source is None or output is None or not source.is_dir():
            return None
        from gui.batch_journal import batch_database

        return source, output, batch_database(source, output)

    def _batch_args(self):
        location = self._batch_location()
        if location is None or self._state.multi_leaf_photos:
            return []
        source, _, journal = location
        return ["--batch-journal", str(journal), "--batch-source", str(source)]

    def _check_batch_names(self):
        from gui.batch_journal import flat_inventory

        source = self._state.input_path()
        conflicts = [path.name for path, reason in flat_inventory(source) if reason] if source else []
        if not conflicts:
            return True
        messagebox.showwarning("Conflicting output names",
                               f"{len(conflicts)} input photos would share output names. "
                               "Use unique names and check the Blocked filter in Batch review.")
        return False

    def _remember_batch(self):
        from gui.batch_journal import remember_batch

        try:
            remember_batch(self._state)
        except (OSError, sqlite3.Error) as exc:
            self._runner.log(f"Cannot save recent batch settings: {exc}")

    def _resume_last_batch(self):
        from gui.batch_journal import recent_batch

        location = recent_batch()
        if location is None:
            messagebox.showinfo("Resume batch", "No saved flat-folder batch is available.")
            return
        if self._restore_batch(*location):
            self._open_batch_board()

    def _restore_batch(self, source, output):
        from gui.batch_journal import saved_batch_settings

        if self._runner.is_running:
            messagebox.showinfo("Resume batch", "Wait for the current job to finish.")
            return False
        try:
            settings = saved_batch_settings(source, output)
        except (OSError, ValueError, sqlite3.Error) as exc:
            messagebox.showerror("Resume batch", str(exc))
            return False
        if not settings:
            messagebox.showinfo("Resume batch", "This folder has no saved batch settings.")
            return False
        for name, value in settings.items():
            setattr(self._state, name, value)
        self._restored_batch = (source, output)
        self._load_all_tabs(detect_models=False)
        self._update_tab_access()
        return True

    def _open_batch_board(self):
        self._project_tab.sync_to_state()
        location = self._batch_location()
        if location is None:
            messagebox.showinfo("Batch review", "Choose an input and output folder in Project.")
            return
        source, output, _ = location
        board = self._batch_board
        if board is not None and board.winfo_exists():
            if (board.source, board.output) == (source, output):
                board.lift()
                return
            board.destroy()
        from gui.widgets.batch_board import BatchBoard

        self._batch_board = BatchBoard(
            self, source, output,
            lambda: {"segment": "Segmentation", "contour": "Contour", "analyze": "Analysis",
                     "skip_prep": "Segmentation"}.get(self._active_job_panel),
            self._open_batch_photo, self._runner.cancel,
            restore=lambda: self._restore_batch(source, output),
            scale_state=lambda: replace(self._state) if (
                self._state.input_path(), self._state.output_path()
            ) == (source, output) else None,
        )

    def _open_batch_photo(self, stage, original, artifact, status):
        from gui.widgets.contour_editor import CONTOUR_EDIT_KEY

        if (self._state.input_path(), self._state.output_path()) != (
            self._batch_board.source, self._batch_board.output,
        ):
            messagebox.showinfo("Batch review", "Click Review current batch again for the current folder.")
            return
        if stage == "Segmentation" and (artifact is None or not artifact.is_file()):
            if status in {"Pending", "Review", "Failed", "Interrupted"}:
                self._batch_board.lower()
                self._segment_tab._open_review(photo_name=original.name)
                return
        tab_name, tab, source = {
            "Segmentation": ("2. Segmentation", self._segment_tab, "Leaves (white_bg)"),
            "Contour": ("3. Contour / ROI", self._contour_tab, CONTOUR_EDIT_KEY),
            "Analysis": ("4. Analysis", self._analyze_tab, "Analyzed Results"),
        }[stage]
        if artifact is None or not artifact.is_file():
            messagebox.showinfo("Batch review", f"No {stage.lower()} preview is available for {original.name}.")
            return
        self._tabs.set(tab_name)
        self._on_tab_changed()
        tab._carousel.select_source(source)
        if tab._carousel.select_path(artifact):
            self._batch_board.lower()

    def _apply_window_zoom(self) -> None:
        try:
            if self.state() != "withdrawn":
                self.state("zoomed")
        except Exception:
            pass

    def _toggle_log(self) -> None:
        visible = self._main_split.toggle_log()
        if visible:
            self._show_log_btn.grid_remove()
        else:
            self._show_log_btn.grid()
        self.update_idletasks()

    def _carousel_for_panel(self, panel: str):
        if panel in ("contour", "skip_prep"):
            return self._contour_tab._carousel
        if panel == "segment":
            return self._segment_tab._carousel
        if panel == "analyze":
            return self._analyze_tab._carousel
        return None

    def _skip_prep_image_count(self) -> int | None:
        out = self._state.output_path()
        if out is None:
            return None
        from gui.paths import count_white_bg_leaves

        n = count_white_bg_leaves(out)
        return n if n > 0 else None

    def _skip_prep_ui_start(self) -> None:
        self._project_tab.set_skip_prep_status("busy")
        self._contour_tab.set_contour_ready_hint(busy=True)
        self._set_status("Analyzing, please wait...", "#1f6aa5")

    def _skip_prep_ui_done(self) -> None:
        n = self._skip_prep_image_count()
        self._project_tab.set_skip_prep_status("done", image_count=n)
        hint = "Done — images and masks are ready. Click Run contour."
        if n:
            hint = f"Done — {n} images prepared. Click Run contour."
        self._contour_tab.set_contour_ready_hint(hint)
        self._set_status("Ready for Contour / ROI", "#2d6a4f")

    def _skip_prep_ui_fail(self, message: str = "Preparation failed") -> None:
        self._project_tab.set_skip_prep_status("failed")
        self._contour_tab.set_contour_ready_hint(
            "Preparation failed. Re-enable Skip segmentation on the Project tab to retry."
        )
        self._set_status(message, "#8B0000")

    def _halt_all_job_panels(self) -> None:
        """Force-stop progress animation on every tab carousel."""
        for car in (
            self._segment_tab._carousel,
            self._contour_tab._carousel,
            self._analyze_tab._carousel,
        ):
            try:
                car.job_status_hide()
            except Exception:
                pass
        self._active_job_panel = None

    def _job_panel_start(self, panel: str, message: str = "Analyzing...") -> None:
        # Stop any previous panel bar so it cannot keep animating after the job moves on.
        prev = self._active_job_panel
        if prev and prev != panel:
            prev_car = self._carousel_for_panel(prev)
            if prev_car is not None:
                prev_car.job_status_hide()
        self._active_job_panel = panel
        car = self._carousel_for_panel(panel)
        if car is not None:
            car.job_status_start(message)

    def _job_panel_complete(self, panel: str, message: str = "Completed") -> None:
        car = self._carousel_for_panel(panel)
        if car is not None:
            car.job_status_complete(message)
        # Halt stray bars on other tabs.
        for other in (
            self._segment_tab._carousel,
            self._contour_tab._carousel,
            self._analyze_tab._carousel,
        ):
            if other is car:
                continue
            try:
                other.job_status_hide()
            except Exception:
                pass
        if self._active_job_panel == panel:
            self._active_job_panel = None

    def _job_panel_fail(self, panel: str, message: str = "Error") -> None:
        car = self._carousel_for_panel(panel)
        if car is not None:
            car.job_status_fail(message)
        for other in (
            self._segment_tab._carousel,
            self._contour_tab._carousel,
            self._analyze_tab._carousel,
        ):
            if other is car:
                continue
            try:
                other.job_status_hide()
            except Exception:
                pass
        if self._active_job_panel == panel:
            self._active_job_panel = None

    def _load_all_tabs(self, *, detect_models=True) -> None:
        self._project_tab.load_from_state(detect_models=detect_models)
        self._segment_tab.load_from_state()
        self._contour_tab.load_from_state()
        self._analyze_tab.load_from_state()

    def _sync_all(self) -> None:
        self._project_tab.sync_to_state()
        self._segment_tab.sync_to_state()
        self._contour_tab.sync_to_state()
        self._analyze_tab.sync_to_state()
        save_config(self._state)

    def _on_state_change(self) -> None:
        save_config(self._state)
        self._project_tab.refresh_status()
        if hasattr(self, "_analyze_tab"):
            self._analyze_tab.refresh_measurement_mode()
        self._update_tab_access()
        if hasattr(self._segment_tab, "_refresh_multi_leaf_badge"):
            self._segment_tab._refresh_multi_leaf_badge()
        if hasattr(self._segment_tab, "_apply_multi_leaf_method_lock"):
            self._segment_tab._apply_multi_leaf_method_lock()

    def _on_skip_segmentation_changed(self, *, run_prep: bool = False) -> None:
        self._update_tab_access()
        if self._state.skip_segmentation:
            self._tabs.set("3. Contour / ROI")
            self._on_tab_changed()
            if run_prep:
                if not self._run_skip_segmentation_prep(
                    chain_contour=False, chain_analyze=False
                ):
                    self._project_tab.revert_skip_segmentation()
                    self._update_tab_access()
            else:
                self._project_tab.refresh_skip_prep_readiness()
                n = self._skip_prep_image_count()
                if n:
                    self._contour_tab.set_contour_ready_hint(
                        f"Done — {n} images prepared. Click Run contour."
                    )
        else:
            self._project_tab.set_skip_prep_status("idle")
            self._contour_tab.set_contour_ready_hint("")

    def _update_tab_access(self) -> None:
        # The Segmentation viewer remains available to review calibration.
        self._segment_tab.set_run_enabled(not self._state.skip_segmentation)

    def _on_tab_changed(self) -> None:
        tab_name = self._tabs.get()
        # Hide contour tooltips when leaving that tab (prevents ghost CTkToplevel on Windows).
        if tab_name != "3. Contour / ROI":
            try:
                self._contour_tab._shape_selector.hide_tooltips()
            except Exception:
                pass
        if tab_name == "1. Project":
            self._project_tab.load_from_state(
                detect_models=self._restored_batch != (self._state.input_path(), self._state.output_path())
            )
        elif tab_name == "2. Segmentation":
            self._segment_tab.load_from_state()
        elif tab_name == "3. Contour / ROI":
            self._contour_tab.load_from_state()
        elif tab_name == "4. Analysis":
            self._analyze_tab.load_from_state()
        # Each tab loads its own preview as part of load_from_state().

    def _refresh_carousel_for_tab(self, tab_name: str) -> None:
        if tab_name == "1. Project":
            self._project_tab.refresh_preview()
        elif tab_name == "2. Segmentation":
            self._segment_tab.refresh_preview()
        elif tab_name == "3. Contour / ROI":
            self._contour_tab.refresh_preview()
        elif tab_name == "4. Analysis":
            self._analyze_tab.refresh_preview()

    def _refresh_active_preview(self, *, segment_show_results: bool = False) -> None:
        tab_name = self._tabs.get()
        if tab_name == "2. Segmentation":
            self._segment_tab.refresh_preview(show_results=segment_show_results)
        else:
            self._refresh_carousel_for_tab(tab_name)

    def _on_log(self, line: str) -> None:
        self._log_queue.put(line)

    def _drain_logs(self) -> None:
        lines = []
        for _ in range(150):
            try:
                lines.append(self._log_queue.get_nowait())
            except Empty:
                break
        if lines:
            self._log_panel.append("\n".join(lines))
            status = None
            for line in lines:
                message = line.strip()
                if message in {
                    "Loading BiRefNet_lite...", "Loading MobileSAM...",
                    "Loading Contour U-Net...", "Loading Damage U-Net...",
                }:
                    status = message.removesuffix("...").replace("BiRefNet_lite", "BiRefNet Lite") + "…"
                elif message.startswith(("Model ready.", "MobileSAM loaded in ", "BiRefNet loaded in ")):
                    status = "Analyzing..."
            if status and self._active_job_panel:
                car = self._carousel_for_panel(self._active_job_panel)
                if car is not None:
                    car.job_status_start(status)
        self._log_poll = self.after(40, self._drain_logs)
        try:
            finish = self._job_completions.get_nowait()
        except Empty:
            return
        finish()

    def _set_status(self, text: str, color: str = "gray") -> None:
        self.after(0, lambda: self._log_panel.set_status(text, color))

    def _on_reanalyze(self, method, replacement, state) -> None:
        from gui.paths import SEGMENT_METHOD_LABELS, segmentation_dir
        from gui.pipeline import build_intact_args

        title = f"Re-analyze {replacement.source.name} with {SEGMENT_METHOD_LABELS[method]}"
        if method == "birefnet_mobilesam":
            self._run_birefnet_inprocess(
                input_override=replacement.input, output_override=segmentation_dir(replacement.staged_output),
                title=title, is_reanalyze=True,
            )
            return
        if method == "mobilesam_auto":
            self._run_birefnet_inprocess(
                input_override=replacement.input, output_override=segmentation_dir(replacement.staged_output),
                title=title, is_reanalyze=True, automatic=True,
            )
            return
        self._is_reanalyze = True
        self._is_interactive_finalize = False
        self._after_fastsam = False
        self._job_panel_start("segment")
        self._set_status("Re-analyzing...", "#1f6aa5")
        self._runner.run_script(script_path("segmentation/segment_intact.py"), build_intact_args(state), title=title)

    def _run_interactive_finalize(self) -> None:
        """Finalize all Interactive click selections in-process (models stay loaded)."""
        if self._runner.is_running:
            messagebox.showwarning("Busy", "Wait for the current job to finish.")
            return
        kwargs = self._segment_tab.collect_interactive_finalize_kwargs()
        if kwargs.get("output_dir") is None:
            return
        from gui.interactive_sam_session import get_session

        session = get_session()
        self._is_interactive_finalize = True
        self._is_reanalyze = False
        self._after_fastsam = False
        self._job_panel_start("segment")
        self._set_status("Interactive finalize (BiRefNet)...", "#1f6aa5")
        n = session.n_selected
        multi = bool(self._state.multi_leaf_photos)

        def work(log, should_cancel) -> None:
            out_dir = kwargs["output_dir"]
            log(f"Finalizing {n} interactive selection(s) with BiRefNet (models kept in RAM)...")
            if multi:
                ok, failed = session.finalize_multi_batch(
                    out_dir,
                    known_diameter_mm=kwargs["known_diameter_mm"],
                    hybrid_mode=kwargs["hybrid_mode"],
                    seg_resolution=kwargs["seg_resolution"],
                    output_size=kwargs["output_size"],
                    agreement_threshold=kwargs["agreement_threshold"],
                    remove_blue=kwargs["remove_blue"],
                    project_root=kwargs.get("project_root"),
                    log=log,
                    should_cancel=should_cancel,
                )
            else:
                ok, failed = session.finalize_batch(
                    out_dir,
                    known_diameter_mm=kwargs["known_diameter_mm"],
                    hybrid_mode=kwargs["hybrid_mode"],
                    seg_resolution=kwargs["seg_resolution"],
                    output_size=kwargs["output_size"],
                    agreement_threshold=kwargs["agreement_threshold"],
                    remove_blue=kwargs["remove_blue"],
                    project_root=kwargs.get("project_root"),
                    log=log,
                    should_cancel=should_cancel,
                )
            if failed and not ok:
                raise RuntimeError(f"All {failed} interactive finalizations failed.")

        leaf_word = "leaf" if multi else "photo"
        self._runner.run_callable(
            work,
            title=f"Interactive segmentation finalize ({n} {leaf_word}(s))",
        )

    def _run_birefnet_inprocess(
        self,
        *,
        input_override: Path | None = None,
        output_override: Path | None = None,
        title: str | None = None,
        is_reanalyze: bool = False,
        chain_contour: bool = False,
        chain_analyze: bool = False,
        automatic: bool = False,
    ) -> None:
        """Methods A and D (``automatic``) in the GUI process. Models stay warm.

        When Project → Multiple leaves per photo is on, routes to the multi-leaf
        connected-component pipeline (new package); otherwise the single-leaf path.
        """
        if self._runner.is_running:
            return
        multi = bool(self._state.multi_leaf_photos) and not is_reanalyze
        kwargs = self._segment_tab.collect_birefnet_batch_kwargs(input_override, multi=multi)
        if output_override is not None:
            kwargs["output_dir"] = output_override
        if kwargs.get("input_dir") is None or kwargs.get("output_dir") is None:
            messagebox.showerror(
                "Folders required",
                "Define input and output folders in the Project tab.",
            )
            return
        from gui.interactive_sam_session import get_session

        session = get_session()
        self._is_interactive_finalize = False
        self._is_reanalyze = is_reanalyze
        self._after_fastsam = False
        self._chain_contour = chain_contour
        self._chain_analyze = chain_analyze
        self._job_panel_start("segment")

        if multi:
            self._set_status("Running multi-leaf BiRefNet + MobileSAM...", "#1f6aa5")
            job_title = title or "Multi-leaf BiRefNet + MobileSAM (models kept warm)"
        elif automatic:
            self._set_status("Running MobileSAM automatic...", "#1f6aa5")
            job_title = title or "MobileSAM automatic segmentation"
        else:
            self._set_status("Running BiRefNet + MobileSAM (in-GUI)...", "#1f6aa5")
            job_title = title or "BiRefNet + MobileSAM Segmentation (models kept warm)"

        location = self._batch_location()
        journal = location[2] if location and not multi and not is_reanalyze and input_override is None else None
        if journal:
            self._remember_batch()

        def work(log, should_cancel) -> None:
            if multi or (journal is None and not is_reanalyze and not automatic):
                session.ensure_mobilesam(log=log, weights=kwargs.get("mobilesam_weights"))
                session.ensure_birefnet(log=log)
                session._ensure_path()
            if multi:
                from segmentation.birefnet_mobilesam_multi.run_multi_pipeline import (
                    run_folder_batch_multi,
                )

                ok, failed = run_folder_batch_multi(
                    kwargs["input_dir"],
                    kwargs["output_dir"],
                    birefnet=session._birefnet,
                    mobilesam=session.mobilesam,
                    known_diameter_mm=kwargs["known_diameter_mm"],
                    hybrid_mode=kwargs["hybrid_mode"],
                    seg_resolution=kwargs["seg_resolution"],
                    output_size=kwargs["output_size"],
                    agreement_threshold=kwargs["agreement_threshold"],
                    remove_blue=kwargs["remove_blue"],
                    mobilesam_weights=kwargs.get("mobilesam_weights"),
                    log=log,
                    should_cancel=should_cancel,
                )
            else:
                ok, failed = session.run_folder_batch(
                    kwargs["input_dir"],
                    kwargs["output_dir"],
                    known_diameter_mm=kwargs["known_diameter_mm"],
                    hybrid_mode=kwargs["hybrid_mode"],
                    seg_resolution=kwargs["seg_resolution"],
                    output_size=kwargs["output_size"],
                    agreement_threshold=kwargs["agreement_threshold"],
                    remove_blue=kwargs["remove_blue"],
                    mobilesam_weights=kwargs.get("mobilesam_weights"),
                    log=log,
                    should_cancel=should_cancel,
                    journal_path=journal,
                    automatic=automatic,
                )
            if failed and not ok:
                raise RuntimeError(
                    f"All {failed} {'MobileSAM automatic' if automatic else 'BiRefNet'} segmentations failed."
                    + (" (multi-leaf)" if multi else "")
                )

        self._runner.run_callable(work, title=job_title)

    def _on_job_done(self, result: JobResult) -> None:
        def finish() -> None:
            if self._closing_after_job:
                return
            if result.status == JobStatus.SUCCESS:
                self._log_panel.set_status("Ready", "#2d6a4f")
                if getattr(self, "_is_interactive_finalize", False):
                    self._is_interactive_finalize = False
                    self._job_panel_complete("segment")
                    self._on_state_change()
                    self._segment_tab.refresh_preview(show_results=True)
                    messagebox.showinfo(
                        "Interactive segmentation",
                        "BiRefNet finalize complete.\n"
                        "Showing Leaves (white_bg) in the Segmentation viewer.",
                    )
                    return
                if getattr(self, "_is_reanalyze", False):
                    self._is_reanalyze = False
                    try:
                        crop = self._segment_tab.finish_reanalysis()
                    except (OSError, ValueError) as exc:
                        self._job_panel_fail("segment", "Replacement failed")
                        messagebox.showerror("Re-analyze this photo", str(exc))
                    else:
                        self._runner.log(f"Replaced segmentation for {crop.name}.")
                        self._job_panel_complete("segment")
                    finally:
                        self._segment_tab.cleanup_reanalyze_temp()
                    return
                if self._after_fastsam:
                    self._after_fastsam = False
                    try:
                        self._segment_tab.after_sequence(self._runner.log)
                    except Exception as e:
                        messagebox.showerror("Error", f"After FastSAM: {e}")
                        self._job_panel_fail("segment", "Error")
                        self._clear_chain()
                        return
                    self._start_whitebg()
                    return
                if self._skip_segmentation_prep:
                    self._skip_segmentation_prep = False
                    self._job_panel_complete("skip_prep", message="Done")
                    self._skip_prep_ui_done()
                    self._on_state_change()
                    self._refresh_active_preview()
                    self._runner.log(
                        "Skip segmentation prep complete. Ready for Contour / ROI."
                    )
                    if self._chain_contour:
                        self._chain_contour = False
                        self._start_contour()
                    elif self._chain_analyze:
                        pass
                    return
                if self._after_contour:
                    self._after_contour = False
                    try:
                        if self._tabs.get() == "3. Contour / ROI":
                            self._contour_tab.post_success(self._runner.log)
                    except Exception as e:
                        self._runner.log(f"WARNING: contour viewer refresh failed: {e}")
                    finally:
                        # Always clear Analyzing… even if the viewer refresh fails
                        self._job_panel_complete("contour")
                    self._on_state_change()
                    if self._chain_analyze:
                        self._chain_analyze = False
                        self._start_analyze()
                    elif self._chain_contour:
                        pass
                    return
                # Stop the progress bar FIRST: carousel refresh can throw and
                # would otherwise leave the indeterminate animation running.
                panel_done = self._active_job_panel
                do_chain_contour = bool(self._chain_contour)
                do_chain_analyze = bool(self._chain_analyze)
                if do_chain_contour:
                    self._job_panel_complete("segment")
                    self._chain_contour = False
                elif do_chain_analyze:
                    self._job_panel_complete("segment")
                    self._chain_analyze = False
                else:
                    if panel_done:
                        self._job_panel_complete(panel_done)
                    else:
                        self._halt_all_job_panels()

                try:
                    out_root = self._state.output_path()
                    if out_root:
                        from gui.paths import work_dir
                        import shutil
                        temp_d = work_dir(out_root)
                        if temp_d.is_dir():
                            self._runner.log("Cleaning up temporary extraction files...")
                            shutil.rmtree(temp_d, ignore_errors=True)

                    self._on_state_change()
                    self._refresh_active_preview(segment_show_results=True)
                except Exception as e:
                    try:
                        self._runner.log(f"WARNING after job success UI refresh: {e}")
                    except Exception:
                        pass

                if do_chain_contour:
                    self._start_contour()
                elif do_chain_analyze:
                    self._start_analyze()
            elif result.status == JobStatus.CANCELLED:
                self._log_panel.set_status("Cancelled", "#b8860b")
                if getattr(self, "_is_interactive_finalize", False):
                    self._is_interactive_finalize = False
                    self._segment_tab.refresh_current_image()
                if getattr(self, "_is_reanalyze", False):
                    self._is_reanalyze = False
                    self._segment_tab.cleanup_reanalyze_temp()
                    self._segment_tab.refresh_current_image()
                if self._skip_segmentation_prep:
                    self._project_tab.revert_skip_segmentation()
                    self._contour_tab.set_contour_ready_hint("")
                    self._update_tab_access()
                if self._active_job_panel:
                    self._job_panel_fail(self._active_job_panel, "Cancelled")
                self._clear_chain()
            else:
                self._log_panel.set_status("Error", "#8B0000")
                if getattr(self, "_is_interactive_finalize", False):
                    self._is_interactive_finalize = False
                    self._segment_tab.refresh_current_image()
                if getattr(self, "_is_reanalyze", False):
                    self._is_reanalyze = False
                    self._segment_tab.cleanup_reanalyze_temp()
                    self._segment_tab.refresh_current_image()
                if self._skip_segmentation_prep:
                    self._project_tab.revert_skip_segmentation()
                    self._update_tab_access()
                if self._active_job_panel:
                    self._job_panel_fail(self._active_job_panel, "Error")
                self._clear_chain()
                messagebox.showerror(
                    "Process Error",
                    result.message or f"Exit code {result.returncode}",
                )

        self._job_completions.put(finish)

    def _clear_chain(self) -> None:
        self._after_fastsam = False
        self._after_contour = False
        self._chain_contour = False
        self._chain_analyze = False
        self._skip_segmentation_prep = False
        self._active_job_panel = None

    def _run_segmentation(self, *, chain_contour: bool = False, chain_analyze: bool = False) -> None:
        if self._runner.is_running:
            return
        self._sync_all()
        if self._state.skip_segmentation:
            messagebox.showinfo(
                "Segmentation disabled",
                "Segmentation is disabled.\n\n"
                "Use the 'Skip segmentation' option on the Project tab, "
                "or uncheck it to run the normal pipeline.",
            )
            return
        if not self._project_tab.validate_scale_settings() or not self._segment_tab._validate() or not self._check_batch_names():
            return
        method = self._state.validate_segmentation_method()
        if self._state.multi_leaf_photos:
            if method != "interactive_mobilesam":
                messagebox.showinfo(
                    "Multiple leaves per photo",
                    "Multi-leaf mode requires Interactive segmentation (method C).\n\n"
                    "Click each leaf on every photo, then run segmentation.",
                )
                self._state.segmentation_method = "interactive_mobilesam"
                self._segment_tab.load_from_state()
                return
            from gui.interactive_sam_session import get_session

            if get_session().n_selected == 0:
                messagebox.showinfo(
                    "No selections",
                    "Multi-leaf mode: click each separated leaf on every photo first, "
                    "then run segmentation.",
                )
                return
            self._run_interactive_finalize()
            return
        if method == "interactive_mobilesam":
            self._segment_tab._open_review()
            return
        if method in ("birefnet_mobilesam", "mobilesam_auto"):
            self._run_birefnet_inprocess(
                chain_contour=chain_contour,
                chain_analyze=chain_analyze,
                automatic=method == "mobilesam_auto",
            )
            return
        self._chain_contour = chain_contour
        self._chain_analyze = chain_analyze
        self._job_panel_start("segment")
        self._set_status("Running or resuming segmentation...", "#1f6aa5")
        steps = self._segment_tab.build_pipeline_steps(self._runner.log)
        if len(steps) >= 2:
            self._after_fastsam = True
            title, script, args = steps[0]
            self._runner.run_script(script, args, title=title)
        elif len(steps) == 1:
            self._after_fastsam = False
            title, script, args = steps[0]
            location = self._batch_location()
            if method == "intact" and location:
                self._remember_batch()
                args.extend(["--batch-journal", str(location[2])])
            self._runner.run_script(script, args, title=title)
        else:
            self._job_panel_fail("segment", "Nothing to run")
            self._runner.log("Nothing to run in segmentation.")

    def _start_whitebg(self) -> None:
        if self._runner.is_running:
            return
        self._set_status("Running whitebg...", "#1f6aa5")
        self._runner.run_script(
            script_path("segmentation/whitebg_masks.py"),
            build_whitebg_args(self._state),
            title="White background + masks (whitebg_masks)",
        )

    def _start_contour(self, filename: str | None = None) -> None:
        if self._runner.is_running or self._active_job_panel == "contour" or self._closing_after_job:
            return
        self._contour_tab.sync_to_state(notify=False)
        self._after_contour = True
        self._job_panel_start("contour", "Preparing contour runtime…")
        status_msg = f"Running contour on {filename}..." if filename else "Running contour..."
        self._set_status(status_msg, "#1f6aa5")
        title, script, args = self._contour_tab.build_steps(filename=filename)[0]
        batch_args = self._batch_args() if filename is None else []
        if batch_args:
            self._remember_batch()
        self._runner.run_script(script, args + batch_args + ["--publish"], title=title)

    def _start_analyze(self) -> None:
        if self._runner.is_running:
            return
        self._analyze_tab.sync_to_state()
        if not self._analyze_tab._validate():
            self._clear_chain()
            return
        # Snapshot the controls before handing filesystem and scale work to the job worker.
        state = replace(self._state)
        title = "Damage U-Net Analysis (analyze_leaves)"
        batch_args = self._batch_args()
        if batch_args:
            self._remember_batch()

        def prepare_args() -> list[str]:
            run_scale_detection(state, self._runner.log)
            return build_analyze_args(state) + batch_args

        self._job_panel_start("analyze")
        self._set_status("Preparing analysis...", "#1f6aa5")
        self._runner.run_script(script_path("analyze_leaves.py"), [], title=title, prepare_args=prepare_args)

    def _run_contour(self, filename: str | None = None) -> None:
        if self._runner.is_running or self._active_job_panel == "contour" or self._closing_after_job:
            return
        self._project_tab.sync_to_state(notify=False)
        self._contour_tab.sync_to_state(notify=False)
        save_config(self._state)
        if not self._contour_tab._validate() or not self._check_batch_names():
            return
        self._chain_contour = False
        self._chain_analyze = False
        self._start_contour(filename=filename)

    def _run_analyze(self) -> None:
        if self._runner.is_running:
            return
        self._sync_all()
        if not self._project_tab.validate_scale_settings() or not self._analyze_tab._validate() or not self._check_batch_names():
            return
        self._chain_contour = False
        self._chain_analyze = False
        self._start_analyze()

    def _run_skip_segmentation_prep(
        self, *, chain_contour: bool = False, chain_analyze: bool = False
    ) -> bool:
        if self._runner.is_running:
            messagebox.showwarning("Busy", "Wait for the current job to finish.")
            return False
        self._sync_all()
        if not self._project_tab.validate_for_pipeline():
            return False
        args = build_skip_segmentation_args(self._state)
        if not args:
            messagebox.showerror("Error", "Could not build skip-segmentation arguments.")
            return False
        self._chain_contour = chain_contour
        self._chain_analyze = chain_analyze
        self._skip_segmentation_prep = True
        self._skip_prep_ui_start()
        self._job_panel_start("skip_prep", message="Analyzing, please wait...")
        out_size = self._state.segmentation_output_size() or 1024
        self._runner.run_script(
            script_path("segmentation/whitebg_masks.py"),
            args,
            title=f"Skip segmentation prep (whitebg_masks {out_size}×{out_size})",
        )
        return True

    def destroy(self) -> None:
        log_poll = getattr(self, "_log_poll", None)
        if log_poll is not None:
            self.after_cancel(log_poll)
            self._log_poll = None
        super().destroy()

    def _on_close(self) -> None:
        if self._closing_after_job:
            return
        if not self._segment_tab.close_review():
            return
        if self._runner.is_running:
            if not messagebox.askyesno("Exit", "A process is running. Exit anyway?"):
                return
            self._closing_after_job = True
            self._runner.cancel()
        self._finish_close()

    def _finish_close(self) -> None:
        if self._runner.is_running:
            self.after(40, self._finish_close)
            return
        try:
            self._contour_tab._shape_selector.hide_tooltips()
        except Exception:
            pass
        try:
            self._sync_all()
        except Exception:
            pass
        # quit() ends mainloop; destroy() alone often leaves a frozen desktop on
        # Windows when torch / worker threads are still shutting down.
        try:
            self.quit()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

