"""Read-only damage-category table for the Analysis tab (copy, no edit)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import customtkinter as ctk

_CATEGORY_ORDER = ("total", "margin", "lamina", "necrotic")
_CATEGORY_LABELS = {
    "total": "Total damage",
    "margin": "Margin damage",
    "lamina": "Lamina damage",
    "necrotic": "Necrotic damage",
}
_DASH = "—"
_PCT_DECIMALS = 3
_CM2_DECIMALS = 4


def _fmt_pct(value) -> str:
    if value is None or value == "":
        return _DASH
    try:
        return f"{float(value):.{_PCT_DECIMALS}f}"
    except (TypeError, ValueError):
        return _DASH


def _fmt_cm2(value) -> str:
    if value is None or value == "":
        return _DASH
    try:
        return f"{float(value):.{_CM2_DECIMALS}f}"
    except (TypeError, ValueError):
        return _DASH


class DamageSummaryTable(ctk.CTkFrame):
    """Professional summary of Total / Margin / Lamina / Necrotic damage.

    Rows are selectable so values can be copied (Ctrl+C). Cells cannot be edited.
    The cm² column is shown only when a scale reference is in use.
    """

    def __init__(self, master, **kwargs) -> None:
        super().__init__(master, corner_radius=10, border_width=1, **kwargs)
        self.grid_columnconfigure(0, weight=1)
        self._include_cm2 = False
        self._metrics: dict | None = None
        self._status = ""

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="Damage summary",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self._copy_btn = ctk.CTkButton(
            header,
            text="Copy table",
            width=96,
            height=26,
            font=ctk.CTkFont(size=12),
            command=self.copy_table,
        )
        self._copy_btn.grid(row=0, column=1, sticky="e", padx=(8, 0))

        self._tree_host = tk.Frame(self, highlightthickness=0, bd=0)
        self._tree_host.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))
        self._tree_host.grid_columnconfigure(0, weight=1)

        self._tree = ttk.Treeview(
            self._tree_host,
            columns=("category", "pct", "cm2"),
            show="headings",
            selectmode="extended",
            height=4,
            style="HerbivoraDamage.Treeview",
        )
        self._tree.heading("category", text="Category", anchor="w", command=lambda: None)
        self._tree.heading("pct", text="%", anchor="e", command=lambda: None)
        self._tree.heading("cm2", text="cm\u00b2", anchor="e", command=lambda: None)
        self._tree.column("category", width=150, minwidth=120, stretch=True, anchor="w")
        self._tree.column("pct", width=88, minwidth=72, stretch=False, anchor="e")
        self._tree.column("cm2", width=96, minwidth=80, stretch=False, anchor="e")
        self._tree.grid(row=0, column=0, sticky="ew")
        self._tree.bind("<Control-c>", self._on_copy_event)
        self._tree.bind("<Control-C>", self._on_copy_event)
        self._tree.bind("<Button-1>", self._on_click, add="+")

        for key in _CATEGORY_ORDER:
            self._tree.insert(
                "",
                "end",
                iid=key,
                values=(_CATEGORY_LABELS[key], _DASH, _DASH),
                tags=("odd",) if key in ("margin", "necrotic") else ("even",),
            )
        self._tree.tag_configure("total", font=("Segoe UI", 10, "bold"))
        self._tree.item("total", tags=("total", "even"))

        self._hint = ctk.CTkLabel(
            self,
            text="Select rows and press Ctrl+C, or use Copy table. Values are not editable.",
            font=ctk.CTkFont(size=11),
            text_color=("gray45", "gray65"),
            anchor="w",
            justify="left",
            wraplength=360,
        )
        self._hint.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 4))

        self._status_label = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("gray40", "gray70"),
            anchor="w",
        )
        self._status_label.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 8))
        self._status_label.grid_remove()

        self._apply_tree_style()
        self._sync_columns()
        self.after_idle(self._apply_tree_style)

    def _apply_tree_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        dark = ctk.get_appearance_mode() == "Dark"
        if dark:
            bg, fg = "#2b2b2b", "#dce4ee"
            heading_bg, heading_fg = "#1f1f1f", "#f0f0f0"
            sel, stripe = "#1f6aa5", "#333333"
            border = "#3d3d3d"
        else:
            bg, fg = "#f7f8fa", "#1a1a1a"
            heading_bg, heading_fg = "#e6eaf0", "#111111"
            sel, stripe = "#3b8ed0", "#eef1f5"
            border = "#c5ccd6"
        style.configure(
            "HerbivoraDamage.Treeview",
            background=bg,
            foreground=fg,
            fieldbackground=bg,
            rowheight=26,
            font=("Segoe UI", 10),
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            relief="flat",
        )
        style.configure(
            "HerbivoraDamage.Treeview.Heading",
            background=heading_bg,
            foreground=heading_fg,
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            borderwidth=0,
            padding=(6, 6),
        )
        style.map(
            "HerbivoraDamage.Treeview",
            background=[("selected", sel)],
            foreground=[("selected", "#ffffff")],
        )
        style.map(
            "HerbivoraDamage.Treeview.Heading",
            background=[("active", heading_bg)],
            relief=[("active", "flat")],
        )
        self._tree.tag_configure("even", background=bg)
        self._tree.tag_configure("odd", background=stripe)
        self._tree.tag_configure("total", background=bg, font=("Segoe UI", 10, "bold"))
        self._tree_host.configure(bg=bg)
        self._tree.configure(style="HerbivoraDamage.Treeview")

    def _sync_columns(self) -> None:
        if self._include_cm2:
            self._tree.configure(displaycolumns=("category", "pct", "cm2"))
        else:
            self._tree.configure(displaycolumns=("category", "pct"))

    def _on_click(self, event) -> None:
        # Clicking a heading should not reorder rows (values stay in scientific order).
        if self._tree.identify_region(event.x, event.y) == "heading":
            return "break"

    def set_include_cm2(self, include: bool) -> None:
        include = bool(include)
        if include == self._include_cm2:
            self._render()
            return
        self._include_cm2 = include
        self._sync_columns()
        self._render()

    def set_status(self, text: str | None) -> None:
        self._status = (text or "").strip()
        if self._status:
            self._status_label.configure(text=self._status)
            self._status_label.grid()
        else:
            self._status_label.configure(text="")
            self._status_label.grid_remove()

    def set_metrics(self, metrics: dict | None) -> None:
        self._metrics = dict(metrics) if isinstance(metrics, dict) else None
        if self._metrics is not None:
            self.set_status(None)
        self._render()

    def clear(self) -> None:
        self._metrics = None
        self._render()

    def _row_values(self, key: str) -> tuple[str, str, str]:
        label = _CATEGORY_LABELS[key]
        if not self._metrics:
            return label, _DASH, _DASH
        pct = self._metrics.get(f"{key}_damage_pct")
        if self._include_cm2:
            cm2 = self._metrics.get(f"{key}_damage_cm2")
            if cm2 is None and self._metrics.get("scale_cm2_per_px"):
                try:
                    px = float(self._metrics.get(f"{key}_damage_px", 0) or 0)
                    cm2 = px * float(self._metrics["scale_cm2_per_px"])
                except (TypeError, ValueError):
                    cm2 = None
            return label, _fmt_pct(pct), _fmt_cm2(cm2)
        return label, _fmt_pct(pct), _DASH

    def _render(self) -> None:
        self._apply_tree_style()
        for key in _CATEGORY_ORDER:
            cat, pct, cm2 = self._row_values(key)
            self._tree.item(key, values=(cat, pct, cm2))

    def _visible_column_ids(self) -> tuple[str, ...]:
        if self._include_cm2:
            return ("category", "pct", "cm2")
        return ("category", "pct")

    def _tsv_from_items(self, item_ids: list[str]) -> str:
        cols = self._visible_column_ids()
        headers = {"category": "Category", "pct": "%", "cm2": "cm²"}
        lines = ["\t".join(headers[c] for c in cols)]
        for iid in item_ids:
            values = self._tree.item(iid, "values")
            mapping = {
                "category": values[0] if values else "",
                "pct": values[1] if len(values) > 1 else "",
                "cm2": values[2] if len(values) > 2 else "",
            }
            lines.append("\t".join(str(mapping[c]) for c in cols))
        return "\n".join(lines)

    def copy_table(self) -> None:
        text = self._tsv_from_items(list(_CATEGORY_ORDER))
        self._copy_text(text)
        self.set_status("Table copied.")
        self.after(1800, lambda: self.set_status(None) if self._status == "Table copied." else None)

    def _on_copy_event(self, _event=None) -> str:
        selected = list(self._tree.selection()) or list(_CATEGORY_ORDER)
        self._copy_text(self._tsv_from_items(selected))
        return "break"

    def _copy_text(self, text: str) -> None:
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.update_idletasks()
        except tk.TclError:
            pass
