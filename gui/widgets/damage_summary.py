"""Read-only damage-type preview for the Analysis tab."""

from __future__ import annotations

import customtkinter as ctk
from damage_classes import ANALYSIS_COLORS, ANALYSIS_SCHEMA


_ROWS = (
    ("total", "Total herbivory"),
    ("margin", "Margin damage"),
    ("lamina", "Lamina damage"),
    ("necrotic", "Necrotic damage"),
)


_FIELDS = {
    "total": "herbivory",
    "margin": "marginal_damage",
    "lamina": "lamina_damage",
    "necrotic": "necrotic_damage",
}


class DamageSummaryPanel(ctk.CTkFrame):
    """Show classified damage and the separate herbivory total."""

    def __init__(self, master, **kwargs) -> None:
        super().__init__(master, corner_radius=10, border_width=1, **kwargs)
        self.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            self, text="Damage-type preview",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(5, 2))
        ctk.CTkLabel(self, text="Category", text_color="gray").grid(
            row=1, column=0, sticky="w", padx=10,
        )
        ctk.CTkLabel(self, text="%", text_color="gray").grid(row=1, column=1, sticky="e")
        ctk.CTkLabel(self, text="Pixels", text_color="gray").grid(
            row=1, column=2, sticky="e", padx=10,
        )
        self._values = {}
        for row, (key, label) in enumerate(_ROWS, start=2):
            category = ctk.CTkFrame(self, fg_color="transparent")
            category.grid(row=row, column=0, sticky="w", padx=10)
            text_font = ctk.CTkFont(weight="bold" if key == "total" else "normal")
            if key != "total":
                color = "#%02x%02x%02x" % ANALYSIS_COLORS[_FIELDS[key]]
                marker = ctk.CTkLabel(category, text="●", text_color=color, width=16)
                marker.pack(side="left", padx=(0, 4))
            ctk.CTkLabel(category, text=label, font=text_font).pack(side="left")
            pct = ctk.CTkLabel(self, text="—", font=text_font)
            px = ctk.CTkLabel(self, text="—", font=text_font)
            pct.grid(row=row, column=1, sticky="e", padx=(8, 0))
            px.grid(row=row, column=2, sticky="e", padx=10)
            self._values[key] = (pct, px)
        self._note = ctk.CTkLabel(
            self,
            wraplength=350,
            justify="left",
            anchor="w",
            text_color=("gray40", "gray70"),
            font=ctk.CTkFont(size=11),
        )
        self._note.grid(row=6, column=0, columnspan=3, sticky="ew", padx=10, pady=(3, 5))

        self.clear()

    def clear(self) -> None:
        self.set_metrics({})

    def set_metrics(self, metrics: dict) -> None:
        named = metrics.get("damage_schema") == ANALYSIS_SCHEMA
        note = (
            "Total herbivory includes margin and lamina damage only."
            if named else "Total herbivory includes margin and lamina damage. — means no value is available."
        )
        self._note.configure(text=note)
        for key, _label in _ROWS:
            prefix = _FIELDS[key] if named or key == "necrotic" else f"{key}_damage"
            pct_value = metrics.get(f"{prefix}_pct")
            px_value = metrics.get(f"{prefix}_px")
            pct_text = "—" if pct_value in (None, "") else f"{float(pct_value):.3f}"
            px_text = "—" if px_value in (None, "") else f"{int(px_value):,}"
            pct, px = self._values[key]
            pct.configure(text=pct_text)
            px.configure(text=px_text)
