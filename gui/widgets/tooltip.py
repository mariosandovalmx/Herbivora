"""Shared hover tooltip for groups of CustomTkinter buttons."""

from __future__ import annotations

import customtkinter as ctk


class HoverTooltip:
    """Single shared tooltip for a group of buttons (avoids orphan CTkToplevel windows)."""

    _SHOW_DELAY_MS = 350

    def __init__(self, host: ctk.CTkFrame, *, align_right: bool = False) -> None:
        self._host = host
        self._align_right = align_right
        self._win: ctk.CTkToplevel | None = None
        self._after_id: str | None = None
        self._pending_text = ""
        self._pending_widget: ctk.CTkButton | None = None

    def attach(self, widget: ctk.CTkButton, text: str) -> None:
        widget.bind("<Enter>", lambda _e, t=text, w=widget: self._schedule_show(w, t), add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<Button-1>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def hide_all(self) -> None:
        self._hide()

    def _schedule_show(self, widget: ctk.CTkButton, text: str) -> None:
        self._hide()
        self._pending_widget = widget
        self._pending_text = text
        self._after_id = widget.after(self._SHOW_DELAY_MS, self._show)

    def _show(self) -> None:
        self._after_id = None
        widget = self._pending_widget
        text = self._pending_text
        if widget is None or not text:
            return
        try:
            if not widget.winfo_exists():
                return
            x = widget.winfo_rootx() + 10
            y = widget.winfo_rooty() + widget.winfo_height() + 4
        except Exception:
            return
        self._hide()
        win = ctk.CTkToplevel(self._host)
        win.overrideredirect(True)
        win.transient(self._host.winfo_toplevel())
        win.attributes("-topmost", True)
        ctk.CTkLabel(
            win,
            text=text,
            fg_color=("gray95", "gray20"),
            corner_radius=6,
            wraplength=220,
            justify="left",
            padx=8,
            pady=4,
        ).pack()
        if self._align_right:
            win.update_idletasks()
            x = widget.winfo_rootx() + widget.winfo_width() - win.winfo_reqwidth()
        win.geometry(f"+{x}+{y}")
        self._win = win

    def _on_leave(self, _event=None) -> None:
        self._hide()

    def _hide(self, _event=None) -> None:
        if self._after_id is not None:
            try:
                self._host.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        win = self._win
        if win is not None:
            try:
                win.withdraw()
                win.destroy()
            except Exception:
                pass
            self._win = None
        self._pending_widget = None
        self._pending_text = ""
