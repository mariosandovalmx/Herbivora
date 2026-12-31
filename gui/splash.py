"""Lightweight startup splash (logo + Loading...) on the main CTk root."""

from __future__ import annotations

import sys
import tkinter as tk
from dataclasses import dataclass
from typing import Optional


_BG = "#102722"
_ACCENT = "#82E8AD"
_WIDTH = 460
_HEIGHT = 340


def _screen_bounds(widget: tk.Misc) -> tuple[int, int, int, int]:
    """Use the work area of the monitor under the pointer on Windows."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MonitorInfo(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("monitor", wintypes.RECT),
                ("work", wintypes.RECT),
                ("flags", wintypes.DWORD),
            ]

        user32 = ctypes.WinDLL("user32")
        monitor_from_point = user32.MonitorFromPoint
        monitor_from_point.argtypes = (wintypes.POINT, wintypes.DWORD)
        monitor_from_point.restype = wintypes.HANDLE
        get_monitor_info = user32.GetMonitorInfoW
        get_monitor_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(MonitorInfo))
        get_monitor_info.restype = wintypes.BOOL
        point = wintypes.POINT(*widget.winfo_pointerxy())
        monitor = monitor_from_point(point, 2)  # MONITOR_DEFAULTTONEAREST
        info = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
        if monitor and get_monitor_info(monitor, ctypes.byref(info)):
            rect = info.work
            return rect.left, rect.top, rect.right, rect.bottom

    return 0, 0, widget.winfo_screenwidth(), widget.winfo_screenheight()


@dataclass
class SplashHandle:
    """Handle for a temporary splash Toplevel."""

    window: tk.Toplevel
    _photo: Optional[object] = None  # keep ImageTk ref alive

    def update(self) -> None:
        """Force a paint so the splash appears before heavy work."""
        try:
            self.window.update_idletasks()
            self.window.update()
        except tk.TclError:
            pass

    def close(self) -> None:
        try:
            self.window.destroy()
        except tk.TclError:
            pass


def show_splash_toplevel(master: tk.Misc) -> SplashHandle:
    """Splash as Toplevel on the existing CTk root (covers UI construction).

    Must not create a separate ``tk.Tk()`` root: destroying that root on Windows
    can post WM_QUIT and make ``mainloop()`` exit immediately after startup.
    """
    top = tk.Toplevel(master)
    top.withdraw()
    top.overrideredirect(True)
    try:
        top.attributes("-topmost", True)
    except tk.TclError:
        pass

    left, upper, right, lower = _screen_bounds(top)
    screen_width, screen_height = right - left, lower - upper
    dpi_scale = float(top.tk.call("tk", "scaling")) / (96 / 72)
    scale = min(max(1.0, dpi_scale), screen_width * 0.90 / _WIDTH, screen_height * 0.90 / _HEIGHT)

    def px(value: int) -> int:
        return max(1, round(value * scale))

    width, height = px(_WIDTH), px(_HEIGHT)
    x = left + (screen_width - width) // 2
    y = upper + (screen_height - height) // 2
    # A leading + keeps offsets absolute even for monitors left of the primary.
    top.geometry(f"{width}x{height}+{x}+{y}")
    top.configure(bg=_BG)
    tk.Frame(top, bg=_ACCENT, height=px(4)).pack(fill="x")
    body = tk.Frame(top, bg=_BG)
    body.pack(expand=True)
    photo = None
    try:
        from PIL import Image, ImageTk

        from gui.icons import png_path

        with Image.open(png_path()) as image:
            logo = image.convert("RGBA")
        logo.thumbnail((px(120), px(120)), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(logo, master=top)
        tk.Label(body, image=photo, bg=_BG).pack(pady=(0, px(10)))
    except (ImportError, OSError, tk.TclError):
        pass

    family = "Segoe UI" if sys.platform == "win32" else "TkDefaultFont"
    if family == "TkDefaultFont":
        family = str(top.tk.call("font", "actual", "TkDefaultFont", "-family"))
    tk.Label(
        body, text="Herbivora", font=(family, -px(44), "bold"),
        fg="#FFFFFF", bg=_BG,
    ).pack()
    tk.Label(
        body, text="Leaf damage analysis", font=(family, -px(18)),
        fg="#E3F2E9", bg=_BG,
    ).pack(pady=(px(2), 0))
    tk.Label(
        body, text="Starting Herbivora…", font=(family, -px(15), "bold"),
        fg=_ACCENT, bg=_BG,
    ).pack(pady=(px(20), 0))
    top.deiconify()

    handle = SplashHandle(window=top, _photo=photo)
    handle.update()
    return handle
