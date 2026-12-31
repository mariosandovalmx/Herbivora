# DEV-0005 — Startup screen

## Scope and criteria

The startup screen identifies Herbivora while the interface loads. It uses the existing product logo, a large wordmark and a high-contrast loading message. The base size is 460 × 340 pixels at 96 DPI. It adapts to display scaling and available space. Windows centers it in the work area of the monitor under the pointer. Other platforms use the screen dimensions reported by Tk.

## Checks and evidence

- Windows GUI check with the repository virtual environment. Constructed HerbivoraApp and checked that the startup screen was visible at 460 × 340, the logo loaded and the window center matched the monitor work area within two pixels. The startup window closed and the main window was visible.
- Relative luminance ratios against the green background were 15.73:1 for the title, 13.59:1 for the subtitle and 10.56:1 for the loading text.
- Python compilation and Git whitespace checks passed.

## Interpretation

The Windows startup flow passed on the tested display. macOS, Linux, additional monitors and other DPI configurations remain untested. [Implementation](../gui/splash.py)
