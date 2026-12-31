# Changelog

All notable changes to Herbivora are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Segmentation offers **D. MobileSAM automatic** for one leaf per photo without clicks. It keeps small holes open and flags uncertain photos for review. BiRefNet runs only when a photo needs a second check. Method A remains the default.

- The segmentation method menus, including **Re-analyze this photo**, group the methods under **Auto** (A, B, D) and **Manual** (C).

- In the interactive review, **Enter** accepts the mask and moves to the next photo. The buttons remain.

- Sample photos now live in `sample_runs/`, replacing the `test_imgs - *` folders.

- Added **Cite Herbivora** to the toolbar with plain-text and BibTeX copying for the installed version.

- Project now offers No scale, Blue circle / scale and Mixed batch samples.
  Each selection sets the scale mode, restores working photos and keeps results
  in a separate folder. Release packages use the same list of 23 original files.

- Project supports flat image folders and records progress per photo so a batch can resume without reprocessing completed stages.
- Project offers No Scale, Blue Circle / Scale and Mixed Batch. Analysis and CSV report calibration status. Herbivory percentages are available without calibration, and physical areas require valid calibration.
- Interactive MobileSAM review supports Only leaf and Leaf + Scale, zoom, draft recovery and a batch circle diameter.

### Changed

- Segmentation keeps the photo name in the lower scale bar, moves the photo counter above the image, and reports segmentation review flags in batch review.
- Startup says Starting Herbivora. Analysis, Contour and AI segmentation report model loading when it happens.

- Renamed the batch toolbar buttons to **Review current batch** and **Reopen last batch**. The first opens the current project's progress panel, and the second restores the last saved batch and opens its panel. Neither starts processing automatically.

- Enlarged the startup screen and centered it on the active monitor on Windows. The screen uses the Herbivora logo, a larger wordmark and high-contrast loading text.

- Analysis uses a color-vision-friendly overlay palette and colored circles in the damage preview.
- The Analysis viewer includes the saved Contour / ROI overlay and the segmented leaf on a white background. The measurement export groups readable columns by damage type and uses the Project scale settings for percentages and calibrated areas.
- Analysis shows the herbivory percentage in the damage table and removes the duplicate percentage above it.

- Analysis uses a more compact layout and keeps all four damage preview rows visible, with overlay color markers and a bold herbivory total.

- Interactive segmentation uses the Project input folder directly. The Choose photos and Use folder buttons were removed.

- Interactive segmentation opens when Run segmentation is pressed. The maximized review window closes after completion and returns the results to the carousel.
- Re-analyze this photo opens a method chooser for the selected image. Successful replacement updates its segmented image and mask.
- Correct scale is available in Segmentation for Blue Circle / Scale projects and supports drawing the circle manually. The other per-photo scale buttons and the standalone LeafSnap session button were removed from the normal workflow.
- On compatible checkpoints, Analysis and CSV report necrotic damage separately. Legacy Rust labels map to necrotic damage. Herbivory includes marginal and lamina damage only.
- Increased GUI typography and control scaling by 25%. The Use sample images dropdown entries use an explicit 18-point font.
- Contour / ROI streams progress during execution and reduces repeated full-resolution refinement work. Preview and carousel updates reduce unnecessary image loading.
- Release builders use an explicit list of 23 sample photos and exclude generated sample results, sample_runs and the legacy sample folder. The macOS upgrade preserves existing sample runs.

### Fixed
- Batch review separates enclosed-gap advisories from failed segmentation outputs and explains when Analysis is stale because the contour mask changed.
- The global toolbar keeps its position across tabs and when the log panel opens or closes.
- Analysis keeps the selected leaf's saved measurements visible when switching to Contour / ROI or the segmented leaf view.
- Fixed an Analysis preview initialization error that prevented the main window from opening.

- Automatic segmentation can recover enclosed leaf tissue in conservative cases where the result would otherwise discard discolored tissue and show white patches. Ambiguous areas still require review.
- Single-photo replacement validates the new mask before substituting outputs, including when switching to Otsu + LAB.
- GPU inference now stays available after install. The previous CUDA 12.4 wheels were older than the torchvision build required by `requirements.txt`, so pip replaced them with CPU PyTorch. The installer now picks a CUDA wheel that matches the NVIDIA driver and restores that build after the other packages.
- Contour / ROI in the GUI no longer forces CPU. Segmentation, contour, and analysis use CUDA or Apple Metal automatically when the installed PyTorch build can see the GPU.
- Launching Herbivora repairs a CPU-only environment when an NVIDIA GPU is present, so existing installs and GitHub downloads can start using the GPU without a manual reinstall.
- White-background segmentation (`segmentation/segment_intact.py`) no longer keeps only the petiole on dry or brown leaves. Components were ranked by area × greenness, so a lamina with negative greenness lost to the petiole. The largest component is now kept, plus any component at least 2 % of its area; the saturation filter for cast shadows and the blue scale-dot exclusion are unchanged. A detached piece under 2 %, such as a small separated petiole, is left out of the mask. Covered by `tests/test_segment_intact.py`.

## [1.4.5] — 2026-12-09

### Added
- The Analysis view separates margin loss (orange) from enclosed lamina loss (blue). Necrosis is not estimated.
- Flavia curation records the historical 84-leaf tissue exclusion and two additional full-resolution failures (`2284`, `2543`), staging 1,821 leaves instead of an undocumented 1,823 or the raw 1,907.
- Opt-in six-class Analysis retraining schema `analysis-v6` (background, marginal damage, lamina damage, necrotic damage, frass/dirt, and undamaged leaf) under `analysis_model_retraining/`. The published four-class checkpoint and the default measurements are unchanged, and fitting stays blocked until the human annotation gate is complete.
- Headless runs with `herbivora_batch.py`. Each output folder records source, weight, and stage hashes in `run_manifest.json`.
- Opt-in damage schema `damage-v2` (chewing tissue loss, frass, undamaged tissue, mine, necrosis, and tear), trained with `train_damage.py`. Legacy measurements remain the default until a damage-v2 checkpoint is used.
- Hybrid segmentation can fuse BiRefNet and MobileSAM from leaf color and model agreement, and it flags pixels that fail those checks for review.
- Optional spatial exports place the visible mask and the projected contour and damage masks back on the original image.
- `validation/` scores exported predictions against independent reference masks. It does not run Herbivora and it does not infer ground truth from the predictions.
- A contour training manifest can be audited before fine-tuning, and a headless run can align an intact reference leaf from two landmarks and exclude marked natural openings.

### Changed
- Margin and lamina estimates no longer classify every damage component that touches the green rim as marginal loss. Marginal loss is damage connected to missing tissue that opens through the reconstructed contour; lamina loss is damage in an enclosed hole, including gray paper holes. `damage_px` and `damage_pct` are unchanged. Damage on tissue that remains present stays red and in the total only.
- The Contour tab now offers only Auto or a selected leaf type. The legacy Auto checkbox and the reference/openings buttons are no longer shown.
- Auto contour selection now falls back to the Entire/smooth specialist and marks the leaf for review when the initially selected candidate infers more area than the visible tissue or has low agreement on added tissue. Contour metadata records the initial candidate, final candidate, decision reason, candidate metrics, and operational thresholds. These thresholds were not tuned on the bundled test images.

## [1.4.4] — 2026-09-29

### Changed
- Interactive segmentation: each click selects only the object under the cursor, so touching leaves on the same photo (e.g. a petri dish) are no longer merged into one mask.
- Interactive segmentation: **Leaf** / **Scale** tool buttons next to Clear selections choose what the next click marks, instead of relying on click order.
- Multi-leaf photos: leaves already marked are sent to MobileSAM as background points, and the blue scale circle is applied to every leaf of the photo.
- Hybrid damage-region selection uses the same single-object MobileSAM mode.

### Packaging
- Windows `Herbivora-Setup-vX.Y.Z.exe` and a Linux source tarball (`Herbivora-vX.Y.Z-source-linux.tar.gz`) are now built by GitHub Actions and attached to every Release, together with the macOS DMG and `SHA256SUMS`.
- `install.sh`, `herbivora.sh`, and `Install_Herbivora.command` are executable after extracting the source.
- Maintainers publish with `packaging/release.ps1`.

## [1.4.3] — 2026-09-22

### Added
- Project tab button **Use sample images**: selects the bundled `test_imgs` photos so a new user can try Herbivora without choosing their own folder.

## [1.4.2] — 2026-09-22

### Changed
- Entire / smooth contour specialist (`best_unet_shape_smooth.pth`) fine-tuned on combined large C-shaped margin bites and small edge nicks; Hugging Face file of the same name updated.

## [1.4.0] — 2026-08-26

### Added
- **Herbivora rebrand** (formerly HerbivoR): GUI, installers, docs, GitHub, and Hugging Face.
- Contour tab **leaf-type selector** (Auto, Smooth, Serrated, Lobed, Compound) with per-morphology U-Net specialists.
- Hugging Face repo [`mariosandovalmx/Herbivora`](https://huggingface.co/mariosandovalmx/Herbivora): `best_unet_shape_{smooth,serrated,lobed,compound}.pth` plus default contour and damage weights.
- Analysis: **superficial scraped-tissue** detection (always on), improved **frass** handling in damage zones, semi-transparent damage overlay.
- GUI: collapsible **Advanced options** on the Analysis tab.

### Changed
- `download_models.py` fetches all contour specialist checkpoints from the Hub.
- Session checkboxes always start **unchecked** on each GUI launch (not restored from config).
- Deferred window maximize and tab layout refresh to fix clipped tab bar on startup.
- Shared Contour tooltips to prevent ghost pop-up text on Windows.

### Fixed
- Contour hover tooltips leaving persistent on-screen text.
- Intermittent mis-render of the Project / Segmentation / Contour / Analysis tab bar at startup.
- Windows 11 BiRefNet load failing with WinError 448 (“untrusted mount point”) when
  Hugging Face cache used symlinks under AppData; Hub cache now copies files on Windows.

## [1.3.13] — 2026-08-05

### Added
- Startup splash (logo + Loading…) while the GUI builds.
- **Multiple leaves per photo** (Project tab): BiRefNet + MobileSAM multi-leaf
  pipeline writes `{photo}_leaf_N` files for Contour/Analysis.
- GUI opens maximized on launch.

### Changed
- Defer heavy `analyze_leaves` / torch import until damage editing is used, so
  the GUI starts faster.
- Soften default white-hole / edge filters that were over-aggressive on real
  holes and notches.

## [1.3.12] — 2026-08-05

### Added
- macOS: the DMG now ships `Herbivora.app` with an `Applications` shortcut, so
  installation is a drag and a double-click. No Terminal, no `.command` file.
- The installer window title and heading now show the version being installed,
  and the install log records it as its first line.

## [1.3.11] — 2026-07-29

### Fixed
- BiRefNet_lite load no longer fails with `Unrecognized model … Should have a
  model_type key in its config.json` when a partial Hugging Face cache is present.
  The loader now validates/repairs `auto_map` + remote-code files and retries from
  the Hub when needed.

## [1.3.10] — 2026-07-29

### Added
- Installers now present the **full license agreement**: PolyForm Noncommercial
  terms (`LICENSE`), required attribution (`CITATION.cff` notices), and
  `THIRD_PARTY_NOTICES.md` (MobileSAM, BiRefNet, other dependencies).
- Windows Setup: copyright metadata, expanded Info Before/After pages, and a
  combined `installer_license.txt` acceptance page.
- Bootstrap GUI / console: explicit license acceptance before install (macOS DMG
  and repair installs). DMG also ships `LICENSE AGREEMENT.txt` in Finder.

## [1.3.9] — 2026-07-28

### Fixed
- Windows launchers no longer leave a black console (`cmd`) window open: shortcuts and
  Setup start `pythonw.exe -m gui.main`, and `Herbivora.bat` detaches the GUI then exits.
  Crashes are still written to `gui_error.log`.

## [1.3.8] — 2026-07-28

### Changed
- Windows Setup always runs dependency install automatically (no “Run Install_Herbivora.bat”
  checkbox). The Finished page shows a single optional **Launch Herbivora** checkbox.

## [1.3.7] — 2026-07-28

### Fixed
- Windows Setup now **waits** for dependency install to finish before you can launch
  the app (avoids “`.venv` does not exist” right after Setup).
- Private Python install uses a **portable CPython** (Astral python-build-standalone
  with Tcl/Tk) instead of the silent python.org EXE, which often reported success
  without creating `python.exe` on some PCs.
- Double-clicking `Herbivora.bat` / the shortcut auto-runs setup when `.venv` is missing
  (`Install_Herbivora.bat /auto`) so users do not need manual repair steps.

## [1.3.6] — 2026-07-28

### Fixed
- Windows GUI no longer fails with `_tkinter.TclError: Can't find a usable init.tcl`
  when the system Python install is missing or misconfigured Tcl/Tk. The installer
  now prefers a private per-user CPython with `Include_tcltk=1`, verifies tkinter
  before creating `.venv`, and the app sets `TCL_LIBRARY`/`TK_LIBRARY` when needed.
- CustomTkinter theme is applied before the main window is created so the green
  System theme and leaf icon are stable at startup (no mid-launch recolor).

## [1.3.5] — 2026-07-28

### Fixed
- Contour (UNET Shape) no longer crashes on serrated/lobed leaves when OpenCV
  returns `convexityDefects` as shape `(N, 4)` instead of `(N, 1, 4)`
  (`cannot unpack non-iterable numpy.int32 object`). All images in a batch
  complete instead of silently dropping failures.

## [1.3.4] — 2026-07-28

### Fixed
- Contour tab no longer shows live segmentation mask outlines after Run
  segmentation. **Overlay contour** only lists real `leaf_roi_preview/overlays`
  from **Run contour**, so Segmentation and Contour stay independent.

## [1.3.3] — 2026-07-28

### Fixed
- Windows Setup: Start Menu shortcut no longer uses `/` in the name (caused
  `IPersistFile::Save failed; 0x80070003` — Windows treated `/` as a path separator).

## [1.3.2] — 2026-07-28

### Changed
- Herbivora-trained Hub weights (`best_unet_shape.pth`, `best_model.pth`) relicensed
  to **PolyForm Noncommercial 1.0.0** (aligned with the application). Model card and
  docs updated; MobileSAM / BiRefNet remain under their own licenses.

## [1.3.1] — 2026-07-28

### Changed
- Relicensed from MIT to **PolyForm Noncommercial License 1.0.0**: free for
  noncommercial research and education; commercial use requires prior written
  permission; attribution required (see `LICENSE`, `CITATION.cff`).
- Installer welcome text and README updated to reflect the new terms.

## [1.3.0] — 2026-07-28

### Added
- One-click bootstrap installer: `Install_Herbivora.bat` (Windows) and `Install_Herbivora.command` (macOS/Linux).
- `packaging/bootstrap_install.py` — auto-detects NVIDIA GPU, installs private Python on Windows when needed, creates `.venv`, installs PyTorch + deps, downloads models, creates shortcuts.
- Maintainer builders: `packaging/build_windows_setup.bat` (Inno Setup → `Herbivora-Setup-*.exe`) and `packaging/build_macos_dmg.sh` (→ `Herbivora-*.dmg`).
- End-user documentation: `USER_GUIDE.md` (step-by-step for Windows, macOS, Linux).

### Changed
- README / INSTALL emphasize one-click install; legacy `Install_CPU.bat` / `Install_CUDA.bat` / `install.sh` remain as advanced options.

## [1.2.0] — 2026-07-28

### Added
- App branding: leaf icon for the GUI window, header, Windows shortcut (`.lnk`), and optional macOS `Herbivora.app`.
- `assets/` icon set (`herbivor.ico`, `herbivor_256.png`, master PNG) plus rebuild/shortcut helpers under `packaging/`.

### Changed
- Installers create / document the leaf-icon launcher (`Herbivora.lnk` on Windows; optional `create_macos_app.sh` on macOS).

## [1.1.0] — 2026-07-28

### Added
- `Install_CPU.bat` and `Install_CUDA.bat` (CUDA 12.4 wheels) for Windows.
- `Install.bat` menu to choose CPU vs CUDA.
- `install.sh` installs Torch for macOS (CPU + Metal/MPS) or Linux (CUDA if NVIDIA detected, else CPU).

### Changed
- `requirements.txt` no longer pins `torch`/`torchvision` (installers choose the wheel).
- GitHub Releases ship **source only** (no multi-GB PyInstaller assets).
- **Check installation** only probes packages actually used by the GUI; directs users to installers if Torch is missing.

### Deprecated
- Packaged `.exe` / split ZIP assets from v1.0.1 — use source + installers instead. `packaging/` remains for optional maintainer builds only.

## [1.0.1] — 2026-07-28

### Added
- Download Herbivora U-Nets from Hugging Face (`mariosandovalmx/Herbivora`); MobileSAM from Ultralytics assets.
- **Check installation** downloads missing weights into `models/` automatically.
- Packaging scripts for Windows (PyInstaller onedir) and macOS (build on a Mac).
- `VERSION`, `CHANGELOG.md`, and release / “test on another PC” docs.

### Changed
- MobileSAM is no longer hosted in the Herbivora Hub repo (third-party weights).

## [1.0.0] — 2026-07-01

### Added
- Initial public-style release: GUI pipeline (Segmentation → Contour → Analysis), installers, and docs.
