# Herbivora User Guide

Step-by-step instructions for installing and running **Herbivora** on Windows, macOS, and Linux.

**Herbivora** measures leaf herbivory damage from photographs using a desktop GUI.

| Document | Purpose |
|----------|---------|
| **This guide** | End-user install and first analysis |
| [INSTALL.md](INSTALL.md) | Short install reference + advanced / maintainer notes |
| [README.md](README.md) | Project overview |

---

## What you need

| Item | Notes |
|------|--------|
| Computer | Windows 10/11 (64-bit), macOS 11+, or Linux |
| Disk space | About **3–6 GB** free (environment + models; CUDA needs more) |
| Internet | Required for the **first** install (PyTorch + models ~ hundreds of MB to ~2 GB) |
| NVIDIA GPU (optional) | Windows/Linux only. Recent drivers. If absent, Herbivora uses CPU automatically. |
| Apple GPU | On Mac, Metal (**MPS**) is used automatically when available — no extra step |

**You do not need to install Python yourself on Windows** when using the recommended installer. On macOS/Linux, Python 3.10+ must be available (see below).

A Hugging Face account is **not** required to download the public model weights.

---

## Recommended install (non-experts)

### Windows

#### Option A — Setup.exe (when provided on the Release page)

1. Open [Herbivora Releases](https://github.com/mariosandovalmx/Herbivora/releases).
2. Download **`Herbivora-Setup-vX.Y.Z.exe`** (not the multi-GB developer bundles).
3. Double-click the file. If Windows SmartScreen appears, choose **More info** → **Run anyway** (unsigned builds may show this warning).
4. Follow the wizard. Accept the default folder (`%LOCALAPPDATA%\Herbivora`) unless you need another location.
5. When Setup finishes copying files, the **Herbivora Installer** window opens:
   - Leave **Auto-detect GPU** selected (recommended).
   - Click **Install** and wait (often **5–20 minutes**).
6. When you see **Installation completed**, open **Herbivora** from the Desktop shortcut (leaf icon) or Start Menu.

#### Option B — Source ZIP + one-click installer

1. Download **Source code (zip)** from the same Releases page.
2. Right-click the ZIP → **Extract All…** to a folder you can write to (for example `Documents\Herbivora`).
3. Open the extracted folder and double-click **`Install_Herbivora.bat`**.
4. If Python is missing, Windows will download a **private** Python under `%LOCALAPPDATA%\Herbivora\Python` (no PATH changes).
5. In the installer window, keep **Auto-detect GPU**, click **Install**, and wait until it finishes.
6. Start the app with **`Herbivora.lnk`** (leaf icon) or **`Herbivora.bat`**.

**GPU behavior (Windows):**

| Detection | Result |
|-----------|--------|
| `nvidia-smi` works | Installs a CUDA PyTorch build matched to the NVIDIA driver |
| No NVIDIA GPU / detection fails | Installs **CPU** PyTorch |
| You choose **CPU only** in the GUI | Forces CPU |
| You choose **NVIDIA CUDA** | Forces CUDA (needs a working NVIDIA driver) |

---

### macOS

#### Option A — DMG (when provided on the Release page)

1. Download **`Herbivora-vX.Y.Z.dmg`** from Releases.
2. Open the DMG and drag the **Herbivora leaf icon** onto the **Applications** folder shown beside it.
3. Eject the DMG, then open **Herbivora** from Applications.
4. Approve Herbivora once (see below).
5. On first launch, accept the license and click **Install**. Herbivora downloads its private environment, PyTorch, and model weights; this can take 5–20 minutes.
6. When setup finishes, close the setup window. Herbivora opens automatically and future launches start the app directly.

> **Do not double-click Herbivora while it is still inside the DMG window.** macOS
> refuses to launch a downloaded app from a read-only disk image and reports only
> *"The application "Herbivora.app" can't be opened."*, with no way to continue.
> Copy it to **Applications** first. The same instructions ship inside the DMG as
> `READ ME FIRST.txt`.

#### Approving Herbivora on first launch

Herbivora is distributed without an Apple Developer ID certificate, so macOS shows
a security prompt the first time you open it. Every recipient sees this once:

1. Double-click **Herbivora** in **Applications**. macOS shows *"Herbivora" Not
   Opened / Apple could not verify "Herbivora" is free of malware*. Click **Done**
   (not *Move to Trash*).
2. Open **System Settings → Privacy & Security**, scroll to **Security**, and
   click **Open Anyway** next to the Herbivora entry. Confirm with Touch ID or
   your password.
3. Double-click **Herbivora** again and click **Open Anyway**.

On macOS 13 and 14 you can instead right-click **Herbivora** in Applications,
choose **Open**, and click **Open** in the dialog.

Terminal equivalent, if you prefer one command:

```bash
xattr -dr com.apple.quarantine /Applications/Herbivora.app
```

On Apple silicon, the standard macOS PyTorch wheel already includes the
**Metal Performance Shaders (MPS)** backend; there is no separate “Metal” wheel.
Herbivora prefers native `arm64` execution and uses MPS automatically when it is
available. If pip ends with `from versions: none`, check the preceding messages:
this commonly means PyPI was temporarily unreachable rather than that Metal is
unsupported.

#### Option B — Source ZIP / Git clone

```bash
cd /path/to/Herbivora
chmod +x Install_Herbivora.command install.sh herbivora.sh packaging/create_macos_app.sh
./Install_Herbivora.command
```

PyTorch on macOS includes **Metal (MPS)**. Herbivora uses the GPU automatically when `torch.backends.mps.is_available()` is true.

---

### Linux

1. Install Python 3.10+ (and `venv` / `pip`) with your distribution packages.
2. Extract or clone Herbivora.
3. Run:

```bash
chmod +x Install_Herbivora.command install.sh herbivora.sh
./Install_Herbivora.command
# or: ./install.sh
```

CUDA is selected automatically if `nvidia-smi` works; otherwise CPU wheels are installed. After the other packages, the installer restores the GPU PyTorch build so later pip installs cannot replace it with the CPU wheel.

Launch with:

```bash
./herbivora.sh
```

---

## Try a sample dataset

In **Project**, open **Use sample images ▾** and choose one set. You can also
Tab to the button, press Enter or Space, use the arrow keys and press Enter.
Press Esc or click outside the menu to dismiss it.

| Dataset | Photos | Expected measurements | Input and output under the application folder |
|---|---:|---|---|
| No scale | 3 | % only | `sample_runs/none/` |
| Blue circle / scale | 7 | % + cm² with valid calibration | `sample_runs/blue/` |
| Mixed batch | 13 | % for all, cm² where calibrated | `sample_runs/mixed/` |

The selection sets the batch scale mode, turns off **Skip segmentation** and
**Multiple leaves per photo**, and refreshes the preview. Check the existing
**Default circle diameter (mm)** against the real reference before interpreting
areas. Selecting a sample keeps the current diameter. Follow steps 4–6 below
to process the photos. Wait for any running job to finish or cancel it before
switching sets.

Each set runs inside its own `sample_runs` folder, which holds the sample photos
and their results. Do not edit or delete the photos. Choosing the same set again
keeps previous results. Keep personal photos elsewhere. The packaged application
restores a missing or changed sample photo. In a source download, restore it from
the distribution. Other sets remain available.

## After installation — first analysis

1. Open Herbivora.
2. Go to the **Project** tab.
3. Set an **Input folder** (photos) and an **Output folder**.
4. Click **Check installation**.
   - This verifies packages and downloads any missing models into `models/`.
   - All required models should show **OK**.
5. Run the pipeline in order:
   1. **Segmentation** (BiRefNet + MobileSAM recommended)
   2. **Contour / ROI** (UNET Shape; optional Edit Contour)
   3. **Analysis** (damage U-Net; optional Edit Damage)
6. Results appear under `{output}/analyzed/`:
   - `results.csv`
   - `*_analyzed.jpg` overlays

### Review or reopen a batch

- **Review current batch** opens the progress panel for the input and output folders selected in **Project**.
- **Reopen last batch** restores the last saved batch's folders and settings and opens its progress panel.

Neither button starts processing automatically. To continue, go to **Segmentation**, **Contour / ROI**, or **Analysis** and click the Run button for that stage.

In batch review, **Advisory** means the saved segmentation image and mask passed
basic file checks, but the model could not classify an enclosed gap as background
or tissue with confidence. The mask is retained. **Review** flags other uncertainty,
**Failed** records an unusable output or processing error, and **Stale** means an
input changed since the result was produced. Select the stage to read its details.

### Reading the damage preview

The Analysis table uses colored circles for margin damage (orange), lamina
damage (blue), and necrotic damage (reddish purple). **Total herbivory** is in bold.
A dash indicates a missing measurement. Previously saved JPGs retain their original colors.

Use the viewer menu to switch between **Analyzed Results**, **Contour / ROI**,
and **Segmented leaf (white background)**. The last two are read-only views of
the saved Contour overlay and the Segmentation image. The measurements table
shows saved Analysis results for the selected leaf in any of the three views.

Use **Export measurements** to save an Excel-readable CSV. The export follows
the scale setting in **Project**. **No Scale** exports percentages. **Blue Circle / Scale**
and **Mixed Batch** include percentages and calibrated areas in cm².
The report groups the columns by damage type and leaves missing measurements blank.
Keep the original `analyzed/results.csv` with the project data for resuming Analysis.

### Checking tissue masks after automatic segmentation

Methods **A. BiRefNet + MobileSAM**, **B. Otsu + LAB** and **D. MobileSAM automatic** save masks on the
original, EXIF-oriented image grid. The mask marks physically present tissue.
The paired PNG keeps the original colors inside the mask and uses white
elsewhere. The tissue mask remains available in `segmentation/visible_masks`
after **Contour / ROI** publishes the reconstructed outline for **Analysis**.

Check the **Masks** and **Leaves (white_bg)** views before running **Contour / ROI**.
A review notice means that the method found an ambiguous interior gap or a
foreground region touching the image border. The metadata JSON records the
reason and the largest suspect regions in source pixel coordinates. Compare with
the original. If necessary, use **Re-analyze this photo → C. Interactive
segmentation** and then regenerate **Contour / ROI** and **Analysis** for that
photo. For Otsu + LAB, cast shadows or clutter that connect to the leaf may need
interactive correction. Use the original photo to check tissue that is nearly
the same color as the substrate. Analysis classifies necrosis separately.

### Method menu

The **Segmentation method** menu and the **Re-analyze this photo** menu list the
methods under two headings. **Auto** holds A, B and D, which need no clicks.
**Manual** holds C, where you mark each leaf.

### MobileSAM automatic

Choose **D. MobileSAM automatic** in **Segmentation method** to segment one leaf
per photo without clicks. MobileSAM finds the leaf, and the paper color around it
decides which small holes are open. When a photo looks uncertain, BiRefNet checks
it a second time. That check is slower, mainly without a GPU.

Uncertain photos have status **Review** in **Review current batch**, with the
reason. Compare them with the original. To correct one, use **Re-analyze this
photo → C. Interactive segmentation**. Also inspect the other masks, because small
errors can remain without a flag, such as a sliver of shadow inside a hole or a
small false hole where a glossy leaf reflects light.

The method was selected on photos with plain or backlit paper. It is not tested on
textured backgrounds or touching leaves.

### Interactive MobileSAM review

Choose **C. Interactive segmentation** in **Segmentation method** after setting the
Project input and output folders. Click **Run segmentation** to open the project
review with the MobileSAM checkpoint selected in Project. The reviewer handles point selection for one photo or a queue. The separate
**Multiple leaves per photo** project mode has its own controls for identifying individual leaves.

At the top of the review window, choose **Only Leaf** or **Leaf + Scale** before accepting the mask. For **Leaf + Scale**, select the leaf normally, then choose **Blue Circle** and click the center of the reference sticker. Inspect the blue outline and click again to refine it. Enter the actual sticker diameter in millimeters in the review window. The project setting supplies the initial value. Analysis uses the diameter saved with each accepted photo. A calibrated review requires a valid circle before acceptance and saves the calibration separately from the leaf mask.

Left-click the leaf to add foreground points, and right-click the background to add
background points. Inspect the overlay or white-background preview, choose a candidate,
and use **Remove Point**, **Undo**, or **Reset Selection** to make corrections.
**Accept and Next** saves the approved mask in the project review database. **Skip** and
the navigation controls also preserve progress. Open the same project to resume.

In **Ready to Process**, choose **Process and Add** to export accepted pairs, or
**Review Again** to continue reviewing. When all accepted pairs are saved, Herbivora
closes the project review and selects **Leaves (white_bg)** in the carousel. The paired PNGs retain the dimensions of
the oriented original and go into the standard `segmentation/white_bg` and
`segmentation/masks` folders for Contour / ROI and Analysis. For projects with
`lab/<species>` and `field/<species>` input, the review also keeps classified
pairs under `segmentation/by_category`. Review records and errors are saved in
the project's `.interactive_review-…` folder.

The overlay and white-background views show the exact mask that will be saved.
In Leaf + Scale mode the viewer reports how many candidate leaf pixels the
circle exclusion removes. Use the mouse wheel to zoom the three views together,
drag with the middle mouse button to pan, and select **Fit Views** to reset.

**Review Later** keeps the photo pending and saves its reason. Navigating away or
closing the viewer saves draft points, circle geometry and the candidate choice.
**Next Pending** prioritizes photos that have not been deferred. **Use for batch**
keeps the entered diameter across photos. Turn it off before setting an exception
for a photo. Saving a new batch diameter does not alter earlier approvals.

Shortcuts: **Enter** or **Ctrl+Enter** accepts the mask and opens the next photo, **Alt+Left/Right** navigates, **Ctrl+Z** removes
the last point, and **Ctrl+[ / Ctrl+]** cycles candidates. The status line reports
photo loading and prediction times, distinguishing the first prediction from
later prompts on the same image.

Press **Run segmentation** to review the photos in the Project input folder. With one photo,
**Accept** publishes the mask and white-background image immediately. **Cancel**
closes the viewer and keeps the existing project results. With several photos,
**Accept and Next** saves each decision. Confirm **Process and Add** to publish.
Reopen the same input and output folders to resume.

### Multiple leaves in one photo

On the **Project** tab, enable **Multiple leaves per photo** when each input image
contains several leaves that do **not** touch or overlap.

- Use the Leaf tool in the main Segmentation tab to select each leaf separately, then run segmentation.
- Writes one file per leaf: `{photo}_leaf_1.png`, `{photo}_leaf_2.png`, …
- Contour / Analysis treat each file as a normal leaf; `results.csv` gets one row per leaf.
- Contour and Damage models do **not** need re-training.
- Mutually exclusive with **Skip segmentation**.
- Limitation: touching or overlapping leaves may be detected as a single component.

---

## How to open Herbivora later

| Platform | How to open |
|----------|-------------|
| Windows | Desktop / folder shortcut **`Herbivora.lnk`** (leaf icon), or **`Herbivora.bat`** |
| macOS | **`Herbivora.app`**, or `./herbivora.sh` |
| Linux | `./herbivora.sh` |
| Any OS | `.venv/bin/python -m gui.main` (Windows: `.venv\Scripts\python.exe -m gui.main`) |

If the window does not appear on Windows, open `gui_error.log` in the Herbivora folder.

---

## Repair / reinstall

| Goal | Action |
|------|--------|
| Missing models only | Project → **Check installation**, or run `download_models.py` inside `.venv` |
| Broken packages / GPU change | Run **`Install_Herbivora.bat`** / **`Install_Herbivora.command`** again |
| Confirm GPU | `.venv\Scripts\python.exe check_gpu.py` (Windows) or `.venv/bin/python check_gpu.py` |

---

## Advanced install (developers)

Use these only if you already manage Python yourself:

| Platform | Script |
|----------|--------|
| Windows CPU | `Install_CPU.bat` |
| Windows CUDA | `Install_CUDA.bat` |
| Windows menu | `Install.bat` |
| macOS / Linux | `./install.sh` |
| Manual | Create `.venv`, install Torch from [pytorch.org](https://pytorch.org), then `pip install -r requirements.txt` and `python download_models.py` |

Details: [INSTALL.md](INSTALL.md).

---

## Troubleshooting

| Problem | What to try |
|---------|-------------|
| SmartScreen / “unknown publisher” | More info → Run anyway; prefer the official GitHub Release asset |
| Installer stuck on download | Check firewall/VPN; retry; ensure enough disk space |
| CUDA selected but inference uses CPU | Update NVIDIA drivers; run `check_gpu.py`; or reinstall with **CPU only** |
| `Python 3.10+ was not found` (Mac/Linux) | Install Python from python.org or your package manager, then re-run the installer |
| Models missing / failed download | Project → Check installation; or `.venv\Scripts\python.exe download_models.py` |
| GUI crash / blank window | Run with a visible console: `.venv\Scripts\python.exe -m gui.main` and read `gui_error.log` |
| Antivirus quarantines Setup.exe | Allow/whitelist the file from the official Release; code signing may come in a later version |
| macOS: “The application "Herbivora.app" can't be opened.” | You launched it from inside the DMG. Drag it to **Applications** first, then approve it under **System Settings → Privacy & Security** |
| macOS: “Apple could not verify Herbivora is free of malware” | Expected for this unsigned build. Click **Done**, then **Open Anyway** in **System Settings → Privacy & Security** |

---

## Model downloads (automatic)

Installers and **Check installation** download:

| File | Source |
|------|--------|
| `best_unet_shape.pth`, `best_unet_shape_{smooth,serrated,lobed,compound}.pth`, `best_model.pth` | [Hugging Face: mariosandovalmx/Herbivora](https://huggingface.co/mariosandovalmx/Herbivora) |
| `mobile_sam.pt` | [Ultralytics assets](https://github.com/ultralytics/assets/releases) (third-party, Apache-2.0) |

Weights are stored in the local `models/` folder (not shipped inside the small Setup/DMG).

---

## Uninstall (Windows Setup.exe)

Use **Settings → Apps → Herbivora → Uninstall**, or the Start Menu uninstall entry. This removes the app folder under `%LOCALAPPDATA%\Herbivora`. The optional private Python under `%LOCALAPPDATA%\Herbivora\Python` may remain; you can delete that folder manually if you no longer need it.

For a source-folder install, delete the Herbivora directory and (optional) `%LOCALAPPDATA%\Herbivora\Python`.

---

## License and citation

Click **Cite Herbivora** next to the logo to copy the citation for the installed
version as plain text or BibTeX.

Herbivora **software** and **Herbivora-trained model weights** (`best_unet_shape.pth`,
`best_model.pth`) are free for **noncommercial research and education**
([PolyForm Noncommercial License 1.0.0](LICENSE)).

- **Commercial use** (selling the software, paid services, commercial products/workflows) requires **prior written permission** from the copyright holder.
- If you use Herbivora (or its trained weights) in a **publication, thesis, or presentation**, you **must cite / credit** it — see [CITATION.cff](CITATION.cff).
- Third-party weights (MobileSAM, BiRefNet) keep their own licenses (e.g. Apache-2.0) — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Installers display the full agreement and require acceptance. After install, keep
`LICENSE`, `THIRD_PARTY_NOTICES.md`, and `CITATION.cff` in the application folder.

Model card on Hugging Face: https://huggingface.co/mariosandovalmx/Herbivora

---

## Getting help

- Repository: https://github.com/mariosandovalmx/Herbivora  
- Version file in your install: `VERSION`  
- Changelog: [CHANGELOG.md](CHANGELOG.md)
