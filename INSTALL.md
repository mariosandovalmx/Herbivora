# Herbivora — Installation Reference

End users: follow the step-by-step **[USER_GUIDE.md](USER_GUIDE.md)**.

This page is a short reference plus **advanced** and **maintainer** notes.

Releases publish a **small** installer (Setup.exe / DMG when available) or **source code**. Large PyTorch wheels and model weights are **downloaded during install**, not bundled in the GitHub asset.

---

## Recommended (non-experts)

| Platform | What to run |
|----------|-------------|
| Windows | **`Herbivora-Setup-vX.Y.Z.exe`** from [Releases](https://github.com/mariosandovalmx/Herbivora/releases), **or** extract the source ZIP and double-click **`Install_Herbivora.bat`** |
| macOS | Open **`Herbivora-vX.Y.Z.dmg`**, drag the Herbivora leaf icon to **Applications**, and open it. Source fallback: `Install_Herbivora.command` |
| Linux | `./Install_Herbivora.command` or `./install.sh` |

The first-time setup:

1. Ensures Python (Windows: private per-user install if needed)
2. Creates `.venv`
3. Auto-detects NVIDIA GPU → CUDA wheels matched to the driver, else CPU (macOS: default wheels + MPS)
4. Installs `requirements.txt`
5. Downloads models (~226 MB)
6. Creates platform shortcuts when installing from source (the macOS DMG already contains `Herbivora.app`)

Full walkthrough: **[USER_GUIDE.md](USER_GUIDE.md)**.

---

## Advanced install (you already have Python 3.10+)

### Windows

| Script | When |
|--------|------|
| `Install_CPU.bat` | Force CPU |
| `Install_CUDA.bat` | Force CUDA wheels matched to the NVIDIA driver |
| `Install.bat` | Menu |
| `python packaging/bootstrap_install.py --yes --flavor auto` | Console bootstrap |

### macOS / Linux

```bash
chmod +x install.sh herbivora.sh Install_Herbivora.command
./install.sh
```

### Manual

```bash
python -m venv .venv
# Pick ONE Torch install — see https://pytorch.org
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# .venv/bin/python torch_device.py --flavor cuda
# After requirements.txt, restore the GPU wheels:
# .venv/bin/python torch_device.py --flavor cuda --force
# macOS: .venv/bin/pip install torch torchvision
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_models.py
```

On Windows use `.venv\Scripts\` instead of `.venv/bin/`.

---

## Run

| Platform | Command |
|----------|---------|
| Windows | `Herbivora.lnk` or `Herbivora.bat` |
| macOS | `Herbivora.app` or `./herbivora.sh` |
| Linux | `./herbivora.sh` |

If the GUI fails on Windows, check `gui_error.log`.

---

## First analysis checklist

1. **Project** → set Input / Output → **Check installation** (all models OK)
2. **Segmentation** → **Contour / ROI** → **Analysis**
3. Open `{output}/analyzed/results.csv`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| No Python (Mac/Linux) | Install Python 3.10+ from python.org or your package manager |
| CUDA but runs on CPU | Update NVIDIA drivers; `check_gpu.py`; or reinstall CPU |
| Models missing | Project → Check installation / `download_models.py` |
| GUI crash | `.venv\Scripts\python.exe -m gui.main` + `gui_error.log` |

See also [USER_GUIDE.md](USER_GUIDE.md#troubleshooting).

---

## GPU check

```bash
.venv\Scripts\python.exe check_gpu.py   # Windows
.venv/bin/python check_gpu.py           # macOS / Linux
```

---

## Maintainers

### Build Windows Setup.exe

Requires [Inno Setup 6](https://jrsoftware.org/isinfo.php):

```bat
packaging\build_windows_setup.bat
```

Output: `dist\Herbivora-Setup-vVERSION.exe`. Local builds are for testing; the Release copy is built by CI (see *Release checklist*).

### Build macOS DMG

A native `.dmg` requires macOS (`hdiutil`). **You do not need a local Mac:** GitHub Actions builds it.

1. Publish the GitHub Release for your tag (the release script below does this).
2. Workflow `.github/workflows/release.yml` builds `Herbivora-vVERSION.dmg` on `macos-latest` together with the Windows Setup and Linux tarball, and uploads them plus `SHA256SUMS`.
3. To rebuild for an existing tag: **Actions → Release installers → Run workflow** and enter the tag (e.g. `v1.4.3`).

Optional local build (only if you have a Mac):

```bash
chmod +x packaging/build_macos_dmg.sh
./packaging/build_macos_dmg.sh
```

Output: `dist/Herbivora-vVERSION.dmg`.

The DMG contains `Herbivora.app`, an Applications shortcut, and ` READ ME FIRST.txt`.
The app uses the Herbivora leaf artwork from `assets/herbivor_icon.png`; first
launch performs the dependency and model setup without asking the user to run a
Terminal command.

**Gatekeeper on other people's Macs.** Builds that are only ad-hoc signed are
blocked on every Mac except the one that built them, because the download carries
a `com.apple.quarantine` flag and there is no notarization ticket. Confirm with:

```bash
syspolicy_check distribution dist/dmg_stage/Herbivora.app
```

Two distinct symptoms follow from the same cause. Launching the app from inside
the mounted DMG produces a dead-end *"The application "Herbivora.app" can't be
opened."* alert with only an OK button; launching it from `/Applications`
produces the recoverable *"Apple could not verify …"* alert whose block can be
lifted in **System Settings → Privacy & Security → Open Anyway**. The
` READ ME FIRST.txt` shipped in the DMG walks users through this, and the
recipient can skip it entirely with
`xattr -dr com.apple.quarantine /Applications/Herbivora.app`.

Verify downloads with `SHA256SUMS` from the Release (`shasum -a 256 -c SHA256SUMS` on macOS/Linux; `Get-FileHash` on Windows).

### Optional PyInstaller

Large onedir builds are **not** the supported user channel. See [packaging/README.md](packaging/README.md).

### Release checklist

1. Add a `## [X.Y.Z] — YYYY-MM-DD` section at the top of `CHANGELOG.md`.
2. Run the release script (PowerShell, from the repository root):

```powershell
.\packaging\release.ps1 -Version 1.4.4 -DryRun          # checks only, prints the release notes
.\packaging\release.ps1 -Version 1.4.4 -CommitTracked   # publish
```

The script bumps `VERSION`, regenerates `packaging\installer_license.txt`, commits,
tags `vX.Y.Z`, pushes, and creates the GitHub Release. Workflow
[`.github/workflows/release.yml`](.github/workflows/release.yml) then builds from the tag
and attaches `Herbivora-Setup-vX.Y.Z.exe`, `Herbivora-vX.Y.Z.dmg`,
`Herbivora-vX.Y.Z-source-linux.tar.gz`, and `SHA256SUMS`. The script waits for the
build and fails if any of the four files is missing.

If CI fails, fix the cause on `main` and re-run only the build:
`.\packaging\release.ps1 -Version 1.4.4 -RebuildOnly`.

Do **not** attach multi-GB PyInstaller / CUDA ZIPs to GitHub Releases (2 GB asset limit).
