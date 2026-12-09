"""Route conventions for the Herbivora project."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
import re


def app_root() -> Path:
    """Writable project root (next to the exe when frozen; repo root otherwise)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_root() -> Path:
    """Read-only resources root (PyInstaller extract dir, or same as app_root)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return app_root()


REPO_ROOT = app_root()

from image_io import VALID_IMAGE_EXTENSIONS as VALID_EXT, is_image_path  # noqa: E402


def _natural_key(p: Path) -> list:
    """Sort key that orders embedded numbers numerically (IMG_2 before IMG_10)."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", p.name)]


# ── Unified model folder (weights downloaded via download_models.py) ─────────
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MOBILESAM = MODELS_DIR / "mobile_sam.pt"
DEFAULT_UNET_SHAPE_MODEL = MODELS_DIR / "best_unet_shape.pth"
DEFAULT_UNET_SHAPE_CONFIG = bundle_root() / "contour" / "configs" / "config_train_f2lsm.yaml"
DEFAULT_DAMAGE_MODEL = MODELS_DIR / "best_model.pth"
# Alias used by Contour leaf-weights args
DEFAULT_LEAF_MODEL = DEFAULT_UNET_SHAPE_MODEL

# Optional morphology-specialist Contour checkpoints (fine-tuned). Fallback = DEFAULT.
MORPHOLOGY_MODEL_FILES: dict[str, Path] = {
    "smooth": MODELS_DIR / "best_unet_shape_smooth.pth",
    "serrated": MODELS_DIR / "best_unet_shape_serrated.pth",
    "lobed": MODELS_DIR / "best_unet_shape_lobed.pth",
    "compound": MODELS_DIR / "best_unet_shape_compound.pth",
}

# ProjectState attribute names for per-morphology Contour weights.
MORPHOLOGY_MODEL_STATE_ATTR: dict[str, str] = {
    "smooth": "recon_model_shape_smooth",
    "serrated": "recon_model_shape_serrated",
    "lobed": "recon_model_shape_lobed",
    "compound": "recon_model_shape_compound",
}


def resolve_unet_shape_checkpoint(
    morphology: str | None = None,
    fallback: Path | None = None,
) -> Path:
    """Return specialist Contour weights for a morphology if present, else fallback."""
    base = fallback if fallback is not None else DEFAULT_UNET_SHAPE_MODEL
    key = (morphology or "auto").strip().lower()
    if key in ("", "auto", "none"):
        return base
    specialist = MORPHOLOGY_MODEL_FILES.get(key)
    if specialist is not None and specialist.is_file():
        return specialist
    return base


def resolve_unet_shape_for_state(state) -> Path:
    """Active Contour checkpoint for the state's selected leaf morphology.

    Uses the Project-tab specialist path when set and present on disk; otherwise
    falls back to ``models/best_unet_shape_<morph>.pth``, then to the default
    Contour U-Net (Auto).
    """
    morph = (getattr(state, "contour_morphology", "auto") or "auto").strip().lower()
    default = getattr(state, "recon_model_unet_shape", "") or getattr(state, "leaf_model", "")
    default_p = Path(str(default).strip().strip("\"'")) if default else DEFAULT_UNET_SHAPE_MODEL
    if not default_p.is_file():
        default_p = DEFAULT_UNET_SHAPE_MODEL

    if morph in ("", "auto", "none"):
        return default_p

    attr = MORPHOLOGY_MODEL_STATE_ATTR.get(morph)
    if attr:
        custom = str(getattr(state, attr, "") or "").strip().strip("\"'")
        if custom:
            custom_p = Path(custom)
            if custom_p.is_file():
                return custom_p

    return resolve_unet_shape_checkpoint(morph, fallback=default_p)
SEGMENT_METHOD_CHOICES = ("birefnet_mobilesam", "intact", "interactive_mobilesam")
SEGMENT_METHOD_LABELS = {
    "birefnet_mobilesam": "A. BiRefNet + MobileSAM [RECOMMENDED]",
    "intact": "B. Otsu + LAB [FAST]",
    "interactive_mobilesam": "C. Interactive segmentation",
}

# Fixed canvas / inference size for Segmentation → Contour → Analysis.
PIPELINE_RESOLUTION = 1024

BIREFNET_DEFAULTS: dict[str, bool | float | int | str] = {
    "birefnet_known_diameter_mm": 6.0,
    "birefnet_hybrid_mode": "evidence",
    "birefnet_seg_resolution": PIPELINE_RESOLUTION,
    "birefnet_output_size": PIPELINE_RESOLUTION,
    "birefnet_agreement_threshold": 0.85,
}

# Legacy FastSAM tuning defaults (kept for Segment tab advanced panel compatibility).
FASTSAM_PETRI_DEFAULTS: dict[str, bool | float | int | None] = {
    "segmentation_method": "birefnet_mobilesam",
    "fastsam_max_leaves": 2,
    "fastsam_output_size": PIPELINE_RESOLUTION,
    "fastsam_min_overlap": 0.16,
    "fastsam_dark_ratio_threshold": 0.50,
    "fastsam_dark_value_threshold": 62,
    "fastsam_component_margin_px": 4,
    "fastsam_strict_crop": True,
    "fastsam_conf": 0.35,
    "fastsam_imgsz": PIPELINE_RESOLUTION,
    "fastsam_prior_dilate_px": 35,
    "fastsam_max_area_ratio": 0.75,
    "stressed_leaves": True,
    "remove_blue": True,
    "reject_dark_artifacts": True,
}

CONTOUR_METHOD_CHOICES = ("recon_unet_shape",)
CONTOUR_METHOD_LABELS = {
    "recon_unet_shape": "A. UNET Shape (512px Mask-to-Mask, F2LSM)",
}

# Contour tab: user-selected leaf margin / morphology for reconstruction.
MORPHOLOGY_CHOICES = ("auto", "smooth", "serrated", "lobed", "compound")
CONTOUR_MODES = (*MORPHOLOGY_CHOICES, "auto_legacy")
MORPHOLOGY_LABELS = {
    "auto": "Auto",
    "auto_legacy": "Auto (legacy)",
    "smooth": "Entire",
    "serrated": "Serrated",
    "lobed": "Lobed",
    "compound": "Compound",
}
MORPHOLOGY_DESCRIPTIONS = {
    "auto": "Compare the available contour models and flag disagreement for review.",
    "smooth": "Entire / smooth margin. Missing bites can be closed toward a smooth outline.",
    "serrated": "Toothed or serrated margin. Keep teeth; only fill larger isolated bites.",
    "lobed": "Lobed or pinnatifid. Do not fill natural sinuses between lobes.",
    "compound": "Compound leaf (separate leaflets). Do not bridge gaps between leaflets.",
}
_SHAPES_DIR = bundle_root() / "gui" / "assets" / "shapes"
SHAPE_ICON_FILES = {
    "smooth": _SHAPES_DIR / "smooth.png",
    "serrated": _SHAPES_DIR / "serrated.png",
    "lobed": _SHAPES_DIR / "lobed.png",
    "compound": _SHAPES_DIR / "compound.png",
}

VALID_ROI_MODES = ("filled", "mask", "closed", "hull")
LEAF_REFINE_CHOICES = ("complete", "bridged", "raw")


def auto_detect_models() -> dict[str, Path | None]:
    """Scan models/ for the weights used by the Herbivora GUI.

    Roles
    -----
    mobilesam   — Segmentation (BiRefNet + MobileSAM / Interactive)
    unet_shape  — Contour / ROI default (UNET Shape, used for Auto)
    unet_shape_* — Optional Contour specialists per leaf morphology
    damage      — Analysis (Damage U-Net)
    """
    mobilesam = DEFAULT_MOBILESAM if DEFAULT_MOBILESAM.is_file() else None
    unet_shape = DEFAULT_UNET_SHAPE_MODEL if DEFAULT_UNET_SHAPE_MODEL.is_file() else None
    damage = DEFAULT_DAMAGE_MODEL if DEFAULT_DAMAGE_MODEL.is_file() else None
    out: dict[str, Path | None] = {
        "mobilesam": mobilesam or DEFAULT_MOBILESAM,
        "unet_shape": unet_shape or DEFAULT_UNET_SHAPE_MODEL,
        "damage": damage or DEFAULT_DAMAGE_MODEL,
    }
    for morph, path in MORPHOLOGY_MODEL_FILES.items():
        key = f"unet_shape_{morph}"
        out[key] = path if path.is_file() else path
    return out


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and is_image_path(p)),
        key=_natural_key,
    )


# Bundled demo photos (Project tab → Use sample images). Only top-level JPEGs.
DEMO_IMAGES_DIRNAME = "test_imgs"
_DEMO_PHOTO_SUFFIXES = {".jpg", ".jpeg"}


def _demo_photos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in _DEMO_PHOTO_SUFFIXES
        ),
        key=_natural_key,
    )


def demo_images_source_dir() -> Path | None:
    """Packaged demo folder (bundle first, then the writable app root)."""
    for root in (bundle_root(), app_root()):
        candidate = root / DEMO_IMAGES_DIRNAME
        if _demo_photos(candidate):
            return candidate
    return None


def ensure_demo_images_dir() -> Path | None:
    """Return a writable folder with the bundled sample photos.

    Copies (or restores) the top-level JPEGs from the package into
    ``app_root()/test_imgs`` so the Project-tab button always has the same
    photos, including after the user deleted them from a previous trial.
    """
    src = demo_images_source_dir()
    if src is None:
        return None
    dest = app_root() / DEMO_IMAGES_DIRNAME
    dest.mkdir(parents=True, exist_ok=True)
    for photo in _demo_photos(src):
        target = dest / photo.name
        if photo.resolve() == target.resolve():
            continue
        if not target.exists() or target.stat().st_size != photo.stat().st_size:
            shutil.copy2(photo, target)
    if not _demo_photos(dest):
        return None
    return dest


def is_preextracted_leaf(path: Path) -> bool:
    stem = path.stem.lower()
    if "_white_bg" in stem:
        return True
    if "_leaf_" in stem and stem.endswith("_white_bg"):
        return True
    return False


def work_dir(output_root: Path) -> Path:
    return output_root / ".temp_fastsam"


def segmentation_dir(output_root: Path) -> Path:
    return output_root / "segmentation"


def white_bg_dir(output_root: Path) -> Path:
    return segmentation_dir(output_root) / "white_bg"


def masks_dir(output_root: Path) -> Path:
    return segmentation_dir(output_root) / "masks"


def leaf_roi_preview_dir(output_root: Path) -> Path:
    return output_root / "leaf_roi_preview"


def analyzed_dir(output_root: Path) -> Path:
    return output_root / "analyzed"


def analyzed_stem_from_jpg(analyzed_jpg: Path) -> str:
    """`foo_white_bg_analyzed.jpg` -> `foo_white_bg`."""
    stem = analyzed_jpg.stem
    if stem.endswith("_analyzed"):
        return stem[: -len("_analyzed")]
    return stem


def analyzed_damage_mask_path(analyzed_jpg: Path) -> Path:
    return analyzed_jpg.with_name(f"{analyzed_stem_from_jpg(analyzed_jpg)}_damage_mask.png")


def analyzed_leaf_roi_path(analyzed_jpg: Path) -> Path:
    return analyzed_jpg.with_name(f"{analyzed_stem_from_jpg(analyzed_jpg)}_leaf_roi.png")


def analyzed_meta_path(analyzed_jpg: Path) -> Path:
    return analyzed_jpg.with_name(f"{analyzed_stem_from_jpg(analyzed_jpg)}_meta.json")


def unlink_analyzed_artifacts(analyzed_dir_path: Path, stem_variant: str) -> None:
    """Remove analyzed JPG and editable sidecars for one stem variant."""
    for suffix in (
        "_analyzed.jpg",
        "_damage_mask.png",
        "_leaf_roi.png",
        "_meta.json",
        "_marginal_loss.png",
        "_internal_loss.png",
    ):
        (analyzed_dir_path / f"{stem_variant}{suffix}").unlink(missing_ok=True)


def count_white_bg_leaves(output_root: Path) -> int:
    wb = white_bg_dir(output_root)
    if not wb.is_dir():
        return 0
    return sum(1 for p in wb.iterdir() if p.is_file() and is_image_path(p))


def count_masks(output_root: Path) -> int:
    md = masks_dir(output_root)
    if not md.is_dir():
        return 0
    return sum(1 for p in md.glob("*_mask.png"))


def canonical_leaf_id(stem: str) -> str:
    """Extract the base leaf ID from a white_bg image stem."""
    nested = re.match(r"^(.+)_white_bg_leaf_\d+_white_bg$", stem, re.IGNORECASE)
    if nested:
        return nested.group(1)
    if stem.lower().endswith("_white_bg"):
        return stem[: -len("_white_bg")]
    return stem


def mask_path_for_white_bg(white_bg_image: Path, output_root: Path) -> Path:
    """ROI mask path associated with a *_white_bg image."""
    leaf_id = canonical_leaf_id(white_bg_image.stem)
    seg = segmentation_dir(output_root)
    try:
        rel = white_bg_image.relative_to(seg)
        if "white_bg" in rel.parts:
            idx = rel.parts.index("white_bg")
            species_parts = rel.parts[:idx]
            return seg.joinpath(*species_parts, "masks", f"{leaf_id}_mask.png")
    except ValueError:
        pass
    return masks_dir(output_root) / f"{leaf_id}_mask.png"


def work_white_bg_copy(output_root: Path, filename: str) -> Path:
    return work_dir(output_root) / "white_bg" / filename


def stem_from_leaf_overlay(overlay_path: Path) -> str:
    """`foo_white_bg_leaf_overlay.jpg` -> `foo_white_bg`."""
    stem = overlay_path.stem
    if stem.endswith("_leaf_overlay"):
        return stem[: -len("_leaf_overlay")]
    return stem


def leaf_preview_mask_path(overlay_path: Path, output_root: Path) -> Path:
    stem = stem_from_leaf_overlay(overlay_path)
    return leaf_roi_preview_dir(output_root) / "masks" / f"{stem}_leaf_mask.png"


def white_bg_path_for_stem(stem: str, output_root: Path) -> Path | None:
    """Resolve white_bg image for a leaf stem (prefer PNG/JPEG over exotic formats)."""
    wb = white_bg_dir(output_root)
    preferred = (
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
        ".gif",
        ".jpe",
        ".jfif",
        ".heic",
        ".heif",
    )
    seen: set[str] = set()
    for ext in (*preferred, *sorted(VALID_EXT)):
        if ext in seen:
            continue
        seen.add(ext)
        candidate = wb / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    extensionless = wb / stem
    if extensionless.is_file() and is_image_path(extensionless):
        return extensionless
    return None
