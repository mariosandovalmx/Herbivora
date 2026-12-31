"""Project state and configuration persistence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from gui.paths import (
    PIPELINE_RESOLUTION,
    CONTOUR_METHOD_CHOICES,
    DEFAULT_DAMAGE_MODEL,
    DEFAULT_LEAF_MODEL,
    DEFAULT_MOBILESAM,
    DEFAULT_UNET_SHAPE_CONFIG,
    DEFAULT_UNET_SHAPE_MODEL,
    LEAF_REFINE_CHOICES,
    MORPHOLOGY_MODEL_FILES,
    REPO_ROOT,
    SEGMENT_METHOD_CHOICES,
)


def _config_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        base = Path(appdata) / "HerbivoraGUI"
    else:
        base = Path.home() / ".herbivora_gui"
    base.mkdir(parents=True, exist_ok=True)
    return base / "config.json"


@dataclass
class ProjectState:
    input_dir: str = ""
    output_dir: str = ""
    mobilesam_model: str = str(DEFAULT_MOBILESAM)
    damage_model: str = str(DEFAULT_DAMAGE_MODEL)
    leaf_model: str = str(DEFAULT_LEAF_MODEL)

    # Segmentation
    segmentation_method: str = "birefnet_mobilesam"
    skip_segmentation: bool = False
    multi_leaf_photos: bool = False  # Project: multiple leaves per photo → interactive multi-click
    skip_fastsam: bool = False
    fastsam_max_leaves: int | None = 2
    fastsam_output_size: int = PIPELINE_RESOLUTION
    fastsam_min_overlap: float = 0.16
    fastsam_dark_ratio_threshold: float = 0.50
    fastsam_dark_value_threshold: int = 62
    fastsam_component_margin_px: int = 4
    fastsam_strict_crop: bool = True
    fastsam_conf: float = 0.35
    fastsam_imgsz: int = PIPELINE_RESOLUTION
    fastsam_prior_dilate_px: int = 35
    fastsam_max_area_ratio: float = 0.75
    segment_advanced_expanded: bool = False
    analyze_advanced_expanded: bool = False
    stressed_leaves: bool = True
    remove_blue: bool = True
    scale_mode: str = ""  # Empty keeps the scale choice of earlier saved projects.
    reject_dark_artifacts: bool = True
    normalize_bg: bool = True
    # Interactive (method C): "leaf_only" | "leaf_scale"
    interactive_click_mode: str = "leaf_scale"
    # Legacy path field (kept so old config.json still loads)
    fastsam_model: str = ""

    # BiRefNet + MobileSAM segmentation
    birefnet_known_diameter_mm: float = 6.0
    birefnet_hybrid_mode: str = "evidence"
    birefnet_seg_resolution: int = PIPELINE_RESOLUTION
    birefnet_output_size: int = PIPELINE_RESOLUTION
    birefnet_agreement_threshold: float = 0.85

    def segmentation_output_size(self) -> int:
        """Fixed leaf canvas size for Segmentation → Contour → Analysis."""
        return PIPELINE_RESOLUTION

    def apply_fixed_pipeline_resolution(self) -> None:
        """Force pipeline sizes to PIPELINE_RESOLUTION (ignores legacy config values)."""
        self.birefnet_output_size = PIPELINE_RESOLUTION
        self.birefnet_seg_resolution = PIPELINE_RESOLUTION
        self.fastsam_output_size = PIPELINE_RESOLUTION
        self.fastsam_imgsz = PIPELINE_RESOLUTION
        self.unet_size = PIPELINE_RESOLUTION

    # Contour
    contour_method: str = "recon_unet_shape"
    contour_morphology: str = "auto"
    contour_reference_manifest: str = ""
    contour_legacy_auto: bool = False
    leaf_refine: str = "complete"
    leaf_img_size: int = 384
    leaf_normalize_bg: bool = True
    leaf_smooth_contour: bool = True
    roi_mode: str = "filled"
    recon_device: str = "auto"
    recon_unet_refine: str = "complete"
    recon_model_unet_shape: str = str(DEFAULT_UNET_SHAPE_MODEL)
    recon_unet_shape_config: str = str(DEFAULT_UNET_SHAPE_CONFIG)
    # Per-morphology Contour specialists (Contour tab picks these automatically).
    recon_model_shape_smooth: str = str(MORPHOLOGY_MODEL_FILES["smooth"])
    recon_model_shape_serrated: str = str(MORPHOLOGY_MODEL_FILES["serrated"])
    recon_model_shape_lobed: str = str(MORPHOLOGY_MODEL_FILES["lobed"])
    recon_model_shape_compound: str = str(MORPHOLOGY_MODEL_FILES["compound"])

    # Analysis
    unet_size: int = PIPELINE_RESOLUTION
    fill_marginal: bool = True
    draw_hull_line: bool = False
    edge_artifact_filter: bool = True
    edge_min_inward_px: float = 3.5
    white_hole_brightness: int = 235
    white_hole_min_area: int = 3
    white_hole_edge_band: int = 2
    white_hole_adaptive: bool = True
    superficial_damage: bool = True
    scale_area_cm2: float = 0.2827  # area of a 6.0mm-diameter (0.6cm) blue reference dot

    def batch_scale_mode(self) -> str:
        if self.scale_mode in ("none", "blue", "mixed"):
            return self.scale_mode
        return "blue" if self.remove_blue else "none"

    def reports_physical_area(self) -> bool:
        return self.batch_scale_mode() != "none"

    def input_path(self) -> Path | None:
        return Path(self.input_dir) if self.input_dir else None

    def output_path(self) -> Path | None:
        if self.output_dir:
            return Path(self.output_dir)
        if self.input_dir:
            return Path(self.input_dir)
        return None

    def validate_roi_mode(self) -> str:
        """Analysis always uses the Contour mask (filled silhouette), never hull/closed."""
        return "filled"

    def validate_leaf_refine(self) -> str:
        if self.leaf_refine in LEAF_REFINE_CHOICES:
            return self.leaf_refine
        return "bridged"

    def validate_contour_method(self) -> str:
        if self.contour_method in CONTOUR_METHOD_CHOICES:
            return self.contour_method
        return "recon_unet_shape"

    def validate_segmentation_method(self) -> str:
        if self.segmentation_method in SEGMENT_METHOD_CHOICES:
            return self.segmentation_method
        if self.segmentation_method == "fastsam":
            return "birefnet_mobilesam"
        return "birefnet_mobilesam"


# Model locations are installation settings. Processing controls start fresh.
_MODEL_PATH_FIELDS = (
    "mobilesam_model", "damage_model", "leaf_model", "fastsam_model",
    "recon_model_unet_shape", "recon_unet_shape_config", "recon_model_shape_smooth",
    "recon_model_shape_serrated", "recon_model_shape_lobed", "recon_model_shape_compound",
)


def load_config() -> ProjectState:
    state = ProjectState()
    try:
        data = json.loads(_config_path().read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return state
    if isinstance(data, dict):
        for key in _MODEL_PATH_FIELDS:
            value = data.get(key)
            if isinstance(value, str):
                setattr(state, key, value)
    state.apply_fixed_pipeline_resolution()
    return state


def save_config(state: ProjectState) -> None:
    path = _config_path()
    state.apply_fixed_pipeline_resolution()
    data = {key: getattr(state, key) for key in _MODEL_PATH_FIELDS}
    data["repo_root"] = str(REPO_ROOT)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
