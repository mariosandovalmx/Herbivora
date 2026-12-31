"""Shared pipeline logic for GUI subprocess steps."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Callable

from gui.paths import (
    REPO_ROOT,
    is_preextracted_leaf,
    leaf_roi_preview_dir,
    list_images,
    masks_dir,
    segmentation_dir,
    white_bg_dir,
    work_dir,
)
from dataclasses import dataclass

from gui.calibration import calibration_record, positive_number, read_json, write_json
from gui.state import ProjectState


SCALE_JSON_NAME = "scale_reference.json"
CIRCLE_OVERRIDES_JSON_NAME = "circle_overrides.json"
SKIP_SEGMENTATION_OUTPUT_SIZE = 1024  # fixed pipeline resolution


LogFn = Callable[[str], None]


@dataclass
class FastSamPrep:
    fastsam_input: Path
    fastsam_output: Path
    white_bg_dir: Path
    n_scene_images: int


def copy_leaf_masks_to_segmentation(output_root: Path, log: LogFn | None = None, *, stem_filter=None) -> int:
    """Copies edited contour ROI masks (leaf_roi_preview) to segmentation/masks/.

    Returns number of copied files.
    """
    preview = leaf_roi_preview_dir(output_root)
    src_masks = preview / "masks"
    dest = masks_dir(output_root)
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    if not src_masks.is_dir():
        if log:
            log(f"Masks folder does not exist: {src_masks}")
        return 0
    import json

    paths = src_masks.glob("*_leaf_mask.png") if stem_filter is None else [
        src_masks / f"{stem_filter}_leaf_mask.png"
    ]
    for mf in paths:
        if not mf.is_file():
            continue
        stem = mf.stem
        if stem.endswith("_leaf_mask"):
            stem = stem[: -len("_leaf_mask")]
        audit_path = preview / "metadata" / f"{stem}.json"
        if audit_path.is_file() and json.loads(audit_path.read_text(encoding="utf-8")).get("status") != "ok":
            continue
        leaf_id = stem[: -len("_white_bg")] if stem.lower().endswith("_white_bg") else stem
        target = dest / f"{leaf_id}_mask.png"
        if stem_filter is None:
            shutil.copy2(mf, target)
        else:
            temporary = target.with_suffix(".png.tmp")
            shutil.copy2(mf, temporary)
            temporary.replace(target)
        n += 1
    if log:
        log(f"Copied {n} masks to {dest}")
    return n


def prepare_fastsam_dirs(state: ProjectState, log: LogFn) -> FastSamPrep | None:
    """Copies images to fastsam_input. None if FastSAM is not needed."""
    inp = state.input_path()
    out_root = state.output_path()
    if inp is None or not inp.is_dir():
        raise ValueError("Select a valid input folder.")
    if out_root is None:
        raise ValueError("Select an output folder.")

    wd = work_dir(out_root)
    out_wb = wd / "white_bg"
    out_wb.mkdir(parents=True, exist_ok=True)

    images = list_images(inp)
    if not images:
        raise ValueError(f"No images found in {inp}")

    preextracted = [p for p in images if is_preextracted_leaf(p)]
    need_fastsam = [p for p in images if not is_preextracted_leaf(p)]
    log(
        f"Input: {len(images)} files | already isolated: {len(preextracted)} | "
        f"FastSAM: {len(need_fastsam)}"
    )

    for p in preextracted:
        shutil.copy2(p, out_wb / p.name)

    if not need_fastsam:
        log("All images are already individual leaves.")
        return None

    shutil.rmtree(wd / "fastsam_input", ignore_errors=True)
    shutil.rmtree(wd / "fastsam_run", ignore_errors=True)
    fastsam_in = wd / "fastsam_input"
    fastsam_tmp = wd / "fastsam_run"
    fastsam_in.mkdir(parents=True)

    for p in need_fastsam:
        shutil.copy2(p, fastsam_in / p.name)

    return FastSamPrep(
        fastsam_input=fastsam_in,
        fastsam_output=fastsam_tmp,
        white_bg_dir=out_wb,
        n_scene_images=len(need_fastsam),
    )


def build_fastsam_args(state: ProjectState, prep: FastSamPrep) -> list[str]:
    method = "fastsam"
    model_path = state.fastsam_model
    args = [
        "--input", str(prep.fastsam_input),
        "--output", str(prep.fastsam_output),
        "--model-type", method,
        "--model", str(Path(model_path).resolve()),
        "--output-size", str(state.fastsam_output_size),
        "--min-overlap", str(state.fastsam_min_overlap),
        "--dark-ratio-threshold", str(state.fastsam_dark_ratio_threshold),
        "--dark-value-threshold", str(state.fastsam_dark_value_threshold),
        "--component-margin-px", str(state.fastsam_component_margin_px),
        "--conf", str(state.fastsam_conf),
        "--imgsz", str(state.fastsam_imgsz),
        "--prior-dilate-px", str(state.fastsam_prior_dilate_px),
        "--max-area-ratio", str(state.fastsam_max_area_ratio),
    ]
    if state.reports_physical_area():
        args.append("--remove-blue")
    if state.fastsam_strict_crop:
        args.append("--strict-crop")
    else:
        args.append("--no-strict-crop")
    if state.reject_dark_artifacts:
        args.append("--reject-dark-artifacts")
    if state.stressed_leaves:
        args.append("--stressed-leaves")
    if state.fastsam_max_leaves is not None:
        args.extend(["--max-leaves", str(state.fastsam_max_leaves)])
    args.append("--allow-non-venv")
    return args


def needs_fastsam_step(state: ProjectState) -> bool:
    if state.skip_fastsam:
        return False
    inp = state.input_path()
    if inp is None:
        return False
    images = list_images(inp)
    return any(not is_preextracted_leaf(p) for p in images)


def after_fastsam_merge(state: ProjectState, log: LogFn) -> Path:
    """After FastSAM, copies white_bg to the work directory."""
    out_root = state.output_path()
    assert out_root is not None
    wd = work_dir(out_root)
    fastsam_tmp = wd / "fastsam_run"
    out_wb = wd / "white_bg"
    out_wb.mkdir(parents=True, exist_ok=True)

    extracted = list_images(fastsam_tmp / "white_bg")
    for p in extracted:
        shutil.copy2(p, out_wb / p.name)

    # Also copy preextracted if not already there
    inp = state.input_path()
    if inp:
        for p in list_images(inp):
            if is_preextracted_leaf(p):
                dest = out_wb / p.name
                if not dest.exists():
                    shutil.copy2(p, dest)

    total = len(list_images(out_wb))
    if total == 0:
        raise RuntimeError("No leaves generated in white_bg/. Check FastSAM and input photos.")
    log(f"Total leaves ready: {total} in {out_wb}")
    return out_wb


def resolve_whitebg_input(state: ProjectState) -> Path:
    """Folder feeding whitebg_masks."""
    if state.skip_fastsam:
        inp = state.input_path()
        if inp is None:
            raise ValueError("Input folder not defined.")
        return inp
    out_root = state.output_path()
    if out_root is None:
        raise ValueError("Output folder not defined.")
    wb = work_dir(out_root) / "white_bg"
    if wb.is_dir() and list_images(wb):
        return wb
    inp = state.input_path()
    if inp and all(is_preextracted_leaf(p) for p in list_images(inp)):
        return inp
    return wb


def build_whitebg_args(state: ProjectState, *, output_size: int | None = None) -> list[str]:
    out_root = state.output_path()
    if out_root is None:
        return []
    seg = segmentation_dir(out_root)
    wb_input = resolve_whitebg_input(state)
    size = output_size if output_size is not None else state.segmentation_output_size()
    # Scale calibration is measured on the user's photos, so it can only be mapped
    # into white_bg pixels when whitebg_masks reads those photos rather than the
    # FastSAM crops.
    inp = state.input_path()
    scale_source = "original_photo" if inp is not None and wb_input == inp else "derived_image"
    args = [
        "--input", str(wb_input),
        "--output", str(seg),
        "--clean-output",
        "--scale-source", scale_source,
    ]
    if size is not None and size > 0:
        args.extend(["--output-size", str(size)])
    if state.reports_physical_area():
        args.append("--remove-blue")
    return args


def build_skip_segmentation_args(state: ProjectState) -> list[str]:
    """whitebg_masks on Project input → segmentation/ at configured output size."""
    inp = state.input_path()
    out_root = state.output_path()
    if inp is None or out_root is None:
        return []
    out_size = state.segmentation_output_size() or SKIP_SEGMENTATION_OUTPUT_SIZE
    args = [
        "--input", str(inp),
        "--output", str(segmentation_dir(out_root)),
        "--clean-output",
        "--output-size", str(out_size),
        "--scale-source", "original_photo",
    ]
    if state.reports_physical_area():
        args.append("--remove-blue")
    return args


def needs_skip_segmentation_prep(state: ProjectState) -> bool:
    """True when skip mode is on and segmentation/white_bg has no images."""
    if not state.skip_segmentation:
        return False
    out_root = state.output_path()
    if out_root is None:
        return True
    wb = white_bg_dir(out_root)
    return not wb.is_dir() or not list_images(wb)



def build_geometric_contour_args(state: ProjectState) -> list[str]:
    out_root = state.output_path()
    if out_root is None:
        return []
    return [
        "--input", str(white_bg_dir(out_root)),
        "--masks-dir", str(masks_dir(out_root)),
        "--output", str(leaf_roi_preview_dir(out_root)),
    ]


def build_recon_unet_shape_args(state: ProjectState) -> list[str]:
    out_root = state.output_path()
    if out_root is None:
        return []
    from gui.paths import (
        DEFAULT_UNET_SHAPE_CONFIG,
        MORPHOLOGY_CHOICES,
        MORPHOLOGY_MODEL_STATE_ATTR,
        resolve_unet_shape_for_state,
    )
    args = [
        "--input", str(white_bg_dir(out_root)),
        "--output", str(leaf_roi_preview_dir(out_root)),
        "--device", "auto",
    ]
    cfg = getattr(state, "recon_unet_shape_config", "").strip().strip("\"'")
    p_cfg = Path(cfg) if cfg else DEFAULT_UNET_SHAPE_CONFIG
    morph = getattr(state, "contour_morphology", "auto") or "auto"
    if morph not in MORPHOLOGY_CHOICES:
        morph = "auto"
    p_ckpt = resolve_unet_shape_for_state(state)
    if p_ckpt.is_file():
        args.extend(["--checkpoint", str(p_ckpt)])
    if p_cfg.is_file():
        args.extend(["--config", str(p_cfg)])
    args.extend(["--morphology", "auto_legacy" if morph == "auto" and state.contour_legacy_auto else morph])
    if state.contour_reference_manifest:
        args.extend(["--reference-manifest", str(Path(state.contour_reference_manifest).resolve())])
    for profile, attr in MORPHOLOGY_MODEL_STATE_ATTR.items():
        value = getattr(state, attr, "")
        if value and Path(value).is_file():
            args.extend(["--specialist", f"{profile}={Path(value).resolve()}"])
    return args


def build_contour_step(state: ProjectState, filename: str | None = None) -> tuple[str, Path, list[str]]:
    """Returns (title, script, args) for the Contour UNET Shape step."""
    from gui.paths import MORPHOLOGY_LABELS, resolve_unet_shape_for_state

    morph = getattr(state, "contour_morphology", "auto") or "auto"
    ckpt = resolve_unet_shape_for_state(state)
    label = MORPHOLOGY_LABELS.get(morph, morph)
    step = (
        f"UNET Shape ({label} → {ckpt.name})",
        script_path("contour/inference/gui_batch.py"),
        build_recon_unet_shape_args(state),
    )
    if filename:
        step[2].extend(["--file", filename])
    return step


def _load_circle_overrides(out_root: Path) -> dict:
    return read_json(out_root / CIRCLE_OVERRIDES_JSON_NAME)


def has_circle_override(out_root: Path, image_id: str) -> bool:
    return image_id in _load_circle_overrides(out_root)


def photo_scale_override(out_root: Path, image_id: str) -> dict:
    return _load_circle_overrides(out_root).get(image_id, {})


def save_photo_scale_override(out_root: Path, image_id: str, override: dict | None) -> None:
    overrides = _load_circle_overrides(out_root)
    if override is None:
        overrides.pop(image_id, None)
    else:
        overrides[image_id] = override
    write_json(out_root / CIRCLE_OVERRIDES_JSON_NAME, overrides)


def save_circle_override(out_root: Path, image_id: str, cx: float, cy: float, diameter_px: float,
                         diameter_mm: float | None = None) -> None:
    """Store measured geometry in the original photo's coordinates."""
    save_photo_scale_override(out_root, image_id, {
        "center_px": [cx, cy], "diameter_px": diameter_px,
        "known_diameter_mm": diameter_mm, "method": "manual",
    })


def _white_bg_scale(meta: dict, *, from_original: bool) -> float | None:
    """Linear factor converting source pixels into white_bg pixels.

    Segmentation writes ``scale_factor`` (measurement space → white_bg) and
    ``pre_ratio`` (source photo → measurement space). Calibrations taken on the
    user's photo (manual overrides, scale_detect scans) need both; the circle
    recorded by BiRefNet is already in measurement space and needs only the
    former. Returns None when the metadata cannot describe the conversion, so
    callers report % only instead of a calibration in the wrong pixel space.
    """
    try:
        scale_factor = float(meta.get("scale_factor"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(scale_factor) or scale_factor <= 0:
        return None
    if not from_original:
        return scale_factor
    # Metadata predating scale_source was always produced from the user's photo.
    if meta.get("scale_source", "original_photo") != "original_photo":
        return None
    try:
        pre_scale = float((meta.get("pre_ratio") or [1.0, 1.0])[0])
    except (TypeError, ValueError, IndexError):
        return None
    if not math.isfinite(pre_scale) or pre_scale <= 0:
        return None
    return pre_scale * scale_factor


def _scale_for_crop(state, meta, override, original=None, *, detect=False):
    mode = state.batch_scale_mode()
    if mode == "none":
        return calibration_record("not_requested", "batch_default", reason="Project is set to No Scale")
    if override.get("method") == "no_scale":
        return calibration_record("no_scale", "photo_override", reason="Marked as no scale")

    circle = override or meta.get("circle") or {}
    from_original = bool(override)
    source = "manual" if override else "segmentation"
    if not override and circle.get("found") and circle.get("low_confidence"):
        return calibration_record("invalid", source, reason="Circle detection uncertain")
    if not override and not circle.get("found"):
        circle = {}
        if detect and original is not None:
            from image_io import load_bgr
            from scale_detect import _detect_blue_circle_bgr

            from cv2 import error as CVError

            source, from_original = "original_photo", True
            try:
                bgr = load_bgr(original)
                if bgr is None:
                    return calibration_record("failed", source, reason="Original photo could not be read")
                circle = _detect_blue_circle_bgr(bgr) or {}
            except (CVError, OSError, ValueError) as exc:
                return calibration_record("failed", source, reason=f"Circle detection error: {exc}")
            if circle.get("low_confidence"):
                return calibration_record("invalid", source, reason="Circle detection uncertain")
        if not circle:
            status = "failed" if mode == "blue" or (detect and original is None) else "not_detected"
            reason = "Original photo could not be located" if detect and original is None else "No circle detected"
            return calibration_record(status, source, reason=reason)

    published_interactively = meta.get("scale_calibration_source") == "interactive" or (
        circle.get("known_diameter_mm") is not None and "original_size" not in meta and "scale_source" not in meta
    )
    if published_interactively and source == "segmentation":
        source = "interactive"
    known = positive_number(circle.get("known_diameter_mm")) if source in {"manual", "interactive"} else None
    known = known or positive_number(state.birefnet_known_diameter_mm)
    diameter = positive_number(circle.get("diameter_px"))
    conversion = _white_bg_scale(meta, from_original=from_original)
    if conversion is None:
        return calibration_record("invalid", source, known, "Cannot map circle to the analysis image")
    if not known or not diameter:
        return calibration_record("invalid", source, known, "Invalid circle diameter")
    try:
        factor = positive_number((known / (diameter * conversion)) ** 2 / 100.0)
    except ArithmeticError:
        factor = None
    if factor is None:
        return calibration_record("invalid", source, known, "Invalid calibration")
    return calibration_record("calibrated", source, known, factor=factor)


def run_scale_detection(state: ProjectState, log: LogFn) -> Path | None:
    """Resolve calibration independently for every crop and replace any prior scale file."""
    from gui.paths import canonical_leaf_id, list_images

    out_root = state.output_path()
    if out_root is None:
        return None
    meta_dir = segmentation_dir(out_root) / "metadata"
    source = state.input_path()
    originals = {path.stem: path for path in list_images(source)} if source else {}
    if source:
        from segmentation.leafsnap_review import project_photo_id

        for kind in ("lab", "field"):
            group = source / kind
            if group.is_dir():
                for species_dir in group.iterdir():
                    for original in list_images(species_dir):
                        originals[project_photo_id(original.relative_to(source).as_posix())] = original
    overrides = _load_circle_overrides(out_root)
    entries = {}
    for crop in list_images(white_bg_dir(out_root)):
        key = canonical_leaf_id(crop.stem)
        meta = read_json(meta_dir / f"{key}.json")
        original_name = meta.get("source_image_name") or key
        source_id = Path(original_name).stem
        original = originals.get(key) or originals.get(source_id)
        if original is None and "_leaf_" in source_id:
            original = originals.get(source_id.rsplit("_leaf_", 1)[0])
        override = overrides.get(original.stem if original else source_id, overrides.get(key, {}))
        entry = _scale_for_crop(state, meta, override, original, detect=True)
        rel = original.relative_to(source) if original is not None else None
        classified = rel is not None and len(rel.parts) == 3 and rel.parts[0] in {"lab", "field"}
        entry.update(project_scale_mode=state.batch_scale_mode(),
                     source_filename=original.name if original else "",
                     source_relative_path=rel.as_posix() if rel else "",
                     species=rel.parts[1] if classified else "",
                     acquisition_type=rel.parts[0] if classified else "")
        entries[crop.name] = entry
        if entry["calibration_status"] in {"failed", "invalid"}:
            log(f"Scale warning: {crop.name}: {entry['calibration_reason']} (herbivory % only).")
    path = scale_json_path(out_root)
    write_json(path, entries)
    from collections import Counter

    counts = Counter(entry["calibration_status"] for entry in entries.values())
    log("Scale report: " + (", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
                           if counts else "no analysis images"))
    return path


def scale_json_path(output_root: Path) -> Path:
    return output_root / SCALE_JSON_NAME


def build_analyze_args(state: ProjectState) -> list[str]:
    out_root = state.output_path()
    if out_root is None:
        return []
    args = [
        "--segmentation-dir", str(segmentation_dir(out_root)),
        "--out-dir", str(out_root / "analyzed"),
        "--unet-path", str(Path(state.damage_model).resolve()),
        "--unet-size", str(state.unet_size),
        "--roi-mode", state.validate_roi_mode(),
    ]
    openings_dir = leaf_roi_preview_dir(out_root) / "natural_openings"
    if any(openings_dir.glob("*_exclude.png")):
        args.extend(["--natural-openings-dir", str(openings_dir)])
    # fill_marginal + edge_artifact_filter are always enabled (no GUI toggles).
    # draw_hull_line is always off (option removed from GUI).
    state.fill_marginal = True
    state.edge_artifact_filter = True
    state.draw_hull_line = False
    # Clamp only extreme weak values; do not force the previous over-aggressive floors.
    state.edge_min_inward_px = float(state.edge_min_inward_px or 3.5)
    if state.edge_min_inward_px < 2.5 or state.edge_min_inward_px > 6.0:
        state.edge_min_inward_px = 3.5
    state.white_hole_edge_band = int(state.white_hole_edge_band or 2)
    if state.white_hole_edge_band < 1:
        state.white_hole_edge_band = 2
    # Cap legacy over-aggressive configs (5–8) that were eating real holes/notches.
    if state.white_hole_edge_band > 3:
        state.white_hole_edge_band = 2
    args.extend(["--edge-min-inward-px", str(state.edge_min_inward_px)])
    args.extend(["--white-hole-edge-band", str(state.white_hole_edge_band)])
    if state.white_hole_min_area != 3:
        args.extend(["--white-hole-min-area", str(state.white_hole_min_area)])
    if not state.white_hole_adaptive:
        args.append("--no-white-hole-adaptive")
        if state.white_hole_brightness != 235:
            args.extend(["--white-hole-brightness", str(state.white_hole_brightness)])
    elif state.white_hole_brightness != 235:
        # Soft hint for AUTO mode (tissue seed blend).
        args.extend(["--white-hole-brightness", str(state.white_hole_brightness)])
    if not state.superficial_damage:
        args.append("--no-superficial-damage")
    json_p = scale_json_path(out_root)
    if json_p.is_file():
        args.extend(["--scale-file", str(json_p)])
    return args


def build_birefnet_args(
    state: ProjectState,
    *,
    input_override: Path | None = None,
    box_prior_dir: Path | None = None,
    point_prior_dir: Path | None = None,
) -> list[str]:
    out_root = state.output_path()
    if out_root is None:
        return []
    seg = segmentation_dir(out_root)
    inp = input_override if input_override is not None else state.input_path()
    if inp is None:
        return []
    args = [
        "--input", str(inp),
        "--output", str(seg),
        "--known-diameter-mm", str(state.birefnet_known_diameter_mm),
        "--hybrid-mode", state.birefnet_hybrid_mode,
        "--seg-resolution", str(state.birefnet_seg_resolution),
        "--output-size", "0",
        "--agreement-threshold", str(state.birefnet_agreement_threshold),
    ]
    if state.reports_physical_area():
        args.append("--remove-blue")
    else:
        args.append("--no-remove-blue")
    if box_prior_dir is not None:
        args.extend(["--box-prior-dir", str(box_prior_dir)])
    if point_prior_dir is not None:
        args.extend(["--point-prior-dir", str(point_prior_dir)])
    ms = getattr(state, "mobilesam_model", "").strip().strip("\"'")
    if ms:
        args.extend(["--mobilesam-weights", str(Path(ms).resolve())])
    args.append("--allow-non-venv")
    return args


def build_intact_args(state: ProjectState) -> list[str]:
    out_root = state.output_path()
    if out_root is None:
        return []
    seg = segmentation_dir(out_root)
    inp = state.input_path()
    if inp is None:
        return []
    return [
        "--input", str(inp),
        "--output", str(seg),
        "--sat-min", "20",
        "--preview", "0",
        "--output-size", "0",
        "--scale-source", "original_photo",
    ]


def script_path(name: str) -> Path:
    return REPO_ROOT / name

