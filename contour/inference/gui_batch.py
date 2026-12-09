"""UNET Mask-to-Mask batch inference for the Herbivora GUI Contour step."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contour.inference.overlay_viz import overlay_leaf
from contour.inference.reference import apply_reference, load_manifest
from contour.inference.selection import select_contour
from contour.inference.predict import (
    extract_partial_mask,
    load_unet_shape,
    reconstruct_mask,
)
from gui.paths import (
    CONTOUR_MODES,
    DEFAULT_UNET_SHAPE_MODEL,
    resolve_unet_shape_checkpoint,
)
from image_io import VALID_IMAGE_EXTENSIONS, load_bgr

SPECIALISTS = ("smooth", "serrated", "lobed", "compound")


def _load_segmentation_mask(input_dir: Path, stem: str) -> np.ndarray | None:
    """Load Step-2 segmentation mask aligned with a white_bg crop."""
    import cv2

    directory = input_dir.parent / "masks"
    original_directory = input_dir.parent / "visible_masks"
    base = stem[:-9] if stem.lower().endswith("_white_bg") else stem
    for path in (
        original_directory / f"{base}_mask.png",
        directory / f"{stem}_mask.png",
        directory / f"{base}_mask.png",
        directory / f"{stem}.png",
    ):
        if path.is_file():
            m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                return m
    return None


class _ModelCache:
    """Lazy cache of Contour U-Net specialists keyed by resolved checkpoint path."""

    def __init__(self, encoder: str, device: torch.device) -> None:
        self.encoder = encoder
        self.device = device
        self._models: dict[str, object] = {}

    def get(self, checkpoint: Path):
        key = str(checkpoint.resolve())
        if key not in self._models:
            print(f"[UNET-Shape] loading {checkpoint.name}")
            self._models[key] = load_unet_shape(
                checkpoint, encoder=self.encoder, device=self.device
            )
        return self._models[key]


def process_folder(
    input_dir: Path,
    output_dir: Path,
    default_checkpoint: Path,
    encoder: str,
    device: torch.device,
    img_size: int,
    threshold: float,
    white_thresh: int,
    refine: bool = True,
    bridge_max_growth: float = 0.08,
    morphology: str = "auto",
    file: str | None = None,
    reference_manifest: Path | None = None,
    specialists: dict[str, Path] | None = None,
) -> int:
    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS)
    if file:
        candidate = input_dir / file
        paths = [candidate] if candidate in paths else []
        if not paths:
            print(f"[UNET-Shape] Image not found in {input_dir}: {file}")
            return 0
    if not paths:
        print(f"[UNET-Shape] No images found in {input_dir}")
        return 0

    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Contour input filenames must have unique stems.")
    reference_entries = load_manifest(reference_manifest)
    mask_dir = output_dir / "masks"
    overlays_dir = output_dir / "overlays"
    audit_dir = output_dir / "metadata"
    exclusions_dir = output_dir / "natural_openings"
    mask_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    exclusions_dir.mkdir(parents=True, exist_ok=True)

    cache = _ModelCache(encoder=encoder, device=device)
    specialists = specialists or {}

    def checkpoint_for(profile: str) -> Path:
        return specialists.get(profile) or resolve_unet_shape_checkpoint(profile, fallback=default_checkpoint)

    ok = 0
    for i, src in enumerate(paths, 1):
        stem = src.stem
        print(f"[UNET-Shape] ({i}/{len(paths)}) {src.name}")
        audit_path = audit_dir / f"{stem}.json"
        audit = {"image": src.name, "requested_mode": morphology, "status": "failed"}
        try:
            from contour.inference.gap_detector import classify_morphology

            bgr = load_bgr(src)
            if bgr is None:
                raise ValueError("Unreadable input image.")
            seg_mask = _load_segmentation_mask(input_dir, stem)
            partial = extract_partial_mask(bgr, threshold=white_thresh, preserve_components=True)
            if seg_mask is not None and seg_mask.shape == partial.shape:
                from contour.inference.mask_refine import _clip_to_segmentation_roi

                partial = _clip_to_segmentation_roi(partial > 0, seg_mask, dilate_px=3).astype(np.uint8) * 255
            visible = partial > 0
            if not visible.any():
                raise ValueError("No visible leaf tissue detected.")

            def reconstruct(ckpt: Path, profile: str, *, legacy: bool = False) -> dict:
                result = reconstruct_mask(
                    bgr, cache.get(ckpt), device, img_size=img_size, threshold=threshold,
                    white_thresh=white_thresh, refine=refine, bridge_max_growth=bridge_max_growth,
                    morphology=profile, seg_mask=seg_mask if legacy else None,
                    visible_mask=None if legacy else partial,
                )
                if result is None:
                    raise ValueError("No visible leaf tissue detected by reconstruction.")
                return result

            entry = reference_entries.get(stem, {})
            reference = None
            exclusions = np.zeros_like(visible)
            ckpt = None
            if entry and reference_manifest is not None:
                reference, exclusions, reference_audit = apply_reference(
                    visible, entry, reference_manifest.parent
                )
                audit.update(reference_audit)
            if reference is not None:
                result = {"mask": reference, "partial_mask": partial, "morphology": "reference"}
                audit.update(
                    selection="reference",
                    selection_reasons=["registered_intact_reference_supplied"],
                )
            elif morphology == "auto":
                paths_by_profile = {
                    profile: checkpoint_for(profile) for profile in SPECIALISTS
                }
                available = {
                    p: f for p, f in paths_by_profile.items()
                    if f.is_file() and f.resolve() != default_checkpoint.resolve()
                }
                if not available:
                    legacy_partial = extract_partial_mask(bgr, threshold=white_thresh)
                    profile = classify_morphology(legacy_partial)
                    ckpt = checkpoint_for(profile)
                    result = reconstruct(ckpt, "auto", legacy=True)
                    audit.update(
                        selection="legacy_fallback",
                        selection_reasons=["no_distinct_specialist_weights"],
                        review_reasons=["no_specialist_weights"],
                    )
                else:
                    candidates = {
                        "default": reconstruct(default_checkpoint, "compound"),
                        **{name: reconstruct(path, name) for name, path in available.items()},
                    }
                    key, selection = select_contour(candidates, visible)
                    result = candidates[key]
                    ckpt = default_checkpoint if key == "default" else available[key]
                    audit.update(selection=key, **selection)
            else:
                legacy_auto = morphology == "auto_legacy"
                profile = (
                    classify_morphology(extract_partial_mask(bgr, threshold=white_thresh))
                    if legacy_auto else morphology
                )
                ckpt = specialists.get(profile) or (
                    checkpoint_for(profile)
                )
                result = reconstruct(ckpt, "auto" if legacy_auto else profile, legacy=legacy_auto)
                audit.update(
                    selection="legacy" if legacy_auto else "manual",
                    selection_reasons=(
                        [f"visible_morphology_classifier_selected_{profile}"]
                        if legacy_auto
                        else [f"fixed_mode_requested_{profile}"]
                    ),
                )

            partial_bool = result["partial_mask"] > 0
            leaf_bool = np.asarray(result["mask"], dtype=bool)
            if audit["selection"] not in ("legacy", "legacy_fallback"):
                leaf_bool = leaf_bool | visible
            leaf_bool = leaf_bool & ~exclusions
            overlay = overlay_leaf(bgr, leaf_bool, raw_bool=partial_bool & ~exclusions)
            if not cv2.imwrite(str(mask_dir / f"{stem}_leaf_mask.png"), leaf_bool.astype(np.uint8) * 255):
                raise OSError("Could not write contour mask.")
            if not cv2.imwrite(
                str(overlays_dir / f"{stem}_leaf_overlay.jpg"), overlay,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            ):
                raise OSError("Could not write contour overlay.")
            exclusion_path = exclusions_dir / f"{stem}_exclude.png"
            if exclusions.any():
                if not cv2.imwrite(str(exclusion_path), exclusions.astype(np.uint8) * 255):
                    raise OSError("Could not write exclusion mask.")
            else:
                exclusion_path.unlink(missing_ok=True)
            audit.update(status="ok", morphology=result["morphology"],
                         checkpoint=str(ckpt.resolve()) if ckpt is not None else None)
            print(f"  selection={audit['selection']}  morphology={result['morphology']}")
            if audit.get("review_reasons"):
                print("  [review] " + ", ".join(audit["review_reasons"]))
            ok += 1
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            audit["error"] = str(exc)
            print(f"  [error] {exc}")
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"[UNET-Shape] Done: {ok}/{len(paths)} -> {output_dir}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="UNET shape completion batch for Herbivora GUI")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_UNET_SHAPE_MODEL),
    )
    parser.add_argument(
        "--config",
        default="contour/configs/config_train_f2lsm.yaml",
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--file", default=None)
    parser.add_argument(
        "--morphology",
        default="auto",
        choices=CONTOUR_MODES,
        help="Leaf profile; auto compares available specialists; auto_legacy classifies the partial mask.",
    )
    parser.add_argument("--reference-manifest", type=Path, help="Per-crop reference landmarks and exclusions, JSON schema 1.")
    parser.add_argument("--specialist", action="append", default=[], metavar="PROFILE=PATH",
                        help="Override the checkpoint for a profile; repeat for each specialist.")
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Disable morphology-aware post-refinement (serrated/lobed bridge).",
    )
    args = parser.parse_args()

    specialists = {}
    for item in args.specialist:
        profile, sep, path = item.partition("=")
        if not sep or profile not in SPECIALISTS or not Path(path).is_file():
            parser.error(f"Invalid specialist checkpoint: {item}")
        specialists[profile] = Path(path)
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file() and args.reference_manifest is None:
        # Fall back to default / specialist if the explicit path is missing.
        ckpt = resolve_unet_shape_checkpoint(args.morphology, fallback=DEFAULT_UNET_SHAPE_MODEL)
    if not ckpt.is_file():
        print(f"ERROR: UNET checkpoint not found: {args.checkpoint}")
        print("Download models with: python download_models.py")
        return 1

    cfg_path = Path(args.config)
    cfg: dict = {}
    if cfg_path.is_file():
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    infer = cfg.get("inference", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    encoder = model_cfg.get("encoder", "resnet34")

    print(f"[UNET-Shape] morphology={args.morphology}  default_ckpt={ckpt.name}")
    n_masks = process_folder(
        Path(args.input),
        Path(args.output),
        default_checkpoint=ckpt,
        encoder=encoder,
        device=device,
        img_size=int(data_cfg.get("image_size", 512)),
        threshold=float(infer.get("threshold", 0.5)),
        white_thresh=int(infer.get("white_thresh", 240)),
        refine=bool(infer.get("refine", True)) and not args.no_refine,
        bridge_max_growth=float(infer.get("bridge_max_growth", 0.08)),
        morphology=args.morphology,
        file=args.file,
        reference_manifest=args.reference_manifest,
        specialists=specialists,
    )
    if n_masks == 0:
        print("[UNET-Shape] ERROR: no leaf masks were produced.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
