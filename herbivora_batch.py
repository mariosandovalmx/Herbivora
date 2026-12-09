"""Headless entry point for reproducible Herbivora runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
import re
from time import perf_counter, sleep

from gui.paths import CONTOUR_MODES, list_images, leaf_roi_preview_dir, segmentation_dir, white_bg_dir
from gui.pipeline import (
    build_analyze_args, build_birefnet_args, build_contour_step, build_intact_args,
    copy_leaf_masks_to_segmentation, run_scale_detection,
)
from gui.state import ProjectState
from damage_classes import DAMAGE_SCHEMA, DAMAGE_SCHEMAS, LEGACY_SCHEMA

ROOT = Path(__file__).resolve().parent
BIREFNET_REVISION = "aa62cd87eafb9cc43056d08ef3615a14628b831d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Folder of photos or prepared white-background crops.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty destination; use a different folder for each run.")
    parser.add_argument("--segmentation", choices=("hybrid", "otsu", "multi", "prepared"), default="hybrid")
    parser.add_argument("--contour-mode", choices=CONTOUR_MODES, default="auto")
    parser.add_argument("--through", choices=("segmentation", "contour", "analysis"), default="analysis")
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--contour-weights", type=Path)
    parser.add_argument("--damage-weights", type=Path)
    parser.add_argument("--damage-schema", choices=DAMAGE_SCHEMAS, default=LEGACY_SCHEMA)
    parser.add_argument("--include-mines", action="store_true", help="Include mines in the damage-v2 combined endpoint.")
    parser.add_argument("--include-necrosis", action="store_true", help="Include necrosis in damage-v2 all-cause damage, not herbivory.")
    parser.add_argument("--include-tears", action="store_true", help="Include tears in damage-v2 all-cause damage, not herbivory.")
    parser.add_argument("--mobilesam-weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--birefnet-revision", default=BIREFNET_REVISION, help="Full Hub commit SHA (including model code).")
    parser.add_argument("--scale-marker-mm", type=float, help="Enable blue reference marker removal and scaling.")
    parser.add_argument("--spatial-exports", action="store_true",
                        help="Export full source-grid masks for hybrid and multi-leaf validation.")
    parser.add_argument("--crop-padding", type=float, default=0.02,
                        help="Hybrid/multi crop padding as a fraction of the largest bbox side.")
    return parser


def run(args: argparse.Namespace) -> int:
    source = args.input.resolve()
    out = args.out.resolve()
    images = list_images(source)
    if not images:
        raise ValueError(f"No images in {source}.")
    if len({p.stem.casefold() for p in images}) != len(images):
        raise ValueError("Input filenames must have unique stems.")
    if out == source or out in source.parents or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("Output must be a new or empty directory and cannot contain the input directory.")
    provided = (
        args.contour_weights, args.damage_weights, args.mobilesam_weights, args.reference_manifest,
    )
    for path in provided:
        if path is not None and not path.is_file():
            raise ValueError(f"Specified file does not exist: {path}")
    if args.scale_marker_mm is not None and not 0 < args.scale_marker_mm < float("inf"):
        raise ValueError("Scale marker diameter must be finite and positive.")
    if not re.fullmatch(r"[a-f0-9]{40}", args.birefnet_revision):
        raise ValueError("BiRefNet revision must be a full lowercase commit SHA.")
    if (args.include_mines or args.include_necrosis or args.include_tears) and args.damage_schema != DAMAGE_SCHEMA:
        raise ValueError(f"Damage inclusion flags require {DAMAGE_SCHEMA}.")
    if args.damage_schema == DAMAGE_SCHEMA and args.damage_weights is None:
        raise ValueError(f"Supply trained weights explicitly for {DAMAGE_SCHEMA}.")
    if args.spatial_exports and args.segmentation not in ("hybrid", "multi"):
        raise ValueError("--spatial-exports requires hybrid or multi segmentation.")
    if not 0 <= args.crop_padding <= 1:
        raise ValueError("Crop padding must be between 0 and 1.")
    if args.crop_padding != 0.02 and args.segmentation not in ("hybrid", "multi"):
        raise ValueError("--crop-padding requires hybrid or multi segmentation.")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")

    state = ProjectState(input_dir=str(source), output_dir=str(out))
    state.contour_morphology = args.contour_mode if args.contour_mode != "auto_legacy" else "auto"
    state.contour_legacy_auto = args.contour_mode == "auto_legacy"
    state.recon_device = args.device
    state.remove_blue = args.scale_marker_mm is not None
    state.report_area_cm2 = state.remove_blue
    if args.scale_marker_mm is not None:
        state.birefnet_known_diameter_mm = args.scale_marker_mm
        state.scale_area_cm2 = 3.141592653589793 * (args.scale_marker_mm / 20) ** 2
    for attr, value in (
        ("recon_model_unet_shape", args.contour_weights), ("damage_model", args.damage_weights),
        ("mobilesam_model", args.mobilesam_weights), ("contour_reference_manifest", args.reference_manifest),
    ):
        if value is not None:
            setattr(state, attr, str(value.resolve()))

    env = {**os.environ, "PYTHONUTF8": "1", "HERBIVORA_DEVICE": args.device,
           "HERBIVORA_BIREFNET_REVISION": args.birefnet_revision,
           "HERBIVORA_CROP_PADDING": str(args.crop_padding),
           "HERBIVORA_SPATIAL_OUTPUTS": "1" if args.spatial_exports else "0"}
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    out.mkdir(parents=True, exist_ok=True)
    log_dir = out / "logs"
    log_dir.mkdir()
    source_files = [Path(__file__), ROOT / "VERSION"] + sorted(
        p for folder in ("gui", "contour/inference", "segmentation", "damage")
        for p in (ROOT / folder).rglob("*")
        if p.suffix in (".py", ".yaml") and "hf_cache" not in p.parts
    ) + [ROOT / f for f in ("analyze_leaves.py", "damage_classes.py", "image_io.py", "model.py", "scale_detect.py")]
    model_paths = {
        *list((ROOT / "models").glob("*.pth")), Path(state.damage_model),
        Path(state.recon_model_unet_shape), Path(state.mobilesam_model),
    }
    packages = {}
    for package in ("torch", "torchvision", "transformers", "numpy", "opencv-python",
                    "opencv-python-headless", "pillow", "segmentation-models-pytorch"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    manifest = {
        "schema_version": 1,
        "software_version": (ROOT / "VERSION").read_text(encoding="utf-8").strip(),
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_files},
        "requested": vars(args), "packages": packages,
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "logical_cpus": os.cpu_count(), "python": sys.version},
        "input_sha256": {p.name: sha256(p) for p in images},
        "model_sha256": {str(p): sha256(p) for p in sorted(model_paths) if p.is_file()},
        "reference_manifest_sha256": sha256(args.reference_manifest) if args.reference_manifest else None,
        "timing_scope": "Wall time per process including startup, loading, I/O and possible downloads; excludes human intervention.",
        "stages": [], "status": "running",
    }
    if args.reference_manifest:
        from contour.inference.reference import load_manifest
        assets = set()
        for entry in load_manifest(args.reference_manifest).values():
            assets.update(spec["mask"] for spec in entry.get("references", []))
            if entry.get("exclude_mask"):
                assets.add(entry["exclude_mask"])
        manifest["reference_asset_sha256"] = {
            name: sha256(args.reference_manifest.parent / name) for name in sorted(assets)
        }
    if args.device == "cuda":
        manifest["hardware"]["gpu_name"] = torch.cuda.get_device_name()

    def save() -> None:
        temp = out / ".run_manifest.json.tmp"
        temp.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
        for attempt in range(8):
            try:
                temp.replace(out / "run_manifest.json")
                return
            except PermissionError:
                # Windows file indexers/sync clients can briefly hold the manifest.
                if attempt == 7:
                    raise
                sleep(0.1 * (attempt + 1))

    def run_stage(name: str, action, command=None) -> None:
        stage = {"name": name, "command": command, "status": "running"}
        manifest["stages"].append(stage)
        save()
        start = perf_counter()
        try:
            action()
            stage["status"] = "ok"
        except BaseException as exc:
            stage.update(status="failed", error=str(exc))
            raise
        finally:
            stage["seconds"] = round(perf_counter() - start, 6)
            print(f"{name}: {stage['seconds']:.3f}s ({stage['status']})", flush=True)
            save()

    def launch(name: str, script: Path | str, flags: list[str]) -> None:
        command = [sys.executable, "-u", str(ROOT / script), *flags]
        def action() -> None:
            with (log_dir / f"{name}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        run_stage(name, action, command)

    try:
        if args.segmentation == "prepared":
            def prepare() -> None:
                wb = white_bg_dir(out)
                wb.mkdir(parents=True)
                for image in images:
                    shutil.copy2(image, wb / image.name)
            run_stage("prepare_crops", prepare)
        elif args.segmentation == "otsu":
            launch("segmentation", "segmentation/segment_intact.py", build_intact_args(state))
        else:
            flags = build_birefnet_args(state)
            if args.segmentation == "multi":
                flags.remove("--allow-non-venv")
                script = "segmentation/birefnet_mobilesam_multi/run_multi_pipeline.py"
            else:
                script = "segmentation/birefnet_mobilesam/run_pipeline.py"
            launch("segmentation", script, flags)
        crops = list_images(white_bg_dir(out))
        manifest["crops"] = [p.name for p in crops]
        if not crops:
            raise ValueError("Segmentation produced no crops.")
        if args.segmentation == "hybrid":
            missing = sorted({p.stem for p in images} - {p.stem for p in crops})
            if missing:
                raise ValueError(f"Hybrid segmentation emitted no crop for: {', '.join(missing)}")
        initial = segmentation_dir(out) / "masks"
        if initial.is_dir():
            shutil.copytree(initial, segmentation_dir(out) / "visible_masks")
        if args.through != "segmentation":
            _, script, flags = build_contour_step(state)
            launch("contour", script, flags)
            meta = leaf_roi_preview_dir(out) / "metadata"
            contour_results = {
                p.name: json.loads((meta / f"{p.stem}.json").read_text(encoding="utf-8"))
                for p in crops if (meta / f"{p.stem}.json").is_file()
            }
            manifest["contour_results"] = contour_results
            missing = [p.name for p in crops if contour_results.get(p.name, {}).get("status") != "ok"]
            if missing:
                raise ValueError(f"Missing successful contour for: {', '.join(missing)}")
            copy_leaf_masks_to_segmentation(out, print)
            if args.through == "analysis":
                if state.remove_blue:
                    run_stage("calibration", lambda: run_scale_detection(state, print))
                flags = build_analyze_args(state)
                if args.damage_schema == DAMAGE_SCHEMA:
                    flags[flags.index("--roi-mode") + 1] = "mask"
                    flags.extend(["--damage-schema", DAMAGE_SCHEMA])
                    if args.include_mines:
                        flags.append("--include-mines")
                    if args.include_necrosis:
                        flags.append("--include-necrosis")
                    if args.include_tears:
                        flags.append("--include-tears")
                launch("analysis", "analyze_leaves.py", flags)
                results_path = out / "analyzed" / "results.csv"
                if not results_path.is_file():
                    raise ValueError(f"Analysis did not produce {results_path.name}.")
                with results_path.open(encoding="utf-8-sig", newline="") as stream:
                    measured = [row["image_name"] for row in csv.DictReader(stream)]
                manifest["measurement_rows"] = len(measured)
                missing = sorted({p.name for p in crops} - set(measured))
                if missing or len(set(measured)) != len(measured):
                    raise ValueError(f"Analysis output is incomplete or duplicated. Missing crops: {missing}")
        if args.spatial_exports:
            run_stage("spatial_exports", lambda: export_spatial_predictions(out, images, crops))
        manifest["status"] = "ok"
        return 0
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        print(f"Error: {exc}. See {log_dir}.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        return 130
    finally:
        save()


def export_spatial_predictions(out: Path, inputs: list[Path], crops: list[Path]) -> None:
    """Write all available instances as additions to the independent validation manifest."""
    import numpy as np
    from PIL import Image
    from segmentation.birefnet_mobilesam.utils.spatial_exports import restore_crop

    seg = segmentation_dir(out)
    target = out / "source_grid"
    target.mkdir()
    predictions: dict[str, list[dict]] = {p.name: [] for p in inputs}
    for crop in crops:
        stem = crop.stem
        meta = json.loads((seg / "metadata" / f"{stem}.json").read_text(encoding="utf-8"))
        row = {"id": stem}
        isolation = seg / "source_isolation" / f"{stem}.png"
        if isolation.is_file():
            row["isolation"] = isolation.relative_to(out).as_posix()
        else:
            row["failures"] = {"isolation": "Original-grid isolation mask missing."}

        def reproject(path: Path, suffix: str) -> str | None:
            if not path.is_file():
                return None
            with Image.open(path) as image:
                mask = (np.asarray(image.convert("L")) > 127).astype(np.uint8) * 255
            result = target / f"{stem}_{suffix}.png"
            Image.fromarray(restore_crop(mask, meta)).save(result)
            return result.relative_to(out).as_posix()

        roi = reproject(leaf_roi_preview_dir(out) / "masks" / f"{stem}_leaf_mask.png", "contour")
        if roi:
            row["reconstruction"] = roi
        damage = reproject(out / "analyzed" / f"{stem}_damage_mask.png", "damage_total")
        if damage:
            row["damage"] = {"reported_damage_union": damage}
        predictions[meta["source_image_name"]].append(row)
    output = {"schema_version": 1, "predictions_by_source_image": predictions,
              "grid": "EXIF-normalized original image; content outside the original segmentation crop is not reconstructed."}
    (out / "spatial_predictions.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = build_parser()
    try:
        raise SystemExit(run(parser.parse_args()))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
