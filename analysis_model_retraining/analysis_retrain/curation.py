"""Stage accepted files without rewriting the original datasets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from PIL import Image

import copy

import yaml

from .config import PACKAGE_ROOT
from .constants import REQUIRED_HUMAN_CLASSES
from .errors import PipelineStop
from .io_utils import write_csv, write_json

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
SYNTHETIC_STEM = re.compile(r"^\d+_s\d\d$")
INVALID_JP = {
    "3B6775BB-76B9-498A-A182-6FA31BD5BC98_1_105_c",
    "535E2B2D-B08F-4E77-905C-CFD73CA13B3D_1_105_c",
}
UNANNOTATED_CORNELL = {
    "PXL_20260724_043202214",
    "PXL_20260724_043601107",
    "PXL_20260724_044053087",
    "PXL_20260724_044752502",
}
ANNOTATED_MAIZE = {
    "C11-L3a",
    "C12-L3a",
    "C13-L3a",
    "C14-L3a",
    "C15-L3a",
    "doc00395420260422173617_001",
}
MISSING_MIMOSA_JSON = {
    "24_leaf_2",
    "25_leaf_1",
    "25_leaf_2",
    "41_leaf_1",
    "41_leaf_2",
    "42_leaf_1",
    "42_leaf_2",
    "43_leaf_1",
    "43_leaf_2",
    "44_leaf_1",
    "44_leaf_2",
    "45_leaf_1",
    "45_leaf_2",
}
LEGACY_GENERIC = {"damage", "damaged", "herbivory"}
FLAVIA_EXCLUSIONS = PACKAGE_ROOT / "configs" / "flavia_exclusions.csv"


_FLAVIA_EXCLUSION_CACHE = None


def load_flavia_exclusions(path=FLAVIA_EXCLUSIONS):
    """Leaf IDs removed by a written rule, not by forcing a target count."""
    global _FLAVIA_EXCLUSION_CACHE
    if _FLAVIA_EXCLUSION_CACHE is not None and Path(path) == FLAVIA_EXCLUSIONS:
        return _FLAVIA_EXCLUSION_CACHE
    exclusions = {}
    if not Path(path).is_file():
        raise PipelineStop(f"Flavia exclusion list does not exist: {path}")
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        stem, reason = line.split(",", 1)
        exclusions[stem.strip()] = reason.strip()
    if Path(path) == FLAVIA_EXCLUSIONS:
        _FLAVIA_EXCLUSION_CACHE = exclusions
    return exclusions


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return "existing"
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def _readable_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        return width >= 64 and height >= 64
    except (OSError, ValueError):
        return False


def _labels(path):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    shapes = payload.get("shapes") if isinstance(payload, dict) else None
    if not isinstance(shapes, list):
        return None
    return {str(shape.get("label", "")).strip().lower() for shape in shapes}


def _decision(source_name, path):
    stem = path.stem
    parts = {part.lower() for part in path.parts}
    if source_name == "real_white_bg" and "output" in parts:
        return "quarantine", "obsolete sample-level split copy"
    if source_name == "JP" and SYNTHETIC_STEM.match(stem):
        return "quarantine", "synthetic Flavia derivative excluded from fine-tuning"
    if source_name == "JP" and stem in INVALID_JP:
        return "quarantine", "annotation lacks undamaged tissue or uses a non-leaf label"
    if source_name == "CornellBG" and stem in UNANNOTATED_CORNELL:
        return "quarantine", "image has no human JSON"
    if source_name == "ClemenceMaiz" and stem not in ANNOTATED_MAIZE:
        return "quarantine", "scan has no human JSON"
    if source_name == "Flavia" and not _readable_image(path):
        return "exclude", "image is unreadable or smaller than 64 pixels on one side"
    flavia_rule = load_flavia_exclusions().get(stem) if source_name == "Flavia" else None
    if flavia_rule:
        return "exclude", flavia_rule
    return "stage", "accepted for inventory; six-class labels are still required for real images"


def _unstage(destination):
    if destination.exists():
        destination.unlink()
    sidecar = destination.with_suffix(".json")
    if sidecar.exists():
        sidecar.unlink()


def curate_sources(config, output_dir):
    staging_root = output_dir / "data_curated"
    rows = []
    tasks = []
    observed_labels = set()
    aliases = {str(key).lower(): value for key, value in config["annotations"]["label_aliases"].items()}
    for source in config.get("sources", []):
        root = Path(source["path"])
        if not root.is_dir():
            raise PipelineStop(f"Source directory does not exist: {root}")
        files = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
        for image_path in sorted(files):
            decision, reason = _decision(source["name"], image_path)
            staged = ""
            method = ""
            destination = staging_root / source["name"] / image_path.name
            if decision == "stage":
                method = _link(image_path, destination)
                staged = str(destination)
                annotation = image_path.with_suffix(".json")
                if annotation.is_file() and source["kind"] != "flavia":
                    _link(annotation, destination.with_suffix(".json"))
                    labels = _labels(annotation) or set()
                    canonical = {aliases.get(label, label) for label in labels}
                    observed_labels.update(canonical)
                    if source["kind"] != "locked_external" and not set(REQUIRED_HUMAN_CLASSES).issubset(canonical):
                        tasks.append(
                            {
                                "image_path": str(image_path),
                                "staged_path": staged,
                                "reason": "relabel with marginal_damage, lamina_damage, necrotic_damage, frass_or_dirt and undamaged_leaf",
                            }
                        )
                    if labels & LEGACY_GENERIC:
                        tasks.append(
                            {
                                "image_path": str(image_path),
                                "staged_path": staged,
                                "reason": "generic damage label cannot be split into marginal and lamina damage",
                            }
                        )
            else:
                _unstage(destination)
            if decision == "stage" and source["kind"] == "locked_external" and image_path.stem in MISSING_MIMOSA_JSON:
                tasks.append(
                    {
                        "image_path": str(image_path),
                        "staged_path": staged,
                        "reason": "Mimosa benchmark image has no human JSON",
                    }
                )
            rows.append(
                {
                    "source_dataset": source["name"],
                    "decision": decision,
                    "reason": reason,
                    "original_path": str(image_path.resolve()),
                    "staged_path": staged,
                    "sha256": _sha256(image_path),
                    "link_method": method,
                }
            )
    write_csv(
        output_dir / "audit" / "curation_manifest.csv",
        rows,
        ["source_dataset", "decision", "reason", "original_path", "staged_path", "sha256", "link_method"],
    )
    write_csv(output_dir / "audit" / "annotation_tasks.csv", tasks, ["image_path", "staged_path", "reason"])
    missing = [name for name in REQUIRED_HUMAN_CLASSES if name not in observed_labels]
    gate = {
        "status": "COMPLETE" if not missing and not tasks else "BLOCKED",
        "missing_classes": missing,
        "n_tasks": len(tasks),
        "observed_labels": sorted(observed_labels),
        "rule": "Do not infer marginal, lamina or necrotic labels from a generic damage polygon.",
    }
    (output_dir / "locks").mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "locks" / "annotation_gate.json", gate)
    summary = {
        "status": gate["status"],
        "n_rows": len(rows),
        "n_staged": sum(row["decision"] == "stage" for row in rows),
        "n_quarantine": sum(row["decision"] == "quarantine" for row in rows),
        "n_exclude": sum(row["decision"] == "exclude" for row in rows),
        "n_tasks": len(tasks),
        "staging_root": str(staging_root),
    }
    write_json(output_dir / "audit" / "curation_summary.json", summary)
    _write_curated_config(config, staging_root)
    return summary


def _write_curated_config(config, staging_root):
    payload = copy.deepcopy({key: value for key, value in config.items() if not str(key).startswith("_")})
    flavia_images = [
        path for path in (staging_root / "Flavia").glob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    ]
    payload["flavia"]["expected_leaves"] = len(flavia_images)
    payload["flavia"]["allow_unexpected_count"] = False
    payload["flavia"]["unexpected_count_decision_note"] = (
        "The historical pretraining cohort is 1823 leaves whose tissue covered at least 8 percent "
        "after resizing to 256 pixels. Leaves 2284 and 2543 pass that rule but fail the full-resolution "
        f"leaf-fraction gate, so this run stages {len(flavia_images)} Flavia leaves."
    )
    for source in payload["sources"]:
        source["path"] = str((staging_root / source["name"]).resolve())
    destination = PACKAGE_ROOT / "configs" / "config.curated.yaml"
    destination.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def audit_source_identities(output_dir):
    manifest_path = output_dir / "audit" / "curation_manifest.csv"
    if not manifest_path.is_file():
        raise PipelineStop("Run curate before the source leakage audit.")
    from .io_utils import read_csv

    rows, _fields = read_csv(manifest_path)
    staged = [row for row in rows if row["decision"] == "stage"]
    by_hash = {}
    by_name = {}
    problems = []
    for row in staged:
        by_hash.setdefault(row["sha256"], set()).add(row["source_dataset"])
        by_name.setdefault(Path(row["original_path"]).stem.lower(), set()).add(row["source_dataset"])
    for digest, sources in by_hash.items():
        if len(sources) > 1:
            problems.append({"type": "sha256_across_sources", "value": digest, "sources": sorted(sources)})
    for name, sources in by_name.items():
        if "Mimosa" in sources and len(sources) > 1:
            problems.append({"type": "mimosa_name_overlap", "value": name, "sources": sorted(sources)})
    report = {
        "status": "SOURCE_PASS" if not problems else "FAIL",
        "n_staged": len(staged),
        "n_problems": len(problems),
        "problems": problems[:50],
        "training_authorized": False,
    }
    write_json(output_dir / "locks" / "source_leakage_audit.json", report)
    if problems:
        raise PipelineStop("Source identity audit failed.", report={"n_problems": len(problems)})
    return report
