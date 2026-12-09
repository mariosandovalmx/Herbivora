"""Manifest validation, path handling, and grouped holdout checks."""

import hashlib
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

from jsonschema import Draft202012Validator
from PIL import Image


class BenchError(ValueError):
    """A manifest, benchmark input, or artifact does not meet the protocol."""


def load_manifest(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise BenchError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise BenchError(f"non-JSON number: {value}")

    try:
        schema = json.loads(Path(__file__).with_name("manifest.schema.json").read_text(
            encoding="utf-8"
        ))
        document = json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=unique_keys,
            parse_constant=reject_constant,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise BenchError(f"cannot read {path}: {exc}") from exc
    errors = sorted(
        (error.json_path, error.message)
        for error in Draft202012Validator(schema).iter_errors(document)
    )
    if errors:
        raise BenchError("\n".join(f"{location}: {message}" for location, message in errors))
    for sample in document["samples"]:
        for leaf in sample["leaves"]:
            if "intensity_pct" in leaf and not math.isfinite(leaf["intensity_pct"]):
                raise BenchError(f"{sample['id']}: intensity_pct must be finite")
    return document


def asset_path(root, value):
    path = Path(value)
    if path.anchor:
        raise BenchError(f"artifact must be relative to the asset root: {value}")
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise BenchError(f"artifact escapes the asset root: {value}")
    return path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_image_identity(path):
    byte_digest = sha256_file(path)
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise BenchError("expected a single-frame image")
        # Use stored raster orientation, not orientation metadata.
        pixels = image.convert("RGB")
        if image.getexif().get(274, 1) != 1:
            raise BenchError("normalize EXIF orientation before inventorying images")
        dimensions = pixels.size
        pixel_digest = hashlib.sha256(struct.pack(">QQ", *dimensions))
        pixel_digest.update(pixels.tobytes())
    return byte_digest, pixel_digest.hexdigest(), dimensions


def audit_lineage(document, root):
    root = root.resolve()
    errors = []
    groups = defaultdict(lambda: defaultdict(set))
    provenance = {}
    seen_samples = set()
    assets = {}
    image_shapes = {}
    split_counts = defaultdict(int)

    def record(axis, value, sample):
        groups[(axis, value)][sample["split"]].add(sample["id"])

    def check_asset(asset, sample, role):
        name, declared = asset["path"], asset["sha256"]
        record("image_byte_sha256", declared, sample)
        try:
            path = asset_path(root, name)
            if path not in assets:
                try:
                    assets[path] = read_image_identity(path)
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    assets[path] = str(exc)
            if isinstance(assets[path], str):
                raise BenchError(assets[path])
            actual, rgb_sha256, (width, height) = assets[path]
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({
                "code": "unreadable_image", "sample": sample["id"], "role": role,
                "path": name, "detail": str(exc),
            })
            return
        record("image_byte_sha256", actual, sample)
        record("image_rgb_sha256", rgb_sha256, sample)
        if declared != actual:
            errors.append({
                "code": "sha256_mismatch", "sample": sample["id"], "role": role,
                "path": name, "declared": declared, "actual": actual,
            })
        if role == "input":
            image_shapes[sample["id"]] = (height, width)

    for sample in document["samples"]:
        sample_id = sample["id"]
        split_counts[sample["split"]] += 1
        if sample_id in seen_samples:
            errors.append({"code": "duplicate_sample_id", "sample": sample_id})
        seen_samples.add(sample_id)
        record("dataset", sample["dataset_id"], sample)
        check_asset(sample["image"], sample, "input")
        seen_leaves = set()
        for leaf in sample["leaves"]:
            leaf_id = leaf["original_leaf_id"]
            original = (leaf["source_dataset_id"], leaf["plant_id"], leaf["original"]["sha256"])
            if leaf_id in seen_leaves:
                errors.append({
                    "code": "duplicate_leaf_in_sample", "sample": sample_id, "leaf": leaf_id,
                })
            seen_leaves.add(leaf_id)
            first = provenance.setdefault(leaf_id, original)
            if first != original:
                errors.append({
                    "code": "conflicting_original_leaf_provenance", "sample": sample_id,
                    "leaf": leaf_id, "first": list(first), "conflicting": list(original),
                })
            record("dataset", leaf["source_dataset_id"], sample)
            record("plant", leaf["plant_id"], sample)
            record("original_leaf", leaf_id, sample)
            check_asset(leaf["original"], sample, f"original:{leaf_id}")

    overlaps = [
        {
            "axis": axis, "value": value,
            "splits": {split: sorted(names) for split, names in sorted(memberships.items())},
        }
        for (axis, value), memberships in sorted(groups.items())
        if len(memberships) > 1
    ]
    report = {
        "status": "failed" if errors or overlaps else "passed",
        "split_counts": dict(sorted(split_counts.items())),
        "checked_axes": ["dataset", "plant", "original_leaf", "image_byte_sha256", "image_rgb_sha256"],
        "unique_image_paths": len(assets),
        "overlaps": overlaps,
        "errors": errors,
    }
    return report, image_shapes
