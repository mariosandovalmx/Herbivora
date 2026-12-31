"""Inventory, metadata, masks, splits, synthetic data, and leakage checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .annotations import class_pixel_counts, load_annotation, load_rgb, rasterize_annotation, save_mask
from .constants import PENDING
from .errors import PipelineStop
from .hashing import dihedral_hashes, file_sha256, min_distance_block
from .io_utils import read_csv, sha256_file, write_csv, write_json
from .metadata import (
    METADATA_FIELDS,
    assert_external_is_separate,
    blank_metadata_row,
    read_metadata,
    validate_metadata_rows,
    write_metadata_template,
)
from .constants import FRASS_ID, LAMINA_ID, MARGINAL_ID, NECROSIS_ID, UNDAMAGED_ID
from .splits import assign_group_splits, check_flavia_count, leakage_problems
from .synthetic import generate_variant, make_rng, save_rgb

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
EXCLUSION_FIELDS = ["image_path", "reason"]
LEAF_FIELDS = [
    "record_id",
    "image_id",
    "source_dataset",
    "leaf_id",
    "raw_leaf_id",
    "group_id",
    "raw_group_id",
    "species",
    "plant_id",
    "session_id",
    "split",
    "split_role",
    "image_path",
    "mask_path",
    "annotation_path",
    "has_human_frass",
    "damage_pixels",
    "frass_pixels",
    "undamaged_pixels",
]
SYNTHETIC_FIELDS = LEAF_FIELDS + [
    "parent_leaf_id",
    "variant_index",
    "sha256",
    "generator_seed",
    "parameters_json",
    "frass_origin",
]


def _active_sources(config):
    omitted = set(config.get("omitted_sources", []))
    note = str(config.get("omitted_sources_decision_note", "")).strip()
    if omitted and len(note) < 20:
        raise PipelineStop("Omitting a source requires omitted_sources_decision_note of at least 20 characters.")
    active = []
    for source in config.get("sources", []):
        if source["name"] in omitted:
            continue
        path = str(source.get("path", PENDING)).strip()
        if path == "" or path == PENDING:
            raise PipelineStop(f"Source {source['name']} is PENDING. Set its path or omit it with a written decision.")
        resolved = Path(path)
        if not resolved.is_dir():
            raise PipelineStop(f"Source directory does not exist: {resolved}")
        active.append({**source, "path": resolved.resolve()})
    if not active:
        raise PipelineStop("No active data sources remain.")
    return active


def _images_in(root):
    found = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if "output" in {part.lower() for part in path.parts}:
            continue
        found.append(path.resolve())
    return sorted(found)


def _annotation_for(image_path):
    matches = sorted(image_path.parent.glob(image_path.stem + ".json"))
    if len(matches) == 1:
        return matches[0]
    return matches


def discover_sources(config, output_dir):
    audit = output_dir / "audit"
    discovered = []
    template = []
    review = []
    for source in _active_sources(config):
        for image_path in _images_in(source["path"]):
            discovered.append(
                {
                    "source_dataset": source["name"],
                    "kind": source["kind"],
                    "image_path": str(image_path),
                }
            )
            annotation = _annotation_for(image_path)
            if source["kind"] == "flavia":
                template.append(
                    blank_metadata_row(
                        image_id=f"{source['name']}::{image_path.stem}",
                        source_dataset=source["name"],
                        leaf_id=image_path.stem,
                        image_path=str(image_path),
                        annotation_path="",
                        split_role="trainable",
                    )
                )
            elif isinstance(annotation, list):
                review.append(
                    {
                        "source_dataset": source["name"],
                        "image_path": str(image_path),
                        "reason": "no JSON" if not annotation else "more than one JSON",
                    }
                )
            else:
                role = "locked_external" if source["kind"] == "locked_external" else "trainable"
                template.append(
                    blank_metadata_row(
                        image_id=f"{source['name']}::{image_path.stem}",
                        source_dataset=source["name"],
                        leaf_id=image_path.stem,
                        image_path=str(image_path),
                        annotation_path=str(annotation),
                        split_role=role,
                    )
                )
    write_csv(audit / "discovered_images.csv", discovered, ["source_dataset", "kind", "image_path"])
    write_csv(audit / "needs_review.csv", review, ["source_dataset", "image_path", "reason"])
    write_metadata_template(audit / "metadata_template.csv", template)
    write_json(
        audit / "discovery_summary.json",
        {
            "n_images": len(discovered),
            "n_template_rows": len(template),
            "n_needs_review": len(review),
            "status": "TEMPLATE_ONLY",
        },
    )
    return audit / "metadata_template.csv"


def _read_exclusions(path):
    if not path.is_file():
        return []
    rows, fields = read_csv(path)
    if fields != EXCLUSION_FIELDS and not set(EXCLUSION_FIELDS).issubset(fields):
        raise PipelineStop("Exclusion CSV must contain image_path and reason.")
    for row in rows:
        if len(str(row.get("reason", "")).strip()) < 5:
            raise PipelineStop(f"Exclusion reason is missing for {row.get('image_path')}.")
    return rows


def validate_metadata(config, output_dir):
    metadata_path = output_dir / "audit" / "metadata.csv"
    if not metadata_path.is_file():
        raise PipelineStop(
            "Copy audit/metadata_template.csv to audit/metadata.csv and complete every PENDING cell first."
        )
    discovered, _fields = read_csv(output_dir / "audit" / "discovered_images.csv")
    review_path = output_dir / "audit" / "needs_review.csv"
    review = read_csv(review_path)[0] if review_path.is_file() else []
    exclusions = _read_exclusions(output_dir / "audit" / "exclusions.csv")
    excluded = {str(Path(row["image_path"]).resolve()) for row in exclusions}
    discovered_paths = {str(Path(row["image_path"]).resolve()) for row in discovered}
    missing_decisions = sorted(
        path for path in {str(Path(row["image_path"]).resolve()) for row in review} if path not in excluded
    )
    if missing_decisions:
        raise PipelineStop(
            "Images without a usable annotation remain. Annotate them or add exclusions.csv with a reason.",
            report={"needs_decision": missing_decisions[:50], "n": len(missing_decisions)},
        )
    rows = read_metadata(metadata_path)
    flavia_name = _source_name(config, "flavia")
    accepted = validate_metadata_rows(rows, flavia_source_name=flavia_name)
    assert_external_is_separate(accepted)
    metadata_paths = {str(Path(row["image_path"]).resolve()) for row in accepted}
    unknown = sorted(metadata_paths - discovered_paths)
    if unknown:
        raise PipelineStop("Metadata contains images that were not discovered.", report={"paths": unknown[:50]})
    uncovered = sorted(discovered_paths - metadata_paths - excluded)
    if uncovered:
        raise PipelineStop(
            "Discovered images are neither in metadata nor in exclusions.csv.",
            report={"paths": uncovered[:50], "n": len(uncovered)},
        )
    _check_expected_counts(config, accepted)
    write_json(output_dir / "audit" / "metadata_validation.json", {"status": "PASS", "n_rows": len(accepted)})
    return accepted


def _source_name(config, kind):
    names = [source["name"] for source in config.get("sources", []) if source.get("kind") == kind]
    if len(names) != 1 and kind == "flavia":
        raise PipelineStop("Exactly one source must have kind flavia.")
    return names[0] if names else None


def _check_expected_counts(config, rows):
    flavia_name = _source_name(config, "flavia")
    flavia_rows = [row for row in rows if row["source_dataset"] == flavia_name]
    check_flavia_count(
        len(flavia_rows),
        int(config["flavia"]["expected_leaves"]),
        bool(config["flavia"]["allow_unexpected_count"]),
        config["flavia"].get("unexpected_count_decision_note", ""),
    )
    external = [row for row in rows if row["split_role"] == "locked_external"]
    expected_external = int(config["external"]["expected_images"])
    if len(external) != expected_external and not config["external"]["allow_unexpected_count"]:
        raise PipelineStop(
            f"Locked external image count is {len(external)}, not {expected_external}. "
            "Do not drop benchmark images silently."
        )
    if len(external) != expected_external and len(str(config["external"].get("unexpected_count_decision_note", "")).strip()) < 20:
        raise PipelineStop("Changing the external count requires unexpected_count_decision_note.")


def audit_annotations(config, output_dir):
    rows = validate_metadata(config, output_dir)
    flavia_name = _source_name(config, "flavia")
    aliases = {str(key).lower(): value for key, value in config["annotations"]["label_aliases"].items()}
    draw_order = list(config["annotations"]["draw_order"])
    reports = []
    failures = []
    for row in tqdm(rows, desc="audit annotations"):
        if row["source_dataset"] == flavia_name:
            continue
        image_path = Path(row["image_path"])
        try:
            image = load_rgb(image_path)
            annotation = load_annotation(row["annotation_path"])
            mask, overwritten = rasterize_annotation(annotation, image.shape[0], image.shape[1], aliases, draw_order)
            mask_path = output_dir / "audit" / "masks" / row["source_dataset"] / f"{row['image_id']}.png"
            save_mask(mask_path, mask)
            counts = class_pixel_counts(mask)
            reports.append(
                {
                    "image_id": row["image_id"],
                    "mask_path": str(mask_path),
                    "overwritten_pixels": overwritten,
                    "damage_pixels": counts[str(MARGINAL_ID)] + counts[str(LAMINA_ID)],
                    "marginal_pixels": counts[str(MARGINAL_ID)],
                    "lamina_pixels": counts[str(LAMINA_ID)],
                    "necrosis_pixels": counts[str(NECROSIS_ID)],
                    "frass_pixels": counts[str(FRASS_ID)],
                    "undamaged_pixels": counts[str(UNDAMAGED_ID)],
                    "status": "PASS",
                }
            )
        except (PipelineStop, OSError, ValueError) as exc:
            failures.append({"image_id": row["image_id"], "image_path": str(image_path), "error": str(exc)})
    write_csv(
        output_dir / "audit" / "annotation_report.csv",
        reports,
        [
            "image_id",
            "mask_path",
            "overwritten_pixels",
            "damage_pixels",
            "marginal_pixels",
            "lamina_pixels",
            "necrosis_pixels",
            "frass_pixels",
            "undamaged_pixels",
            "status",
        ],
    )
    write_csv(output_dir / "audit" / "annotation_failures.csv", failures, ["image_id", "image_path", "error"])
    if failures:
        raise PipelineStop(
            "Annotation audit failed. No split or training was started.",
            report={"n_failures": len(failures)},
        )
    write_json(output_dir / "audit" / "annotation_audit.json", {"status": "PASS", "n_masks": len(reports)})
    return reports


def _qualified(source, value):
    return f"{source}::{value}"


def make_splits(config, output_dir):
    rows = validate_metadata(config, output_dir)
    report_rows, _fields = read_csv(output_dir / "audit" / "annotation_report.csv")
    masks = {row["image_id"]: row for row in report_rows}
    flavia_name = _source_name(config, "flavia")
    flavia = [row for row in rows if row["source_dataset"] == flavia_name]
    real = [row for row in rows if row["split_role"] == "trainable" and row["source_dataset"] != flavia_name]
    external = [row for row in rows if row["split_role"] == "locked_external"]
    if not real:
        raise PipelineStop("No trainable real annotations are available.")
    flavia_assignment = assign_group_splits(
        [
            {"group_id": _qualified(row["source_dataset"], row["leaf_id"]), "n_images": 1, "has_frass": False}
            for row in flavia
        ],
        seed=int(config["seed"]),
        min_frass_groups_per_split=0,
    )
    real_groups = {}
    for row in real:
        mask = masks.get(row["image_id"])
        if mask is None:
            raise PipelineStop(f"No audited mask for {row['image_id']}. Run audit-annotations first.")
        group_id = _qualified(row["source_dataset"], row["group_id"])
        bucket = real_groups.setdefault(
            group_id,
            {"group_id": group_id, "n_images": 0, "has_frass": False, "species": row["species"]},
        )
        bucket["n_images"] += 1
        bucket["has_frass"] = bucket["has_frass"] or int(mask["frass_pixels"]) > 0
    real_assignment = assign_group_splits(
        list(real_groups.values()),
        seed=int(config["seed"]) + 1,
        min_frass_groups_per_split=1,
    )
    leaf_rows = []
    leaf_rows.extend(_materialize_rows(flavia, flavia_assignment, masks, synthetic=True))
    leaf_rows.extend(_materialize_rows(real, real_assignment, masks, synthetic=False))
    external_rows = _materialize_rows(external, {}, masks, synthetic=False, fixed_split="external")
    write_csv(output_dir / "manifests" / "leaf_split_manifest.csv", leaf_rows, LEAF_FIELDS)
    write_csv(output_dir / "manifests" / "external_manifest.csv", external_rows, LEAF_FIELDS)
    real_rows = [row for row in leaf_rows if row["source_dataset"] != flavia_name]
    summary = {
        "flavia": _summary(leaf_rows, flavia_name),
        "real": _summary(real_rows, None),
        "real_species_total": len({row["species"] for row in real_rows}),
        "external_n": len(external_rows),
        "status": "SPLIT_BEFORE_SYNTHETIC",
    }
    write_json(output_dir / "manifests" / "split_summary.json", summary)
    manifest_path = output_dir / "manifests" / "leaf_split_manifest.csv"
    summary["manifest_sha256"] = sha256_file(manifest_path)
    write_json(output_dir / "manifests" / "split_summary.json", summary)
    (output_dir / "locks").mkdir(parents=True, exist_ok=True)
    (output_dir / "locks" / "split_manifest_sha256.txt").write_text(summary["manifest_sha256"] + "\n", encoding="utf-8")
    return summary


def _materialize_rows(rows, assignment, masks, synthetic, fixed_split=None):
    output = []
    for row in rows:
        group_key = _qualified(row["source_dataset"], row["leaf_id"] if synthetic else row["group_id"])
        split = fixed_split if fixed_split else assignment[group_key]
        mask = masks.get(row["image_id"], {})
        output.append(
            {
                "record_id": row["image_id"],
                "image_id": row["image_id"],
                "source_dataset": row["source_dataset"],
                "leaf_id": _qualified(row["source_dataset"], row["leaf_id"]),
                "raw_leaf_id": row["leaf_id"],
                "group_id": _qualified(row["source_dataset"], row["group_id"]),
                "raw_group_id": row["group_id"],
                "species": row["species"],
                "plant_id": row["plant_id"],
                "session_id": row["session_id"],
                "split": split,
                "split_role": row["split_role"],
                "image_path": str(Path(row["image_path"]).resolve()),
                "mask_path": mask.get("mask_path", ""),
                "annotation_path": row.get("annotation_path", ""),
                "has_human_frass": int(mask.get("frass_pixels", 0) or 0) > 0,
                "damage_pixels": mask.get("damage_pixels", ""),
                "frass_pixels": mask.get("frass_pixels", ""),
                "undamaged_pixels": mask.get("undamaged_pixels", ""),
            }
        )
    return output


def _summary(rows, source_name):
    selected = rows if source_name is None else [row for row in rows if row["source_dataset"] == source_name]
    summary = {}
    for split in ("train", "val", "test"):
        part = [row for row in selected if row["split"] == split]
        summary[split] = {
            "n_records": len(part),
            "n_groups": len({row["group_id"] for row in part}),
            "n_species": len({row["species"] for row in part}),
            "n_frass_records": sum(str(row["has_human_frass"]) == "True" for row in part),
        }
    return summary


def generate_synthetic(config, output_dir):
    split_hash_path = output_dir / "locks" / "split_manifest_sha256.txt"
    if not split_hash_path.is_file():
        raise PipelineStop("Create the leaf split before generating synthetic variants.")
    rows, _fields = read_csv(output_dir / "manifests" / "leaf_split_manifest.csv")
    flavia_name = _source_name(config, "flavia")
    parents = [row for row in rows if row["source_dataset"] == flavia_name]
    if not parents:
        raise PipelineStop("The leaf manifest has no Flavia rows.")
    current_hash = sha256_file(output_dir / "manifests" / "leaf_split_manifest.csv")
    saved_hash = split_hash_path.read_text(encoding="utf-8").strip()
    if current_hash != saved_hash:
        raise PipelineStop("The leaf split changed after it was locked. Create the split again.")
    settings = config["synthetic"]
    variants = []
    failures = []
    for parent in tqdm(parents, desc="synthetic variants"):
        image = load_rgb(parent["image_path"])
        for variant_index in range(int(settings["variants_per_leaf"])):
            done = False
            last_error = "no attempt was made"
            for attempt in range(int(settings["max_attempts"])):
                rng = make_rng(config["seed"], parent["leaf_id"], variant_index, attempt)
                try:
                    variant_image, mask, info = generate_variant(image, rng, settings)
                except PipelineStop as exc:
                    last_error = str(exc)
                    continue
                record_id = f"{parent['record_id']}__v{variant_index:02d}"
                image_path = output_dir / "synthetic" / parent["split"] / "images" / f"{record_id}.png"
                mask_path = output_dir / "synthetic" / parent["split"] / "masks" / f"{record_id}.png"
                save_rgb(image_path, variant_image)
                save_mask(mask_path, mask)
                variants.append(
                    {
                        **parent,
                        "record_id": record_id,
                        "image_path": str(image_path),
                        "mask_path": str(mask_path),
                        "parent_leaf_id": parent["leaf_id"],
                        "variant_index": variant_index,
                        "sha256": file_sha256(image_path),
                        "generator_seed": int(config["seed"]),
                        "parameters_json": json.dumps(info, sort_keys=True),
                        "frass_origin": "synthetic",
                        "has_human_frass": False,
                        "damage_pixels": info["damage_pixels"],
                        "frass_pixels": info["frass_pixels"],
                        "undamaged_pixels": info["undamaged_pixels"],
                    }
                )
                done = True
                break
            if not done:
                failures.append({"leaf_id": parent["leaf_id"], "variant_index": variant_index, "error": last_error})
    write_csv(output_dir / "manifests" / "synthetic_manifest.csv", variants, SYNTHETIC_FIELDS)
    write_csv(output_dir / "audit" / "synthetic_failures.csv", failures, ["leaf_id", "variant_index", "error"])
    if failures:
        raise PipelineStop(
            "Synthetic generation failed for one or more leaves. No training was started.",
            report={"n_failures": len(failures)},
        )
    expected = len(parents) * int(settings["variants_per_leaf"])
    if len(variants) != expected:
        raise PipelineStop(f"Expected {expected} variants but wrote {len(variants)}.")
    return len(variants)


def _hash_records(rows, kind):
    output = []
    hashes = []
    for row in tqdm(rows, desc=f"hash {kind}"):
        digest = row.get("sha256") or file_sha256(row["image_path"])
        fingerprint = dihedral_hashes(load_rgb(row["image_path"]))
        hashes.append(fingerprint)
        output.append(
            {
                "record_id": row["record_id"],
                "split": row["split"],
                "leaf_id": row["leaf_id"],
                "group_id": row["group_id"],
                "parent_leaf_id": row.get("parent_leaf_id") or row["leaf_id"],
                "sha256": digest,
                "image_path": row["image_path"],
            }
        )
    return output, np.vstack(hashes) if hashes else np.zeros((0, 8), dtype=np.uint64)


def audit_leakage(config, output_dir):
    required = [
        output_dir / "manifests" / "synthetic_manifest.csv",
        output_dir / "manifests" / "leaf_split_manifest.csv",
        output_dir / "manifests" / "external_manifest.csv",
        output_dir / "locks" / "split_manifest_sha256.txt",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise PipelineStop("Leakage audit is missing inputs from the preceding commands.", report={"missing": missing})
    synthetic, _fields = read_csv(output_dir / "manifests" / "synthetic_manifest.csv")
    leaves, _fields = read_csv(output_dir / "manifests" / "leaf_split_manifest.csv")
    external, _fields = read_csv(output_dir / "manifests" / "external_manifest.csv")
    real = [row for row in leaves if row["mask_path"]]
    flavia_parents = [row for row in leaves if not row["mask_path"]]
    records = []
    hash_blocks = []
    for kind, rows in (
        ("flavia_parent", flavia_parents),
        ("synthetic", synthetic),
        ("real", real),
        ("external", external),
    ):
        hashed, matrix = _hash_records(rows, kind)
        records.extend(hashed)
        hash_blocks.append(matrix)
    if hash_blocks:
        np.save(output_dir / "audit" / "dihedral_hashes.npy", np.vstack(hash_blocks))
    distances = []
    split_rows = {}
    split_hashes = {}
    cursor = 0
    combined = np.vstack(hash_blocks) if hash_blocks else np.zeros((0, 8), dtype=np.uint64)
    for record, fingerprint in zip(records, combined):
        split_rows.setdefault(record["split"], []).append(record)
        split_hashes.setdefault(record["split"], []).append(fingerprint)
        cursor += 1
    for left_name, right_name in (("train", "val"), ("train", "test"), ("val", "test"), ("train", "external"), ("val", "external"), ("test", "external")):
        if left_name not in split_hashes or right_name not in split_hashes:
            continue
        left = np.vstack(split_hashes[left_name])
        right = np.vstack(split_hashes[right_name])
        matrix = min_distance_block(left, right, block_size=int(config["audit"]["hash_block_size"]))
        threshold = int(config["audit"]["near_duplicate_hamming"])
        hits = np.argwhere(matrix <= threshold)
        for left_index, right_index in hits.tolist():
            distances.append(
                {
                    "left_id": split_rows[left_name][left_index]["record_id"],
                    "right_id": split_rows[right_name][right_index]["record_id"],
                    "distance": int(matrix[left_index, right_index]),
                }
            )
    problems = leakage_problems(records, int(config["audit"]["near_duplicate_hamming"]), distances)
    review_path = output_dir / "audit" / "near_duplicate_review.csv"
    if review_path.is_file():
        if not config["audit"].get("accept_reviewed_near_duplicates", False):
            raise PipelineStop(
                "near_duplicate_review.csv exists, but accept_reviewed_near_duplicates is false. "
                "Exact duplicates cannot be waived by editing the audit output."
            )
        problems = _apply_near_duplicate_reviews(problems, read_csv(review_path)[0])
    normalized = {}
    for record in records:
        stem = _normalize_stem(record["image_path"])
        normalized.setdefault(stem, []).append(record)
    for stem, items in normalized.items():
        roles = {item["split"] for item in items}
        if "external" in roles and len(roles) > 1:
            problems.append({"type": "external_filename_overlap", "stem": stem, "splits": sorted(roles)})
    status = "PASS" if not problems else "FAIL"
    payload = {"status": status, "n_records": len(records), "n_problems": len(problems), "problems": problems[:200]}
    write_json(output_dir / "locks" / "leakage_audit.json", payload)
    if status != "PASS":
        raise PipelineStop("Leakage audit failed. Training remains blocked.", report={"n_problems": len(problems)})
    manifest_hash = (output_dir / "locks" / "split_manifest_sha256.txt").read_text(encoding="utf-8").strip()
    (output_dir / "locks" / "training_manifest_sha256.txt").write_text(manifest_hash + "\n", encoding="utf-8")
    return payload


def apply_metadata_map(output_dir, map_path):
    """Fill PENDING metadata cells from a user-written map. Never overwrite a conflicting value."""
    metadata_path = output_dir / "audit" / "metadata.csv"
    if not metadata_path.is_file():
        template = output_dir / "audit" / "metadata_template.csv"
        if not template.is_file():
            raise PipelineStop("Run inventory before applying a metadata map.")
        metadata_path.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    rows = read_metadata(metadata_path)
    mapping, _fields = read_csv(map_path)
    by_id = {}
    for item in mapping:
        image_id = str(item.get("image_id", "")).strip()
        if not image_id or image_id in by_id:
            raise PipelineStop("The metadata map needs unique image_id values.")
        by_id[image_id] = item
    fields = ["species", "plant_id", "session_id", "group_id", "use_authorized", "notes"]
    for row in rows:
        item = by_id.get(row["image_id"])
        if item is None:
            continue
        for field in fields:
            incoming = str(item.get(field, "")).strip()
            if incoming == "":
                continue
            current = str(row.get(field, "")).strip()
            if current not in ("", PENDING) and current != incoming:
                raise PipelineStop(f"Metadata map conflicts with {row['image_id']} field {field}.")
            row[field] = incoming
    write_metadata_template(metadata_path, rows)
    return metadata_path


def _apply_near_duplicate_reviews(problems, reviews):
    accepted = set()
    for review in reviews:
        reason = str(review.get("reason", "")).strip()
        if len(reason) < 20:
            raise PipelineStop("A near-duplicate review needs a reason of at least 20 characters.")
        if review.get("type", "near_duplicate_across_splits") != "near_duplicate_across_splits":
            raise PipelineStop("Only near-duplicate pairs can be reviewed. Exact leakage cannot be waived.")
        accepted.add(frozenset((str(review["left_id"]), str(review["right_id"]))))
    retained = []
    for problem in problems:
        if problem.get("type") != "near_duplicate_across_splits":
            retained.append(problem)
            continue
        pair = frozenset((str(problem["left_id"]), str(problem["right_id"])))
        if pair not in accepted:
            retained.append(problem)
    return retained


def _normalize_stem(path):
    stem = Path(path).stem.lower()
    return "".join(character if character.isalnum() else "_" for character in stem)
