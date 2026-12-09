"""Reproduce the exact membership of a declared contour training partition."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Partition:
    train: list[tuple[Path, Path]]
    tune: list[tuple[Path, Path]]
    tuning_leaf_ids: list[str]
    audit: dict


def load_partition(manifest: Path) -> Partition:
    """Audit preassigned variants; only train and tune masks enter loaders."""
    data = manifest.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    fields = {"split", "dataset_id", "plant_id", "original_leaf_id", "original_sha256", "damaged_mask", "intact_mask"}
    if not fields.issubset(reader.fieldnames or ()):
        raise ValueError(f"{manifest}: missing columns {sorted(fields - set(reader.fieldnames or ()))}")
    pairs = {"train": [], "tune": [], "test": []}
    leaves = {split: set() for split in pairs}
    membership: dict[tuple[str, str], str] = {}
    seen_pairs: set[tuple[Path, Path]] = set()
    counts: Counter[tuple[str, str]] = Counter()
    tuning_ids = []
    digests: dict[Path, str] = {}
    for line, row in enumerate(reader, 2):
        values = {key: (row.get(key) or "").strip() for key in fields}
        split = values["split"]
        if split not in pairs or not all(values.values()):
            raise ValueError(f"{manifest}:{line}: incomplete metadata or invalid split.")
        original = values["original_sha256"].lower()
        if len(original) != 64 or any(c not in "0123456789abcdef" for c in original):
            raise ValueError(f"{manifest}:{line}: invalid original SHA-256.")
        key = values["original_leaf_id"]
        pair = tuple((manifest.parent / values[field]).resolve() for field in ("damaged_mask", "intact_mask"))
        if pair in seen_pairs:
            raise ValueError(f"{manifest}:{line}: repeated mask pair.")
        seen_pairs.add(pair)
        mask_hashes = []
        for path in pair:
            if path not in digests:
                digests[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            mask_hashes.append(digests[path])
        for info in (("leaf", key), ("plant", values["plant_id"]), ("original", original),
                     *[("mask", digest) for digest in mask_hashes]):
            prior = membership.setdefault(info, split)
            if prior != split:
                raise ValueError(f"{manifest}:{line}: {info[0]} {info[1]} appears in both {prior} and {split}.")
        # A dataset may contribute to an internal train/tune split, but the
        # external test split must have entirely independent source datasets.
        source_split = "test" if split == "test" else "development"
        dataset_info = ("dataset", values["dataset_id"])
        if membership.setdefault(dataset_info, source_split) != source_split:
            raise ValueError(f"{manifest}:{line}: external test dataset overlaps development.")
        pairs[split].append(pair)
        leaves[split].add(key)
        counts[split, values["dataset_id"]] += 1
        if split == "tune":
            tuning_ids.append(key)
    if not pairs["train"] or not pairs["tune"]:
        raise ValueError("Both train and tune must contain at least one pair.")
    audit = {
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "pairs_by_split": {split: len(items) for split, items in pairs.items()},
        "leaves_by_split": {split: len(items) for split, items in leaves.items()},
        "pairs_by_dataset": [
            {"split": split, "dataset": dataset, "pairs": n} for (split, dataset), n in sorted(counts.items())
        ],
        "model_selection": "highest validation IoU averaged equally across original leaves",
        "hash_scope": "Exact input files and supplied original digests; non-identical derivatives require correct lineage IDs.",
    }
    return Partition(pairs["train"], pairs["tune"], tuning_ids, audit)
