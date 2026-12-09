"""Audit recovered contour records without attributing them to a published checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


def inventory(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: empty contour manifest")
    key = "leaf_id" if "leaf_id" in rows[0] else "stem"
    if key not in rows[0] or any(not row[key] for row in rows):
        raise ValueError(f"{path}: original leaf identifier is required.")
    membership = defaultdict(set)
    for row in rows:
        if row.get("split"):
            membership[row[key]].add(row["split"])
    return {
        "path": str(path),
        "pairs": len(rows),
        "unique_declared_leaf_ids": len({row[key] for row in rows}),
        "recorded_split_counts": dict(Counter(row.get("split") or "unrecorded" for row in rows)),
        "leaf_ids_in_multiple_recorded_splits": sorted(k for k, s in membership.items() if len(s) > 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archives = []
    for path in args.archive:
        with ZipFile(path) as archive:
            files = [member for member in archive.infolist() if not member.is_dir()]
        archives.append({
            "path": str(path), "files": len(files),
            "file_extensions": dict(Counter(Path(member.filename).suffix.lower() for member in files)),
            "manifest_files": [member.filename for member in files if "manifest" in Path(member.filename).name.lower()],
        })
    report = {
        "scope": "Recovered files only. Neither checkpoints nor inventories identify the exact run behind a manuscript value.",
        "manifests": [inventory(path) for path in args.manifest],
        "archives": archives,
        "sources": [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in args.source
        ],
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
