"""Score one or more completed contour runs against same-grid AnyLabeling polygons.

Use the *manual reconstructed reference* label for real, post-damage images.
This script does not infer a known pre-damage silhouette from these polygons.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw


def raster_reference(path: Path) -> tuple[str, np.ndarray]:
    annotation = json.loads(path.read_text(encoding="utf-8-sig"))
    size = int(annotation["imageWidth"]), int(annotation["imageHeight"])
    mask = Image.new("1", size)
    draw = ImageDraw.Draw(mask)
    for shape in annotation["shapes"]:
        if shape.get("shape_type", "polygon") == "polygon" and shape.get("label") in ("damaged", "undamaged"):
            draw.polygon([tuple(point) for point in shape["points"]], fill=1)
    reference = np.asarray(mask, dtype=bool)
    if not reference.any():
        raise ValueError(f"No annotated lamina in {path}")
    return Path(annotation.get("imagePath") or f"{path.stem}.png").stem, reference


def compare(annotation_dir: Path, runs: dict[str, Path]) -> tuple[list[dict], dict]:
    paths = sorted(annotation_dir.glob("*.json"))
    if not paths:
        raise ValueError(f"No annotations in {annotation_dir}")
    rows = []
    for path in paths:
        stem, reference = raster_reference(path)
        for label, root in runs.items():
            preview = root / "leaf_roi_preview"
            mask_path = preview / "masks" / f"{stem}_leaf_mask.png"
            record_path = preview / "metadata" / f"{stem}.json"
            record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
            row = {
                "leaf_id": stem, "run": label, "selection": record.get("selection"),
                "review_flag": bool(record.get("review_reasons")), "status": "failed",
                "iou": None, "area_error_pct": None, "fp_pixels": None, "fn_pixels": None,
            }
            if mask_path.is_file() and record.get("status") == "ok":
                with Image.open(mask_path) as image:
                    pred = np.asarray(image.convert("L")) > 127
                if pred.shape != reference.shape:
                    raise ValueError(f"{mask_path}: predictions must already be on the annotation grid.")
                row.update(
                    status="ok", iou=float(np.count_nonzero(pred & reference) / np.count_nonzero(pred | reference)),
                    area_error_pct=float(100 * (np.count_nonzero(pred) / np.count_nonzero(reference) - 1)),
                    fp_pixels=int(np.count_nonzero(pred & ~reference)),
                    fn_pixels=int(np.count_nonzero(reference & ~pred)),
                )
            rows.append(row)
    summary = {"reference": "manual reconstructed polygons, not independent intact ground truth", "runs": {}}
    for label in runs:
        sub = [row for row in rows if row["run"] == label]
        valid = [row for row in sub if row["status"] == "ok"]
        summary["runs"][label] = {
            "expected_leaves": len(sub), "successful": len(valid),
            "mean_iou_with_failures_zero": mean(row["iou"] or 0 for row in sub),
            "mean_iou_successful": mean(row["iou"] for row in valid) if valid else None,
            "mean_absolute_area_error_pct": mean(abs(row["area_error_pct"]) for row in valid) if valid else None,
            "review_flags": sum(row["review_flag"] for row in sub),
        }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=FOLDER")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for spec in args.run:
        name, sep, path = spec.partition("=")
        if not sep or not name or name in runs or not Path(path).is_dir():
            parser.error(f"Invalid or duplicate run: {spec}")
        runs[name] = Path(path)
    rows, summary = compare(args.annotations, runs)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "contour_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, indent=2) + "\n"
    with (args.out / "contour_summary.json").open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(text)


if __name__ == "__main__":
    main()
