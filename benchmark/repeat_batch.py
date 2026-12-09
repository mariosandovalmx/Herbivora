"""Repeat a frozen Herbivora command in separate output directories and summarize stage time."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New folder for all repeats.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1, help="Warm up filesystem/model caches; each run still starts a fresh process.")
    parser.add_argument("batch_args", nargs=argparse.REMAINDER, help="After --, arguments to herbivora_batch.py except --out.")
    args = parser.parse_args()
    flags = args.batch_args[1:] if args.batch_args[:1] == ["--"] else args.batch_args
    if args.repeats < 1 or args.warmups < 0 or not flags or any(
        flag == "--out" or flag.startswith("--out=") for flag in flags
    ):
        parser.error("Provide batch flags without --out and set positive repeats/nonnegative warmups.")
    args.out.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve().parents[1] / "herbivora_batch.py"
    records, stages = [], []
    for i in range(-args.warmups, args.repeats):
        run_name = f"warmup_{-i:02}" if i < 0 else f"run_{i + 1:02}"
        dest = args.out / run_name
        start = perf_counter()
        proc = subprocess.run([sys.executable, "-u", str(script), "--out", str(dest), *flags], check=False)
        total = perf_counter() - start
        file = dest / "run_manifest.json"
        manifest = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
        identity = {key: manifest.get(key) for key in
                    ("source_sha256", "input_sha256", "model_sha256", "packages", "hardware")}
        records.append({
            "run": run_name, "warmup": i < 0, "wall_seconds": total, "exit_code": proc.returncode,
            "input_images": len(manifest.get("input_sha256", {})),
            "measured_leaves": manifest.get("measurement_rows"),
            "run_fingerprint": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() if manifest else None,
        })
        for stage in manifest.get("stages", []):
            stages.append({
                "run": run_name, "warmup": i < 0, "stage": stage["name"],
                "seconds": stage.get("seconds"), "status": stage["status"],
            })
        for name, rows in (("runs.csv", records), ("stages.csv", stages)):
            if rows:
                with (args.out / name).open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    measured = [row for row in records if not row["warmup"]]
    valid_wall = [row["wall_seconds"] for row in measured if row["exit_code"] == 0]
    comparable = len({row["run_fingerprint"] for row in measured}) == 1 and len(valid_wall) == len(measured)
    report = {
        "timed_runs": len(measured), "successful_runs": len(valid_wall),
        "comparable": comparable,
        "mean_seconds_successful": mean(valid_wall) if comparable else None,
        "sd_seconds_successful": stdev(valid_wall) if comparable and len(valid_wall) >= 2 else None,
        "scope": "Process-to-process wall times. No human interaction was measured.",
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if comparable else 1


if __name__ == "__main__":
    raise SystemExit(main())
