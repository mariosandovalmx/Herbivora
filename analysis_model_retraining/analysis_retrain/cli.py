"""Command line entry point. Training commands are available here but are not run by installation."""

from __future__ import annotations

import argparse
import traceback

from .config import load_config, output_dir
from .errors import PipelineStop
from .evaluation import evaluate_checkpoint
from .figures import plot_learning_curve, plot_split_counts
from .io_utils import read_csv, read_json
from .curation import audit_source_identities, curate_sources
from .gates import assert_training_authorized
from .pipeline import (
    apply_metadata_map,
    audit_annotations,
    audit_leakage,
    discover_sources,
    generate_synthetic,
    make_splits,
    validate_metadata,
)
from .preflight import run_preflight
from .reporting import render_methods
from .training import _records_for, fit_stage


def _run_dir(config):
    path = output_dir(config)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _history_rows(path):
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(read_json_line(line))
    return rows


def read_json_line(line):
    import json

    return json.loads(line)


def build_parser():
    parser = argparse.ArgumentParser(description="Reproducible Analysis-model retraining")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    subparsers.add_parser("curate")
    subparsers.add_parser("audit-source-leakage")
    subparsers.add_parser("inventory")
    metadata = subparsers.add_parser("apply-metadata-map")
    metadata.add_argument("--map", required=True)
    subparsers.add_parser("validate-metadata")
    subparsers.add_parser("audit-annotations")
    subparsers.add_parser("make-splits")
    subparsers.add_parser("generate-synthetic")
    subparsers.add_parser("audit-leakage")
    train = subparsers.add_parser("train")
    train.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    subparsers.add_parser("evaluate")
    subparsers.add_parser("make-figures")
    subparsers.add_parser("write-methods")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            config = load_config(args.config) if args.config else None
            destination = None if config is None else _run_dir(config) / "audit" / "preflight.json"
            if destination is None:
                from .config import PACKAGE_ROOT

                destination = PACKAGE_ROOT / "outputs" / "preflight.json"
                destination.parent.mkdir(parents=True, exist_ok=True)
            report = run_preflight(destination)
            print(report["status"])
            return 0
        config = load_config(args.config)
        run_dir = _run_dir(config)
        if args.command == "curate":
            summary = curate_sources(config, run_dir)
            print(f"{summary['status']} staged={summary['n_staged']} tasks={summary['n_tasks']}")
        elif args.command == "audit-source-leakage":
            print(audit_source_identities(run_dir)["status"])
        elif args.command == "inventory":
            print(discover_sources(config, run_dir))
        elif args.command == "apply-metadata-map":
            print(apply_metadata_map(run_dir, args.map))
        elif args.command == "validate-metadata":
            rows = validate_metadata(config, run_dir)
            print(f"PASS {len(rows)} rows")
        elif args.command == "audit-annotations":
            rows = audit_annotations(config, run_dir)
            print(f"PASS {len(rows)} masks")
        elif args.command == "make-splits":
            summary = make_splits(config, run_dir)
            print(summary["manifest_sha256"])
        elif args.command == "generate-synthetic":
            print(generate_synthetic(config, run_dir))
        elif args.command == "audit-leakage":
            print(audit_leakage(config, run_dir)["status"])
        elif args.command == "train":
            assert_training_authorized(run_dir)
            if config["loss"]["role"] != "primary" and args.stage == "pretrain":
                raise PipelineStop("Run the primary configuration before any sensitivity configuration.")
            if args.stage == "pretrain":
                manifest = read_csv(run_dir / "manifests" / "synthetic_manifest.csv")[0]
                initial = None
            else:
                manifest = read_csv(run_dir / "manifests" / "leaf_split_manifest.csv")[0]
                manifest = [row for row in manifest if row["mask_path"]]
                initial = run_dir / "checkpoints" / "pretrain" / "best.pth"
                if not initial.is_file():
                    raise PipelineStop("Fine-tuning requires checkpoints/pretrain/best.pth.")
            fit_stage(
                config,
                args.stage,
                _records_for(manifest, "train"),
                _records_for(manifest, "val"),
                run_dir,
                initial_checkpoint=initial,
            )
            print(f"{args.stage} complete")
        elif args.command == "evaluate":
            checkpoint = run_dir / "checkpoints" / "finetune" / "best.pth"
            if not checkpoint.is_file():
                raise PipelineStop("Fine-tuned best.pth does not exist.")
            evaluate_checkpoint(config, run_dir, checkpoint)
            print("evaluation complete")
        elif args.command == "make-figures":
            summary = read_json(run_dir / "manifests" / "split_summary.json")
            for name in ("flavia", "real"):
                plot_split_counts(
                    {**summary[name], "title": f"{name} split"},
                    run_dir / "figures" / f"{name}_split_counts.png",
                )
            for stage in ("pretrain", "finetune"):
                history = _history_rows(run_dir / "history" / f"{stage}.jsonl")
                if history:
                    plot_learning_curve(history, run_dir / "figures" / f"{stage}_learning_curve.png")
            print("figures written from existing files")
        elif args.command == "write-methods":
            print(render_methods(run_dir, run_dir / "reporting" / "methods_filled.md"))
        else:
            raise PipelineStop(f"Unknown command {args.command}")
    except PipelineStop as exc:
        print(f"STOPPED: {exc}")
        if exc.report:
            print(exc.report)
        return 2
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
