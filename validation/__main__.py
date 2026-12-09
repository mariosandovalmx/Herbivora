"""Command-line entry point for the standalone benchmark."""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from .benchmark import evaluate
from .manifest import BenchError, audit_lineage, load_manifest, sha256_file
from .spatial import generate_fixture


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="validate inventory and check split leakage")
    score = commands.add_parser("evaluate", help="audit and score one split against aligned masks")
    for command in (audit, score):
        command.add_argument("manifest", type=Path)
        command.add_argument("--asset-root", type=Path, help="root for relative paths (default: manifest directory)")
        command.add_argument("--output", type=Path, help="write JSON to a new file (default: stdout)")
    score.add_argument("--split", choices=("test", "tune", "reference"), default="test")
    score.add_argument("--match-iou", type=float, default=0.5)
    score.add_argument("--boundary-tolerance-px", type=float, default=2.0)
    fixture = commands.add_parser("fixture", help="generate synthetic 30/50/70%% edge loss masks")
    fixture.add_argument("intact", type=Path, help="intact binary PNG")
    fixture.add_argument("output_dir", type=Path, help="new directory for the mask-only fixture")
    fixture.add_argument("--seed", type=int, default=0)
    hash_command = commands.add_parser("hash", help="compute image file SHA-256 for a manifest")
    hash_command.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.command == "hash":
            for path in args.paths:
                print(f"{sha256_file(path)}  {path}")
            return 0
        if args.command == "fixture":
            result = generate_fixture(args.intact, args.output_dir, args.seed)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0
        document = load_manifest(args.manifest)
        root = args.asset_root if args.asset_root is not None else args.manifest.resolve().parent
        if args.command == "audit":
            result, _ = audit_lineage(document, root)
        else:
            result = evaluate(document, root, args.split, args.match_iou, args.boundary_tolerance_px)
        result["manifest_sha256"] = sha256_file(args.manifest)
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        else:
            sys.stdout.write(payload)
        return int(result["status"] in {"lineage_failed", "failed"})
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
        print(f"validation: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
