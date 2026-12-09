"""Check contour-training provenance and print the verified split inventory."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contour.training.lineage import load_partition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Preassigned contour variant CSV.")
    parser.add_argument("--out", type=Path, help="Write the audit to this JSON file.")
    args = parser.parse_args()
    try:
        audit = load_partition(args.manifest).audit
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Split audit failed: {exc}\n")
    report = json.dumps(audit, indent=2) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
