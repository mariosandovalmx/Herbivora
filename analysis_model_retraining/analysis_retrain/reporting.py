"""Fill the methods paragraph only from a complete evaluation file."""

from __future__ import annotations

from .config import PACKAGE_ROOT
from .errors import PipelineStop
from .io_utils import read_json


def render_methods(output_dir, destination):
    metrics_path = output_dir / "evaluation" / "metrics.json"
    if not metrics_path.is_file():
        raise PipelineStop("metrics.json does not exist. The methods numbers remain PENDING.")
    metrics = read_json(metrics_path)
    if metrics.get("status") != "COMPLETE" or metrics.get("executed") is not True:
        raise PipelineStop("Refusing to write quotable methods from an incomplete or unexecuted evaluation.")
    summary = read_json(output_dir / "manifests" / "split_summary.json")
    template = (PACKAGE_ROOT / "templates" / "methods_template.md").read_text(encoding="utf-8")
    replacements = {
        "FLAVIA_TRAIN": summary["flavia"]["train"]["n_records"],
        "FLAVIA_VAL": summary["flavia"]["val"]["n_records"],
        "FLAVIA_TEST": summary["flavia"]["test"]["n_records"],
        "REAL_TRAIN": summary["real"]["train"]["n_records"],
        "REAL_VAL": summary["real"]["val"]["n_records"],
        "REAL_TEST": summary["real"]["test"]["n_records"],
        "REAL_SPECIES": summary["real_species_total"],
        "EXTERNAL_N": summary["external_n"],
        "CHECKPOINT_SHA": metrics["checkpoint_sha256"],
    }
    rendered = template
    for key, value in replacements.items():
        rendered = rendered.replace("{{" + key + "}}", str(value))
    if "{{" in rendered:
        raise PipelineStop("The methods template still contains unfilled values.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(rendered, encoding="utf-8")
    return destination
