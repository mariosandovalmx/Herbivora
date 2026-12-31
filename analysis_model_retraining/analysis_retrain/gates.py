"""Training authorization. A source-level leakage pass is not enough."""

from __future__ import annotations

from .errors import PipelineStop
from .io_utils import read_json


def assert_training_authorized(output_dir):
    gate_path = output_dir / "locks" / "annotation_gate.json"
    leakage_path = output_dir / "locks" / "leakage_audit.json"
    if not gate_path.is_file():
        raise PipelineStop("Training is blocked until locks/annotation_gate.json exists.")
    gate = read_json(gate_path)
    if gate.get("status") != "COMPLETE":
        raise PipelineStop(
            "Training is blocked until human annotations distinguish marginal damage, "
            "lamina damage, necrotic damage, frass/dirt and undamaged leaf in independent groups.",
            report={"missing_classes": gate.get("missing_classes", [])},
        )
    if not leakage_path.is_file():
        raise PipelineStop("Training is blocked until locks/leakage_audit.json exists.")
    leakage = read_json(leakage_path)
    if leakage.get("status") != "PASS":
        raise PipelineStop(
            "Training is blocked until leakage_audit.json has status PASS. "
            "SOURCE_PASS only checks file identity and does not authorize fitting."
        )
    return gate
