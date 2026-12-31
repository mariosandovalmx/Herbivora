"""Load the versioned YAML configuration without filling missing values."""

from __future__ import annotations

from pathlib import Path

import math

import yaml

from .constants import CLASS_WEIGHTS, IMAGE_SIZE, PENDING, SPLIT_RATIOS, VARIANTS_PER_LEAF
from .errors import PipelineStop

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "config.yaml"


def load_config(path=None):
    config_path = Path(path) if path else DEFAULT_CONFIG
    if not config_path.is_file():
        raise PipelineStop(f"Configuration file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise PipelineStop("Configuration root must be a mapping.")
    payload["_config_path"] = str(config_path.resolve())
    validate_config(payload)
    return payload


def validate_config(config):
    model = config.get("model", {})
    if model.get("architecture") != "Unet":
        raise PipelineStop("model.architecture must be Unet.")
    if model.get("encoder_name") != "resnet34":
        raise PipelineStop("model.encoder_name must be resnet34 for this retraining.")
    if int(model.get("in_channels", 0)) != 3 or int(model.get("classes", 0)) != 6:
        raise PipelineStop("The Analysis retraining model must use 3 input channels and 6 classes.")
    if model.get("activation") not in (None, "null"):
        raise PipelineStop("model.activation must be null so the loss receives logits.")
    if int(model.get("image_size", 0)) != IMAGE_SIZE:
        raise PipelineStop(f"model.image_size must remain {IMAGE_SIZE}.")

    weights = [float(value) for value in config.get("loss", {}).get("class_weights", [])]
    role = config.get("loss", {}).get("role")
    if role == "primary" and weights != [float(value) for value in CLASS_WEIGHTS]:
        raise PipelineStop(f"Primary loss.class_weights must be {list(CLASS_WEIGHTS)}.")
    if role == "sensitivity_unweighted" and weights != [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]:
        raise PipelineStop("Unweighted sensitivity requires six class weights of 1 and a separate run_id.")
    if role not in {"primary", "sensitivity_unweighted"}:
        raise PipelineStop("loss.role must be primary or sensitivity_unweighted.")
    if config.get("loss", {}).get("name") != "cross_entropy":
        raise PipelineStop("loss.name must be cross_entropy.")

    optimizer = config.get("optimizer", {})
    if optimizer.get("name") != "AdamW":
        raise PipelineStop("optimizer.name must be AdamW.")
    if not math.isclose(float(optimizer.get("learning_rate")), 1e-4, rel_tol=0.0, abs_tol=1e-12):
        raise PipelineStop("optimizer.learning_rate must be 1e-4.")

    ratios = config.get("split", {}).get("ratios", {})
    if {key: float(ratios[key]) for key in SPLIT_RATIOS} != SPLIT_RATIOS:
        raise PipelineStop("split.ratios must be train 0.70, val 0.15 and test 0.15.")
    if int(config.get("synthetic", {}).get("variants_per_leaf", 0)) != VARIANTS_PER_LEAF:
        raise PipelineStop("synthetic.variants_per_leaf must be 3.")
    if config.get("selection", {}).get("primary") != "mean_lesion_iou":
        raise PipelineStop("selection.primary must be mean_lesion_iou.")
    if config.get("selection", {}).get("tie_breaker") != "marginal_iou":
        raise PipelineStop("selection.tie_breaker must be marginal_iou.")
    note = str(config.get("flavia", {}).get("unexpected_count_decision_note", ""))
    if config.get("flavia", {}).get("allow_unexpected_count") and len(note.strip()) < 20:
        raise PipelineStop(
            "A different Flavia count requires unexpected_count_decision_note with at least 20 characters."
        )
    run_id = str(config.get("run_id", ""))
    if not run_id or run_id == PENDING or "/" in run_id or "\\" in run_id:
        raise PipelineStop("run_id must be a plain directory name.")
    return config


def output_dir(config):
    root = Path(config.get("paths", {}).get("output_root", "outputs"))
    if not root.is_absolute():
        root = PACKAGE_ROOT / root
    return root / config["run_id"]


def require_path(config, dotted_key):
    value = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise PipelineStop(f"Missing configuration key: {dotted_key}")
        value = value[part]
    text = str(value).strip()
    if text == "" or text == PENDING:
        raise PipelineStop(f"{dotted_key} is PENDING. Edit configs/config.yaml before this command.")
    path = Path(text)
    if not path.is_absolute():
        path = PACKAGE_ROOT / path
    return path.resolve()
