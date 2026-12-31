"""Pretraining and fine-tuning. The test split is never opened by this module."""

from __future__ import annotations

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
from tqdm import tqdm

from .config import PACKAGE_ROOT
from .data import MaskDataset, assert_training_records, evaluation_loader, training_loader
from .errors import PipelineStop
from .io_utils import append_jsonl, read_json, sha256_file, write_json
from .constants import CLASS_IDS, FRASS_ID, MARGINAL_ID
from .gates import assert_training_authorized
from .metrics import mean_class_iou, per_image_scores, selection_score
from .modeling import (
    adamw,
    build_unet,
    capture_rng_state,
    choose_better,
    cosine_schedule,
    cross_entropy_loss,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
    set_reproducible_seeds,
)

TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "segmentation-models-pytorch",
    "numpy",
    "pillow",
    "opencv-python",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "PyYAML",
    "tqdm",
)


def package_versions():
    found = {}
    for name in TRACKED_PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "not-installed"
    return found


def git_commit():
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PACKAGE_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "not-a-git-commit"
    return output.strip()


def assert_test_closed(lock_path):
    if lock_path.exists():
        raise PipelineStop(
            "This run already opened the held-out evaluation. Training cannot continue; use a new run_id."
        )


def resolve_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise PipelineStop("device is cuda, but CUDA is not available. No CPU fallback was used.")
        return torch.device("cuda")
    raise PipelineStop("device must be cpu or cuda.")


def _move_batch(batch, device):
    return (
        batch["image"].to(device),
        batch["mask"].to(device),
    )


def train_one_epoch(model, loader, criterion, optimizer, device, accumulation, clip_norm, use_amp, scaler):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    seen = 0
    for step, batch in enumerate(tqdm(loader, desc="train", leave=False), start=1):
        images, masks = _move_batch(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
        scaled = loss / int(accumulation)
        if use_amp:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        total_loss += float(loss.detach().cpu()) * int(images.shape[0])
        seen += int(images.shape[0])
        if step % int(accumulation) == 0 or step == len(loader):
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_norm))
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_norm))
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    if seen == 0:
        raise PipelineStop("The training loader produced no images.")
    return total_loss / seen


def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    seen = 0
    class_rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="validate", leave=False):
            images, masks = _move_batch(batch, device)
            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += float(loss.detach().cpu()) * int(images.shape[0])
            seen += int(images.shape[0])
            predictions = logits.argmax(dim=1).detach().cpu().numpy()
            truth = masks.detach().cpu().numpy()
            for index in range(predictions.shape[0]):
                scores, _confusion = per_image_scores(truth[index], predictions[index])
                class_rows.extend(scores)
    if seen == 0:
        raise PipelineStop("The validation loader produced no images.")
    means = {class_id: mean_class_iou(class_rows, class_id) for class_id in CLASS_IDS}
    return {
        "loss": total_loss / seen,
        "damage_iou": means[MARGINAL_ID],
        "marginal_iou": means[MARGINAL_ID],
        "frass_iou": means[FRASS_ID],
        "selection_score": selection_score(means),
        "class_iou": {str(key): value for key, value in means.items()},
        "n_images": seen,
    }


def _records_for(manifest, split):
    rows = [row for row in manifest if row["split"] == split]
    assert_training_records(rows)
    return rows


def fit_stage(config, stage, train_records, val_records, output_dir, initial_checkpoint=None):
    assert_training_authorized(output_dir)
    assert_test_closed(output_dir / "locks" / "evaluation_opened.json")
    assert_training_records(train_records)
    assert_training_records(val_records)
    leakage = read_json(output_dir / "locks" / "leakage_audit.json")
    if leakage.get("status") != "PASS":
        raise PipelineStop("Training is blocked until leakage_audit.json has status PASS.")
    split_manifest = output_dir / "manifests" / "leaf_split_manifest.csv"
    recorded_hash = (output_dir / "locks" / "split_manifest_sha256.txt").read_text(encoding="utf-8").strip()
    if sha256_file(split_manifest) != recorded_hash:
        raise PipelineStop("The locked split manifest does not match leaf_split_manifest.csv.")
    stage_cfg = config["stages"][stage]
    seed = int(config["seed"]) + int(stage_cfg["seed_offset"])
    set_reproducible_seeds(seed)
    device = resolve_device(config["device"])
    use_amp = bool(config["training"]["amp"] and device.type == "cuda")
    model = build_unet(
        encoder_name=config["model"]["encoder_name"],
        encoder_weights=None if initial_checkpoint else config["model"]["encoder_weights"],
        in_channels=config["model"]["in_channels"],
        classes=config["model"]["classes"],
    )
    if initial_checkpoint is not None:
        payload = load_checkpoint(initial_checkpoint, device)
        model.load_state_dict(payload["model_state"])
    model = model.to(device)
    criterion = cross_entropy_loss(config["loss"]["class_weights"], device)
    optimizer = adamw(model.parameters(), config["optimizer"]["learning_rate"], config["optimizer"]["weight_decay"])
    scheduler = cosine_schedule(optimizer, stage_cfg["max_epochs"], config["optimizer"]["eta_min"])
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    start_epoch = 0
    best = None
    patience_used = 0
    last_path = output_dir / "checkpoints" / stage / "last.pth"
    best_path = output_dir / "checkpoints" / stage / "best.pth"
    if stage_cfg.get("resume") and last_path.is_file():
        payload = load_checkpoint(last_path, device)
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        if payload.get("scaler_state") is not None and use_amp:
            scaler.load_state_dict(payload["scaler_state"])
        restore_rng_state(payload["rng_state"])
        start_epoch = int(payload["epoch"]) + 1
        best = payload.get("best")
        patience_used = int(payload.get("patience_used", 0))

    train_data = MaskDataset(train_records, config["model"]["image_size"], "train", seed, augment=True)
    val_data = MaskDataset(val_records, config["model"]["image_size"], "val", seed, augment=False)
    history_path = output_dir / "history" / f"{stage}.jsonl"
    manifest_hash = recorded_hash
    write_json(
        output_dir / "history" / f"{stage}_environment.json",
        {
            "stage": stage,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "packages": package_versions(),
            "git_commit": git_commit(),
            "manifest_sha256": manifest_hash,
            "amp": use_amp,
            "image_size": int(config["model"]["image_size"]),
            "executed": False,
        },
    )
    for epoch in range(start_epoch, int(stage_cfg["max_epochs"])):
        train_loader = training_loader(
            train_data,
            stage_cfg["batch_size"],
            seed + epoch + 1,
            config["training"]["num_workers"],
            device,
        )
        val_loader = evaluation_loader(
            val_data,
            stage_cfg["batch_size"],
            config["training"]["num_workers"],
            device,
        )
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            stage_cfg["grad_accumulation"],
            config["training"]["grad_clip_norm"],
            use_amp,
            scaler,
        )
        validation = validate_epoch(model, val_loader, criterion, device)
        candidate = {
            "selection_score": validation["selection_score"],
            "damage_iou": validation["damage_iou"],
            "frass_iou": validation["frass_iou"],
            "epoch": epoch,
        }
        improved = choose_better(candidate, best)
        if improved:
            best = candidate
            patience_used = 0
        else:
            patience_used += 1
        checkpoint = {
            "damage_schema": "analysis-v6",
            "class_names": [
                "background",
                "marginal_damage",
                "lamina_damage",
                "necrotic_damage",
                "frass_or_dirt",
                "undamaged_leaf",
            ],
            "encoder_name": config["model"]["encoder_name"],
            "input_size": int(config["model"]["image_size"]),
            "ignore_id": 255,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if use_amp else None,
            "rng_state": capture_rng_state(),
            "epoch": epoch,
            "best": _jsonable_best(best),
            "patience_used": patience_used,
            "config_path": config["_config_path"],
            "manifest_sha256": manifest_hash,
            "stage": stage,
        }
        save_checkpoint(last_path, checkpoint)
        if improved:
            save_checkpoint(best_path, checkpoint)
        row = {
            "stage": stage,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": validation["loss"],
            "selection_score": validation["selection_score"],
            "damage_iou": validation["damage_iou"],
            "frass_iou": validation["frass_iou"],
            "class_iou": validation["class_iou"],
            "n_images": validation["n_images"],
            "improved": improved,
            "patience_used": patience_used,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        append_jsonl(history_path, _jsonable(row))
        scheduler.step()
        if patience_used >= int(stage_cfg["patience"]):
            break
    if best is None or not np.isfinite(best["selection_score"]):
        raise PipelineStop(
            f"{stage} produced no finite validation mean of damage IoU and frass IoU. No best checkpoint was kept."
        )
    environment_path = output_dir / "history" / f"{stage}_environment.json"
    environment = read_json(environment_path)
    environment["executed"] = True
    environment["best"] = _jsonable_best(best)
    write_json(environment_path, environment)
    write_json(output_dir / "checkpoints" / stage / "best_summary.json", _jsonable_best(best))
    return best_path


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _jsonable_best(best):
    return None if best is None else _jsonable(best)
