"""Model construction and checkpoint comparison."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .errors import PipelineStop
from .metrics import is_better_checkpoint


def build_unet(encoder_name, encoder_weights, in_channels, classes):
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=int(in_channels),
        classes=int(classes),
        activation=None,
    )


def cross_entropy_loss(weights, device):
    weight = torch.tensor([float(value) for value in weights], dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight, reduction="mean", label_smoothing=0.0, ignore_index=255)


def adamw(parameters, learning_rate, weight_decay):
    return torch.optim.AdamW(parameters, lr=float(learning_rate), weight_decay=float(weight_decay))


def cosine_schedule(optimizer, epochs, eta_min):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(epochs),
        eta_min=float(eta_min),
    )


def set_reproducible_seeds(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, device):
    if not Path(path).is_file():
        raise PipelineStop(f"Checkpoint does not exist: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def choose_better(candidate, incumbent):
    return is_better_checkpoint(candidate, incumbent)
