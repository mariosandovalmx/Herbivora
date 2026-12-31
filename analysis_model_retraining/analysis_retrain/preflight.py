"""Check the installed libraries before any data command is trusted."""

from __future__ import annotations

import inspect

from .io_utils import write_json


def run_preflight(output_path):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional
    import yaml
    from PIL import Image
    from scipy.ndimage import binary_erosion, distance_transform_edt
    from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
    from torchvision.transforms import functional as transform_functional

    import segmentation_models_pytorch as smp

    checks = {
        "smp.Unet": inspect.signature(smp.Unet.__init__),
        "torch.optim.AdamW": inspect.signature(torch.optim.AdamW),
        "torch.nn.CrossEntropyLoss": inspect.signature(nn.CrossEntropyLoss),
        "CosineAnnealingLR": inspect.signature(torch.optim.lr_scheduler.CosineAnnealingLR),
        "CosineAnnealingLR.step": inspect.signature(torch.optim.lr_scheduler.CosineAnnealingLR.step),
        "DataLoader": inspect.signature(torch.utils.data.DataLoader),
        "GradScaler": inspect.signature(torch.amp.GradScaler),
        "autocast": inspect.signature(torch.amp.autocast),
        "clip_grad_norm_": inspect.signature(torch.nn.utils.clip_grad_norm_),
        "softmax": inspect.signature(functional.softmax),
        "to_tensor": inspect.signature(transform_functional.to_tensor),
        "normalize": inspect.signature(transform_functional.normalize),
        "distance_transform_edt": inspect.signature(distance_transform_edt),
        "binary_erosion": inspect.signature(binary_erosion),
        "average_precision_score": inspect.signature(average_precision_score),
        "precision_recall_curve": inspect.signature(precision_recall_curve),
        "confusion_matrix": inspect.signature(confusion_matrix),
        "Generator.permutation": inspect.signature(np.random.Generator.permutation),
        "Generator.integers": inspect.signature(np.random.Generator.integers),
        "Generator.choice": inspect.signature(np.random.Generator.choice),
        "yaml.safe_load": inspect.signature(yaml.safe_load),
    }
    required_parameters = {
        "smp.Unet": ["encoder_name", "encoder_weights", "in_channels", "classes", "activation"],
        "torch.optim.AdamW": ["lr", "weight_decay"],
        "torch.nn.CrossEntropyLoss": ["weight", "reduction", "label_smoothing", "ignore_index"],
        "CosineAnnealingLR": ["T_max", "eta_min"],
        "DataLoader": ["batch_size", "shuffle", "num_workers", "drop_last", "generator", "pin_memory"],
        "softmax": ["dim"],
        "normalize": ["mean", "std"],
        "average_precision_score": ["pos_label"],
        "precision_recall_curve": ["pos_label"],
        "confusion_matrix": ["labels", "normalize"],
    }
    errors = []
    for name, signature in checks.items():
        for parameter in required_parameters.get(name, []):
            if parameter not in signature.parameters:
                errors.append(f"{name} has no parameter {parameter}")
    if not hasattr(Image, "Resampling"):
        errors.append("PIL.Image.Resampling is unavailable")
    if not hasattr(np, "bitwise_count"):
        errors.append("numpy.bitwise_count is unavailable")
    generator = torch.Generator()
    if not hasattr(generator, "manual_seed"):
        errors.append("torch.Generator.manual_seed is unavailable")
    import cv2
    import scipy

    report = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "versions": {
            "torch": torch.__version__,
            "segmentation_models_pytorch": smp.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "opencv": cv2.__version__,
        },
        "signatures": {name: str(signature) for name, signature in checks.items()},
        "verified_parameters": required_parameters,
    }
    if output_path is not None:
        write_json(output_path, report)
    if errors:
        raise RuntimeError("Preflight failed: " + "; ".join(errors))
    return report
