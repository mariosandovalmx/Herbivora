"""Datasets that resize image and mask together and augment training rows only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .annotations import load_mask, load_rgb
from .constants import IMAGENET_MEAN, IMAGENET_STD
from .errors import PipelineStop


def resize_pair(image, mask, size):
    resized_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").resize(
        (int(size), int(size)),
        Image.Resampling.BILINEAR,
    )
    resized_mask = Image.fromarray(np.asarray(mask, dtype=np.uint8), mode="L").resize(
        (int(size), int(size)),
        Image.Resampling.NEAREST,
    )
    return np.asarray(resized_image), np.asarray(resized_mask)


def augment_train_pair(image, mask, rng):
    """Horizontal flip and a random 90-degree rotation. Validation and test must not call this."""
    if float(rng.random()) < 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    turns = int(rng.integers(0, 4))
    if turns:
        image = np.rot90(image, turns, axes=(0, 1))
        mask = np.rot90(mask, turns, axes=(0, 1))
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def to_model_tensors(image, mask):
    tensor = TF.to_tensor(np.asarray(image, dtype=np.uint8))
    tensor = TF.normalize(tensor, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
    mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64))
    return tensor, mask_tensor


class MaskDataset(Dataset):
    def __init__(self, records, image_size, split, seed, augment):
        if split not in {"train", "val", "test"}:
            raise PipelineStop(f"Unknown split: {split}")
        if split != "train" and augment:
            raise PipelineStop("Augmentation is permitted only for the training split.")
        if split == "test" and augment:
            raise PipelineStop("The test split cannot be augmented.")
        self.records = list(records)
        self.image_size = int(image_size)
        self.split = split
        self.augment = bool(augment)
        self.base_seed = int(seed)
        if not self.records:
            raise PipelineStop(f"The {split} dataset is empty.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = load_rgb(record["image_path"])
        mask = load_mask(record["mask_path"])
        if image.shape[:2] != mask.shape[:2]:
            raise PipelineStop(f"Image and mask shapes differ for {record['record_id']}.")
        image, mask = resize_pair(image, mask, self.image_size)
        if self.augment:
            rng = np.random.default_rng(self.base_seed + int(index) + 100003)
            image, mask = augment_train_pair(image, mask, rng)
        tensor, mask_tensor = to_model_tensors(image, mask)
        return {
            "image": tensor,
            "mask": mask_tensor,
            "record_id": str(record["record_id"]),
            "group_id": str(record["group_id"]),
            "leaf_id": str(record["leaf_id"]),
        }


def assert_training_records(records):
    forbidden = [record for record in records if record.get("split") not in {"train", "val"}]
    external = [record for record in records if record.get("split_role") == "locked_external"]
    if forbidden or external:
        raise PipelineStop(
            "Training input contains test or locked external records.",
            report={
                "forbidden_ids": [record.get("record_id") for record in forbidden],
                "external_ids": [record.get("record_id") for record in external],
            },
        )


def training_loader(dataset, batch_size, seed, num_workers, device):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        drop_last=False,
        generator=generator,
        pin_memory=bool(device.type == "cuda"),
    )


def evaluation_loader(dataset, batch_size, num_workers, device):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        drop_last=False,
        pin_memory=bool(device.type == "cuda"),
    )


def existing_file(path):
    path = Path(path)
    if not path.is_file():
        raise PipelineStop(f"Required file is missing: {path}")
    return path
