"""Train an opt-in damage-v2 U-Net from annotated, white-background leaf images.

Each UTF-8 manifest uses CSV columns ``image,mask`` with paths relative to that
manifest. Make separate manifests by original photo or specimen, keeping crops
or repeats from the same source together. Masks are indexed L/P PNGs in the
orientation of the loaded image, with one class per pixel. Use 255 for uncertain,
overlapping (when no single label is defensible), or unannotated pixels. Do not
relabel legacy generic damage as chewing without reviewing it. All seven classes
must be present in training and all four lesion classes in validation at the
requested model input size.

Example:
    python train_damage.py --train-manifest train.csv --val-manifest val.csv --output damage-v2.pth

No observations or trained weights are supplied by this entry point.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from damage_classes import (
    DAMAGE_ENCODER,
    DAMAGE_SCHEMA,
    DEFAULT_INPUT_SIZE,
    IGNORE_ID,
    LABELS,
    LESION_IDS,
    checkpoint_header,
    valid_input_size,
)
from image_io import open_pil


def read_manifest(path: Path) -> list[tuple[Path, Path]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"image", "mask"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV columns 'image,mask'.")
        pairs = []
        images = set()
        masks = set()
        for line, row in enumerate(reader, start=2):
            image, mask = ((row.get(name) or "").strip() for name in ("image", "mask"))
            if not image or not mask:
                raise ValueError(f"{path}:{line}: both image and mask paths are required.")
            image_path, mask_path = ((path.parent / value).resolve() for value in (image, mask))
            if not image_path.is_file() or not mask_path.is_file():
                raise ValueError(f"{path}:{line}: image or mask file does not exist.")
            if image_path in images or mask_path in masks or image_path == mask_path:
                raise ValueError(f"{path}:{line}: image and mask files must be unique within the split.")
            images.add(image_path)
            masks.add(mask_path)
            pairs.append((image_path, mask_path))
    if not pairs:
        raise ValueError(f"{path}: no annotated images listed.")
    return pairs


def read_example(image_path: Path, mask_path: Path, size: int) -> tuple[Image.Image, np.ndarray]:
    image = open_pil(image_path)
    with Image.open(mask_path) as mask:
        if mask.format != "PNG" or mask.mode not in ("L", "P"):
            raise ValueError(f"{mask_path}: expected a single-channel or palette PNG of class IDs.")
        if mask.size != image.size:
            raise ValueError(f"{mask_path}: dimensions {mask.size} do not match {image_path} ({image.size}).")
        unique = np.unique(np.asarray(mask))
        invalid = unique[(unique >= len(LABELS)) & (unique != IGNORE_ID)]
        if invalid.size:
            raise ValueError(f"{mask_path}: invalid mask IDs {invalid.tolist()}.")
        labels = np.array(mask.resize((size, size), Image.Resampling.NEAREST), dtype=np.int64)
    if np.all(labels == IGNORE_ID):
        raise ValueError(f"{mask_path}: no labeled pixels at input size {size}.")
    return image, labels


def class_counts(
    pairs: list[tuple[Path, Path]], size: int, split_name: str, required_ids: tuple[int, ...]
) -> np.ndarray:
    counts = np.zeros(len(LABELS), dtype=np.int64)
    for image_path, mask_path in pairs:
        _, labels = read_example(image_path, mask_path, size)
        counts += np.bincount(labels[labels != IGNORE_ID], minlength=len(LABELS))
    missing = ", ".join(LABELS[i].name for i in required_ids if not counts[i])
    if missing:
        raise ValueError(f"{split_name} split has no labeled pixels at size {size} for: {missing}.")
    print(f"{split_name}: {len(pairs)} images; {dict(zip((label.name for label in LABELS), counts.tolist()))}")
    return counts


def _validate_splits(train_pairs: list[tuple[Path, Path]], val_pairs: list[tuple[Path, Path]]) -> None:
    overlap = {path for pair in train_pairs for path in pair} & {path for pair in val_pairs for path in pair}
    if overlap:
        raise ValueError(f"Training and validation share files, e.g. {min(overlap)}.")


def train(args: argparse.Namespace) -> None:
    train_pairs = read_manifest(args.train_manifest)
    val_pairs = read_manifest(args.val_manifest)
    _validate_splits(train_pairs, val_pairs)
    train_counts = class_counts(train_pairs, args.size, "Training", tuple(range(len(LABELS))))
    class_counts(val_pairs, args.size, "Validation", LESION_IDS)
    if args.check_only:
        return
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}. Choose a new checkpoint path.")

    import torch
    from torch.utils.data import DataLoader, Dataset

    from analyze_leaves import preprocess_unet_rgb
    from model import build_model

    class AnnotatedDataset(Dataset):
        def __init__(self, pairs):
            self.pairs = pairs

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, index):
            image, labels = read_example(*self.pairs[index], args.size)
            return preprocess_unet_rgb(np.asarray(image), args.size), torch.from_numpy(labels)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    train_loader = DataLoader(AnnotatedDataset(train_pairs), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(AnnotatedDataset(val_pairs), batch_size=args.batch_size)
    model = build_model(encoder_name=DAMAGE_ENCODER, num_classes=len(LABELS), pretrained=args.imagenet)
    model.to(device)
    # Moderate inverse-frequency weighting so the background does not dominate rare lesions.
    weights = torch.as_tensor(1.0 / np.sqrt(train_counts), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_ID)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_iou = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for rgb, target in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(rgb.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())

        model.eval()
        confusion = torch.zeros((len(LABELS), len(LABELS)), dtype=torch.int64, device=device)
        with torch.no_grad():
            for rgb, target in val_loader:
                target = target.to(device)
                prediction = model(rgb.to(device)).argmax(dim=1)
                valid = target != IGNORE_ID
                joint = target[valid] * len(LABELS) + prediction[valid]
                confusion += torch.bincount(joint, minlength=len(LABELS) ** 2).reshape(confusion.shape)
        matrix = confusion.cpu().numpy()
        intersection = matrix.diagonal()
        union = matrix.sum(0) + matrix.sum(1) - intersection
        iou = {label.name: float(intersection[label.id] / union[label.id]) if union[label.id] else None
               for label in LABELS}
        lesion_iou = float(np.mean([(intersection[i] / union[i]) for i in LESION_IDS]))
        print(f"Epoch {epoch}/{args.epochs}: loss={loss_sum / len(train_loader):.4f}, lesion_mIoU={lesion_iou:.4f}")
        print(f"  Validation IoU: {iou}")
        if lesion_iou > best_iou:
            best_iou = lesion_iou
            checkpoint = {
                **checkpoint_header(args.size),
                "model_state": model.state_dict(),
                "epoch": epoch,
                "validation_iou": iou,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=args.output.parent, suffix=".pth", delete=False) as file:
                temp_path = Path(file.name)
            try:
                torch.save(checkpoint, temp_path)
                os.replace(temp_path, args.output)
            finally:
                temp_path.unlink(missing_ok=True)
    print(f"Best validation lesion mIoU: {best_iou:.4f}. Saved {DAMAGE_SCHEMA} checkpoint: {args.output}")


def main() -> None:
    label_help = "\n".join(f"  {label.id}: {label.name} — {label.definition}" for label in LABELS)
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"{DAMAGE_SCHEMA} annotation IDs:\n{label_help}\n  {IGNORE_ID}: ignore / uncertain",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--train-manifest", type=Path, required=True, help="Training CSV (image,mask).")
    parser.add_argument("--val-manifest", type=Path, required=True, help="Held-out validation CSV (image,mask).")
    parser.add_argument("--output", type=Path, help="New checkpoint file, required unless --check-only is set.")
    parser.add_argument("--size", type=int, default=DEFAULT_INPUT_SIZE, help="Square model input (default: %(default)s).")
    parser.add_argument("--batch-size", type=int, default=2, help="Images per batch (default: %(default)s).")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs (default: %(default)s).")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=0, help="PyTorch seed (default: %(default)s).")
    parser.add_argument("--imagenet", action="store_true", help="Initialize the encoder with ImageNet weights (may download them).")
    parser.add_argument("--check-only", action="store_true", help="Validate manifests and annotation IDs without training.")
    args = parser.parse_args()
    if not args.check_only and args.output is None:
        parser.error("--output is required for training.")
    if not valid_input_size(args.size):
        parser.error("--size must be a multiple of 32 and at least 64.")
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--epochs, --batch-size, and --lr must be positive.")
    try:
        train(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
