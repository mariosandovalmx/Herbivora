"""
Segmentation of intact leaves from white-background photographs.

For each image:
  1. Otsu threshold on LAB-L channel  → separates non-white from background
  2. Drop low-saturation pixels (cast shadows, gray artifacts) and blue pixels
     (scale dot)
  3. Keep the largest connected component, plus any at least 2 % of its area
  4. Recover interior tissue with evidence against the local substrate

Outputs
-------
<out_dir>/masks/    — binary PNG masks  (0 / 255)
<out_dir>/white_bg/ — original image with background set to pure white

Usage
-----
python segment_intact.py --input  D:/Herbivory_software/unet2/leaf_unet_dataset/images_normalized
                         --output D:/Herbivory_software/unet2/leaf_unet_dataset/segmented
                         --preview 25
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from image_io import VALID_IMAGE_EXTENSIONS, load_bgr  # noqa: E402
from segmentation.scale_metadata import write_scale_metadata  # noqa: E402
from segmentation.birefnet_mobilesam.utils.leaf_prior import recover_enclosed_tissue  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resize_to_max(img: np.ndarray, max_side: int) -> np.ndarray:
    """Resize so the longest side equals max_side, preserving aspect ratio."""
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    scale = max_side / max(h, w)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Core segmentation
# ---------------------------------------------------------------------------

def segment_leaf_white_bg(
    image_bgr: np.ndarray,
    *,
    sat_min: int = 15,
    close_k: int = 7,
    min_area_ratio: float = 0.001,
    min_rel_area: float = 0.02,
    audit: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment the main leaf from a white-background image, avoiding shadows and blue dots.

    Parameters
    ----------
    image_bgr   : BGR image as read by cv2.imread.
    sat_min     : Pixel-level saturation threshold to help disconnect gray shadows.
    close_k     : Retained for older callers. The physical contour is left intact.
    min_area_ratio : Minimum component area as fraction of image to be kept.
    min_rel_area : Minimum component area as fraction of the largest component.

    Returns
    -------
    mask     : (H, W) uint8 binary mask, values {0, 255}.
    white_bg : (H, W, 3) uint8 BGR image with background set to white.
    """
    del close_k
    h, w = image_bgr.shape[:2]
    img_area = h * w

    # -- Step 1: non-background mask via Otsu on LAB-L ----------------------
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    _, otsu_mask = cv2.threshold(l_chan, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # -- Step 2: Pixel-level shadow and color filtering ---------------------
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]  # 0-179
    sat = hsv[:, :, 1]  # 0-255

    # Remove gray shadows: require a minimum saturation to be considered part of the leaf/foreground
    # This disconnects the shadow from the leaf before we find connected components.
    color_mask = sat > sat_min

    # Exclude blue pixels explicitly (Hue between 90 and 150) to remove the scale dot
    blue_mask = (hue > 90) & (hue < 150) & (sat > 40)
    
    # Final candidate mask: foreground from Otsu, AND has color, AND is not blue
    candidate_mask = (otsu_mask > 0) & color_mask & (~blue_mask)
    candidate_mask = candidate_mask.astype(np.uint8) * 255

    # If the thresholding removed too much (e.g. very pale leaf), fallback to Otsu without sat filter, but still no blue
    if cv2.countNonZero(candidate_mask) < int(min_area_ratio * img_area):
        candidate_mask = (otsu_mask > 0) & (~blue_mask)
        candidate_mask = candidate_mask.astype(np.uint8) * 255

    # -- Step 3: Select connected components by area -------------------------
    # Colour is not used here: dry or brown laminae have negative greenness.
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate_mask, connectivity=8
    )

    leaf_mask = np.zeros((h, w), dtype=np.uint8)

    if n_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(areas.max())
        # Keep the largest component plus any at least min_rel_area of its size.
        min_area = max(
            min(int(min_area_ratio * img_area), largest),
            min_rel_area * largest,
        )
        keep = np.flatnonzero(areas >= min_area) + 1
        leaf_mask[np.isin(labels, keep)] = 255

    visible = leaf_mask > 0
    recovered = recover_enclosed_tissue(image_bgr, visible, excluded=blue_mask, audit=audit)
    if audit is not None:
        if visible[0, :].any() or visible[-1, :].any() or visible[:, 0].any() or visible[:, -1].any():
            audit["review_required"] = True
            audit.setdefault("abstain_reasons", []).append("foreground_touches_image_border")
        audit["recovered_enclosed_tissue_px"] = int(np.count_nonzero(recovered & ~visible))
    mask = recovered.astype(np.uint8) * 255

    # -- Step 5: compose white-background image -----------------------------
    white_bg = image_bgr.copy()
    white_bg[mask == 0] = 255

    return mask, white_bg


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_batch(
    input_dir: Path,
    output_dir: Path,
    *,
    sat_min: int = 20,
    close_k: int = 7,
    preview: int = 0,
    output_size: int = 0,
    scale_source: str = "original_photo",
    exts: tuple[str, ...] = tuple(VALID_IMAGE_EXTENSIONS),
    journal_path: Path | None = None,
) -> None:
    masks_dir    = output_dir / "masks"
    whitebg_dir  = output_dir / "white_bg"
    metadata_dir = output_dir / "metadata"
    masks_dir.mkdir(parents=True, exist_ok=True)
    whitebg_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    visible_dir = output_dir / "visible_masks"
    visible_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in exts
    )
    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_files)} images  |  sat_min={sat_min}")

    from gui.batch_journal import BatchJournal, file_stamp

    journal = BatchJournal(journal_path) if journal_path else None
    failed = []

    for img_path in tqdm(image_files, desc="Segmenting", unit="img"):
        mask_out    = masks_dir    / f"{img_path.stem}_mask.png"
        whitebg_out = whitebg_dir  / f"{img_path.stem}_white_bg.png"
        meta_out    = metadata_dir / f"{img_path.stem}.json"

        # Skip already processed (metadata included, so scale stays recoverable)
        visible_out = visible_dir / mask_out.name
        outputs = (mask_out, whitebg_out, meta_out, visible_out)
        signature = BatchJournal.signature(file_stamp(img_path), "intact-visible-v2", sat_min,
                                           output_size, scale_source)
        if journal and journal.lookup("Segmentation", img_path.name, signature, outputs):
            continue
        if journal:
            journal.save("Segmentation", img_path.name, signature, "Running")
        if journal is None and all(path.exists() for path in outputs[:3]):
            continue

        img = load_bgr(img_path)
        if img is None:
            failed.append(img_path.name)
            if journal:
                journal.save("Segmentation", img_path.name, signature, "Failed", "Unreadable image")
            continue

        try:
            audit = {}
            mask, white_bg = segment_leaf_white_bg(
                img, sat_min=sat_min, close_k=close_k, audit=audit
            )
        except Exception as exc:
            failed.append(f"{img_path.name} ({exc})")
            if journal:
                journal.save("Segmentation", img_path.name, signature, "Failed", str(exc))
            continue

        src_h, src_w = white_bg.shape[:2]
        if output_size > 0:
            mask = _resize_to_max(mask, output_size)
            white_bg = _resize_to_max(white_bg, output_size)
            # Area interpolation creates gray edge pixels. Store the same
            # foreground used by the downstream mask readers, as binary PNG.
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            white_bg[mask == 0] = 255
        if not mask.any():
            reason = "Otsu + LAB did not detect a leaf in this photo"
            failed.append(f"{img_path.name} ({reason})")
            if journal:
                journal.save("Segmentation", img_path.name, signature, "Failed", reason)
            continue
        mask_written = cv2.imwrite(str(mask_out), mask)
        image_written = cv2.imwrite(str(whitebg_out), white_bg)
        visible_written = cv2.imwrite(str(visible_out), mask)
        if not (mask_written and image_written and visible_written):
            failed.append(f"{img_path.name} (Could not write output)")
            if journal:
                journal.save("Segmentation", img_path.name, signature, "Failed", "Could not write output")
            continue
        out_h, out_w = white_bg.shape[:2]
        write_scale_metadata(
            meta_out,
            image_id=img_path.stem,
            source_size=(src_w, src_h),
            output_size=(out_w, out_h),
            scale_factor=out_w / float(src_w),
            scale_source=scale_source,
            output_path=whitebg_out,
            segmentation=audit,
        )
        if journal:
            status = "Review" if audit.get("review_required") else "Done"
            journal.save("Segmentation", img_path.name, signature, status,
                         ", ".join(audit.get("abstain_reasons", [])), payload=whitebg_out.name)

    if failed:
        print(f"\nFailed ({len(failed)}): {failed[:10]}{'...' if len(failed)>10 else ''}")

    # -- Optional preview grid -------------------------------------------
    if preview > 0:
        _save_preview(image_files, masks_dir, output_dir, n=preview)

    n_done = len(list(masks_dir.glob("*_mask.png")))
    print(f"\nDone: {n_done}/{len(image_files)} masks saved to {output_dir}")


# ---------------------------------------------------------------------------
# Preview grid
# ---------------------------------------------------------------------------

def _save_preview(
    image_files: list[Path],
    masks_dir: Path,
    output_dir: Path,
    n: int = 25,
) -> None:
    """Save a grid of N random (image | white_bg | mask) triplets for QC."""
    sample = random.sample(image_files, min(n, len(image_files)))
    cols = 3  # original | white_bg | mask
    rows = len(sample)
    cell_h, cell_w = 200, 300

    grid = np.full((rows * cell_h, cols * cell_w, 3), 255, dtype=np.uint8)

    for r, img_path in enumerate(sample):
        # Original
        orig = load_bgr(img_path)
        if orig is None:
            continue
        orig_small = cv2.resize(orig, (cell_w, cell_h))
        grid[r*cell_h:(r+1)*cell_h, 0:cell_w] = orig_small

        # White-bg
        wb_path = output_dir / "white_bg" / f"{img_path.stem}_white_bg.png"
        if wb_path.exists():
            wb = cv2.imread(str(wb_path))
            if wb is not None:
                grid[r*cell_h:(r+1)*cell_h, cell_w:2*cell_w] = cv2.resize(wb, (cell_w, cell_h))

        # Mask overlaid on original
        mask_path = masks_dir / f"{img_path.stem}_mask.png"
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                overlay = orig_small.copy()
                contours, _ = cv2.findContours(
                    cv2.resize(mask, (cell_w, cell_h)),
                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
                grid[r*cell_h:(r+1)*cell_h, 2*cell_w:3*cell_w] = overlay

    # Column headers
    for col, label in enumerate(["Original", "White BG", "Mask contour"]):
        cv2.putText(grid, label, (col*cell_w + 5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 180), 1, cv2.LINE_AA)

    preview_path = output_dir / "preview.jpg"
    cv2.imwrite(str(preview_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Preview saved: {preview_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Segment leaves from white-background images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", required=True,
        help="Directory with source images.",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output directory (creates masks/ and white_bg/ subdirs).",
    )
    parser.add_argument(
        "--sat-min", type=int, default=20,
        help="Min mean HSV-S for a component to be kept as leaf (not shadow). "
             "Increase (e.g. 35) if shadows are incorrectly included.",
    )
    parser.add_argument(
        "--close-k", type=int, default=7,
        help="Legacy option retained for command-line compatibility.",
    )
    parser.add_argument(
        "--preview", type=int, default=25,
        help="Save a grid of N random results for visual QC. 0 = skip.",
    )
    parser.add_argument(
        "--output-size", type=int, default=0,
        help="Resize output so longest side = N px (0 = native resolution).",
    )
    parser.add_argument(
        "--scale-source", choices=("original_photo", "derived_image"),
        default="original_photo",
        help="Whether --input holds the user's photos or images derived from them.",
    )
    parser.add_argument("--batch-journal", type=Path)
    args = parser.parse_args()

    process_batch(
        input_dir    = Path(args.input),
        output_dir   = Path(args.output),
        sat_min      = args.sat_min,
        close_k      = args.close_k,
        preview      = args.preview,
        output_size  = args.output_size,
        scale_source = args.scale_source,
        journal_path = args.batch_journal,
    )
