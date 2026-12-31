"""Generate synthetic herbivory only after a leaf has a fixed split."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_opening

from .constants import FRASS_ID, LAMINA_ID, MARGINAL_ID, NECROSIS_ID, UNDAMAGED_ID
from .errors import PipelineStop


def stable_seed(master_seed, leaf_id, variant_index, attempt):
    payload = f"{int(master_seed)}|{leaf_id}|{int(variant_index)}|{int(attempt)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def leaf_mask_from_white_background(rgb, white_threshold, corner_px):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise PipelineStop("Synthetic source image is not RGB.")
    height, width = rgb.shape[:2]
    corner = min(int(corner_px), height // 4, width // 4)
    if corner < 1:
        raise PipelineStop("Source image is too small for a corner background check.")
    corners = np.concatenate(
        [
            rgb[:corner, :corner].reshape(-1, 3),
            rgb[:corner, -corner:].reshape(-1, 3),
            rgb[-corner:, :corner].reshape(-1, 3),
            rgb[-corner:, -corner:].reshape(-1, 3),
        ]
    )
    if float(corners.mean()) < 200:
        raise PipelineStop("Source image corners are not a white background.")
    background = np.all(rgb >= int(white_threshold), axis=2)
    leaf = binary_opening(~background, iterations=1, border_value=0)
    fraction = float(leaf.mean())
    if fraction < 0.05 or fraction > 0.90:
        raise PipelineStop(f"Leaf area fraction {fraction:.3f} is outside 0.05 to 0.90.")
    return leaf.astype(bool)


def _sample_pixel(rng, mask):
    points = np.argwhere(mask)
    if points.shape[0] == 0:
        return None
    y_coord, x_coord = points[int(rng.integers(0, points.shape[0]))]
    return int(x_coord), int(y_coord)


def _paint_polygon(region, rng, center, radius, vertices):
    angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=int(vertices)))
    radii = rng.uniform(radius * 0.45, radius, size=int(vertices))
    polygon = np.stack(
        [center[0] + np.cos(angles) * radii, center[1] + np.sin(angles) * radii],
        axis=1,
    )
    polygon = np.rint(polygon).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(region, [polygon], 1)


def _paint_disk(region, center, radius):
    height, width = region.shape
    y_grid, x_grid = np.ogrid[:height, :width]
    disk = (y_grid - center[1]) ** 2 + (x_grid - center[0]) ** 2 <= int(radius) ** 2
    region[disk] = 1


def generate_variant(rgb, rng, settings):
    """Return RGB image, uint8 mask, and the parameter record for this variant.

    Damage holes reveal the white background. Synthetic frass is painted and
    labeled, and the manifest must describe it as synthetic rather than human.
    """
    leaf = leaf_mask_from_white_background(
        rgb,
        white_threshold=settings["white_threshold"],
        corner_px=settings["corner_px"],
    )
    height, width = leaf.shape
    margin = max(2, int(round(min(height, width) * float(settings["erosion_fraction"]))))
    eroded = binary_erosion(leaf, iterations=margin, border_value=0)
    if int(eroded.sum()) < 50:
        raise PipelineStop("Eroded leaf is too small for synthetic damage.")
    leaf_rows, leaf_cols = np.where(leaf)
    short_side = max(8, int(min(np.ptp(leaf_rows), np.ptp(leaf_cols))))
    min_radius = max(2, int(round(short_side * float(settings["radius_fraction_min"]))))
    max_radius = max(min_radius + 1, int(round(short_side * float(settings["radius_fraction_max"]))))

    lamina = np.zeros((height, width), dtype=np.uint8)
    marginal = np.zeros((height, width), dtype=np.uint8)
    n_polygons = int(rng.integers(settings["polygons_min"], settings["polygons_max"] + 1))
    n_circles = int(rng.integers(settings["circles_min"], settings["circles_max"] + 1))
    n_bites = int(rng.integers(settings["bites_min"], settings["bites_max"] + 1))
    for _ in range(n_polygons):
        center = _sample_pixel(rng, eroded)
        if center is None:
            continue
        radius = int(rng.integers(min_radius, max_radius + 1))
        vertices = int(rng.integers(3, 7))
        _paint_polygon(lamina, rng, center, radius, vertices)
    for _ in range(n_circles):
        center = _sample_pixel(rng, eroded)
        if center is None:
            continue
        _paint_disk(lamina, center, int(rng.integers(min_radius, max_radius + 1)))
    lamina = (lamina.astype(bool) & eroded).astype(np.uint8)
    boundary = leaf & ~binary_erosion(leaf, iterations=2, border_value=0)
    for _ in range(n_bites):
        center = _sample_pixel(rng, boundary)
        if center is None:
            continue
        _paint_disk(marginal, center, int(rng.integers(min_radius, max_radius + 1)))
    marginal = (marginal.astype(bool) & leaf & (lamina == 0)).astype(np.uint8)
    damage = ((lamina == 1) | (marginal == 1)).astype(np.uint8)
    retained = leaf & (damage == 0)
    if int(damage.sum()) < 20 or int(retained.sum()) < 50:
        raise PipelineStop("Synthetic damage removed too much or too little tissue.")

    frass = np.zeros((height, width), dtype=np.uint8)
    n_frass = int(rng.integers(settings["frass_min"], settings["frass_max"] + 1))
    near_damage = ~binary_erosion(~(damage == 1), iterations=3, border_value=0)
    frass_host = retained & near_damage
    if int(frass_host.sum()) < 10:
        frass_host = retained
    for _ in range(n_frass):
        center = _sample_pixel(rng, frass_host)
        if center is None:
            continue
        _paint_disk(frass, center, int(rng.integers(1, max(2, min_radius // 2) + 1)))
    frass = (frass.astype(bool) & retained).astype(np.uint8)
    if int(frass.sum()) < 4:
        raise PipelineStop("Synthetic frass could not be placed on retained tissue.")

    necrosis = np.zeros((height, width), dtype=np.uint8)
    necrosis_host = retained.copy()
    center = _sample_pixel(rng, necrosis_host)
    if center is None:
        raise PipelineStop("Synthetic necrosis could not be placed on retained tissue.")
    _paint_disk(necrosis, center, max(2, min_radius // 2))
    necrosis = (necrosis.astype(bool) & retained).astype(np.uint8)
    if int(necrosis.sum()) < 4:
        raise PipelineStop("Synthetic necrosis could not be placed on retained tissue.")
    frass = (frass.astype(bool) & retained & (necrosis == 0)).astype(np.uint8)
    if int(frass.sum()) < 4:
        raise PipelineStop("Synthetic frass could not be placed on retained tissue.")

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[leaf] = UNDAMAGED_ID
    mask[lamina == 1] = LAMINA_ID
    mask[marginal == 1] = MARGINAL_ID
    mask[necrosis == 1] = NECROSIS_ID
    mask[frass == 1] = FRASS_ID
    image = rgb.copy()
    background_color = np.median(rgb[~leaf], axis=0).astype(np.uint8)
    image[(lamina == 1) | (marginal == 1)] = background_color
    image[necrosis == 1] = np.array([90, 60, 40], dtype=np.uint8)
    image[frass == 1] = np.asarray(settings["frass_rgb"], dtype=np.uint8)
    info = {
        "n_polygons": n_polygons,
        "n_circles": n_circles,
        "n_bites": n_bites,
        "n_frass": n_frass,
        "min_radius": min_radius,
        "max_radius": max_radius,
        "marginal_pixels": int((mask == MARGINAL_ID).sum()),
        "lamina_pixels": int((mask == LAMINA_ID).sum()),
        "necrosis_pixels": int((mask == NECROSIS_ID).sum()),
        "damage_pixels": int(((mask == MARGINAL_ID) | (mask == LAMINA_ID)).sum()),
        "frass_pixels": int((mask == FRASS_ID).sum()),
        "undamaged_pixels": int((mask == UNDAMAGED_ID).sum()),
        "frass_origin": "synthetic",
        "necrosis_origin": "synthetic",
    }
    return image, mask, info


def save_rgb(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path)


def make_rng(master_seed, leaf_id, variant_index, attempt):
    return np.random.default_rng(stable_seed(master_seed, leaf_id, variant_index, attempt))
