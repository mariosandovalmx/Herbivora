"""Adaptive leaf-versus-background prior for one leaf on white or yellow paper.

The background color is estimated from the photograph. Nothing here assumes a
fixed green hue, so pale, dark, and senescent laminae stay eligible while a
shadow that keeps the paper's chromaticity does not.
"""

from __future__ import annotations

import cv2
import numpy as np


def _odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1


def _chroma(image_bgr: np.ndarray) -> np.ndarray:
    pixels = image_bgr.astype(np.float32)
    return pixels / (pixels.sum(axis=2, keepdims=True) + 1e-3)


def _mad(values: np.ndarray, median: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.ones(median.shape, dtype=np.float32)
    return np.maximum(np.median(np.abs(values - median), axis=0), 1e-3)


def _distance(values: np.ndarray, median: np.ndarray, scale: np.ndarray) -> np.ndarray:
    delta = (values - median) / np.maximum(scale, 1e-3)
    return np.sqrt(np.square(delta).sum(axis=-1))


def _border(shape: tuple[int, int], band: int) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    band = max(1, min(band, height // 2, width // 2))
    mask[:band, :] = True
    mask[-band:, :] = True
    mask[:, :band] = True
    mask[:, -band:] = True
    return mask


def _clear_box(mask: np.ndarray, bbox: tuple[int, int, int, int] | None) -> None:
    if bbox is None:
        return
    x, y, w, h = bbox
    height, width = mask.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(width, int(x + w)), min(height, int(y + h))
    mask[y1:y2, x1:x2] = False


def _sample_mask(
    border: np.ndarray,
    lightness: np.ndarray,
    texture: np.ndarray,
    excluded: np.ndarray,
) -> np.ndarray:
    usable = border & ~excluded
    if int(usable.sum()) < 20:
        return usable
    texture_cut = float(np.percentile(texture[usable], 40))
    smooth = usable & (texture <= texture_cut)
    if int(smooth.sum()) < 20:
        smooth = usable
    light_cut = float(np.percentile(lightness[smooth], 50))
    bright = smooth & (lightness >= light_cut)
    if int(bright.sum()) < 20:
        return smooth
    return bright


def _drop_specks(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return mask
    kept = np.zeros(mask.shape, dtype=bool)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
            kept[labels == label] = True
    return kept


def _bbox(mask: np.ndarray, margin: int) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    height, width = mask.shape[:2]
    return (
        max(0, int(xs.min()) - margin),
        max(0, int(ys.min()) - margin),
        min(width, int(xs.max()) + 1 + margin),
        min(height, int(ys.max()) + 1 + margin),
    )


def _interior_point(mask: np.ndarray) -> tuple[int, int] | None:
    if not mask.any():
        return None
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(distance.argmax()), distance.shape)
    return int(x), int(y)


def _positive_points(mask: np.ndarray, lightness: np.ndarray, limit: int) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    center = _interior_point(mask)
    if center is not None:
        points.append(center)
    values = lightness[mask]
    if values.size:
        dark_cut, light_cut = np.percentile(values, [30, 70])
        for part in (mask & (lightness <= dark_cut), mask & (lightness >= light_cut)):
            point = _interior_point(part)
            if point is not None:
                points.append(point)
    unique: list[tuple[int, int]] = []
    for point in points:
        if point not in unique:
            unique.append(point)
    return unique[:limit]


def _negative_points(
    reliable_background: np.ndarray,
    box: tuple[int, int, int, int] | None,
    circle_bbox: tuple[int, int, int, int] | None,
    limit: int,
) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    if circle_bbox is not None:
        x, y, w, h = circle_bbox
        points.append((int(x + w / 2), int(y + h / 2)))
    ys, xs = np.nonzero(reliable_background)
    if len(xs):
        if box is not None:
            x1, y1, x2, y2 = box
            outside = ~((xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2))
            if int(outside.sum()) >= 4:
                xs, ys = xs[outside], ys[outside]
        if len(xs):
            order = np.linspace(0, len(xs) - 1, num=min(limit, len(xs)), dtype=int)
            for index in order:
                points.append((int(xs[index]), int(ys[index])))
    unique: list[tuple[int, int]] = []
    height, width = reliable_background.shape[:2]
    for x, y in points:
        x = min(max(0, x), width - 1)
        y = min(max(0, y), height - 1)
        if (x, y) not in unique:
            unique.append((x, y))
    return unique[: limit + 1]


def _local_paper(image_bgr: np.ndarray) -> np.ndarray:
    """Rebuild the bright paper, including its illumination gradient, behind a darker leaf."""
    height, width = image_bgr.shape[:2]
    scale = min(1.0, 512.0 / max(height, width))
    small = cv2.resize(
        image_bgr,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    # The close has to cross the lamina. Below about half the short side, the
    # middle of a broad leaf stays leaf-colored and is then treated as paper.
    kernel_size = _odd(0.50 * min(small.shape[:2]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = np.stack(
        [cv2.morphologyEx(small[:, :, channel], cv2.MORPH_CLOSE, kernel) for channel in range(3)],
        axis=2,
    )
    return cv2.resize(closed, (width, height), interpolation=cv2.INTER_LINEAR)


def _blue_reference(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    blue, green, red = cv2.split(image_bgr)
    blue_i = blue.astype(np.int16)
    return (
        (blue_i > green.astype(np.int16) + 30)
        & (blue_i > red.astype(np.int16) + 30)
        & (hsv[:, :, 1] > 80)
    )


def estimate_leaf_prior(
    image_bgr: np.ndarray,
    *,
    border_frac: float = 0.08,
    chroma_mad_k: float = 6.0,
    shadow_chroma_k: float = 3.5,
    circle_bbox: tuple[int, int, int, int] | None = None,
    min_area_frac: float = 0.0005,
    darkness_min: float = 8.0,
    chroma_min: float = 0.035,
) -> dict:
    """Return leaf tissue contrasted with the local paper color.

    A single global background color treats a white-to-yellow lighting gradient
    as another object. Closing at coarse resolution reconstructs that gradient,
    so only pixels that are both darker than the local paper and chromatically
    different from it become leaf tissue. Smooth shadows keep the paper hue and
    stay outside the mask. ``chroma_mad_k`` and ``shadow_chroma_k`` remain in the
    signature for existing callers. A pale lamina on a lighting gradient can be
    only about 12 Lab units darker than the reconstructed paper, so the darkness
    cut sits below that. Paper pixels in the same range keep the paper chroma
    and stay outside the mask.
    """
    del chroma_mad_k, shadow_chroma_k
    height, width = image_bgr.shape[:2]
    paper = _local_paper(image_bgr)
    pixels = image_bgr.astype(np.float32)
    paper_pixels = paper.astype(np.float32)
    distance = _distance(_chroma(pixels), _chroma(paper_pixels), np.ones(3, np.float32))
    lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    paper_light = cv2.cvtColor(paper, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    darkness = np.clip(paper_light - lightness, 0, None)
    probability = np.clip(
        np.minimum(darkness / (2.0 * darkness_min), distance / (2.0 * chroma_min)),
        0.0,
        1.0,
    ).astype(np.float32)
    mask = (darkness >= darkness_min) & (distance >= chroma_min) & ~_blue_reference(image_bgr)
    _clear_box(mask, circle_bbox)
    _clear_box(probability, circle_bbox)
    min_area = max(16, int(min_area_frac * height * width))
    mask = _drop_specks(mask, min_area)
    band = max(2, int(round(min(height, width) * border_frac)))
    border = _border((height, width), band)
    margin = max(2, int(round(0.03 * max(height, width))))
    box = _bbox(mask, margin)
    reliable = ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    paper_chroma = _chroma(paper_pixels)
    background = np.median(paper_chroma[reliable], axis=0) if reliable.any() else np.median(paper_chroma.reshape(-1, 3), axis=0)
    return {
        "probability": probability,
        "mask": mask,
        "box": box,
        "positive_points": _positive_points(mask, lightness, limit=5),
        "negative_points": _negative_points(reliable, box, circle_bbox, limit=8),
        "background_chroma": background.astype(np.float32),
        "reliable_background": reliable,
        "border": border,
    }
