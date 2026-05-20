from __future__ import annotations

import numpy as np
from scipy import ndimage

from filter_rod_boundary.models import DetectionConfig, RodAlignment, RodRoi


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)

    sizes = np.bincount(labels.ravel())
    if sizes.size <= 1:
        return np.zeros_like(mask, dtype=bool)

    sizes[0] = 0
    largest = int(np.argmax(sizes))
    return labels == largest


def _rod_mask(gray: np.ndarray) -> np.ndarray:
    image = gray.astype(np.float32)
    high = np.percentile(image, 99)
    low = np.percentile(image, 50)
    threshold = low + 0.35 * max(1.0, high - low)

    mask = image > threshold
    height, width = mask.shape
    close_width = max(9, width // 120)
    close_height = max(3, height // 180)
    mask = ndimage.binary_closing(mask, structure=np.ones((close_height, close_width), dtype=bool))
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    return _largest_component(mask)


def fallback_alignment(roi: RodRoi, shape: tuple[int, int]) -> RodAlignment:
    center_y = (roi.y0 + roi.y1) / 2.0
    return RodAlignment(
        angle_deg=0.0,
        used=False,
        axis_x=1.0,
        axis_y=0.0,
        center_y=center_y,
        left_s=float(roi.x0),
        right_s=float(roi.x1),
        left_x=float(roi.x0),
        right_x=float(roi.x1),
    )


def estimate_rod_alignment(gray: np.ndarray, roi: RodRoi, cfg: DetectionConfig) -> RodAlignment:
    if not cfg.enable_alignment:
        return fallback_alignment(roi, gray.shape)

    mask = _rod_mask(gray)
    ys, xs = np.where(mask)
    if xs.size < 20:
        return fallback_alignment(roi, gray.shape)

    coords = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    centered = coords - coords.mean(axis=0)
    cov = centered.T @ centered / max(1, len(coords) - 1)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, int(np.argmax(values))].astype(np.float64)
    if axis[0] < 0:
        axis = -axis

    norm = float(np.linalg.norm(axis))
    if norm <= 1e-9:
        return fallback_alignment(roi, gray.shape)
    axis = axis / norm
    axis_x = float(axis[0])
    axis_y = float(axis[1])
    if abs(axis_x) < 1e-6:
        return fallback_alignment(roi, gray.shape)

    angle_deg = float(np.degrees(np.arctan2(axis_y, axis_x)))
    if abs(angle_deg) < cfg.min_alignment_angle_deg:
        return fallback_alignment(roi, gray.shape)

    projection = coords @ axis
    left_s = float(np.min(projection))
    right_s = float(np.max(projection))
    center_y = float(np.mean(ys))
    width = gray.shape[1]
    left_x = float(np.clip((left_s - center_y * axis_y) / axis_x, 0, width - 1))
    right_x = float(np.clip((right_s - center_y * axis_y) / axis_x, 0, width - 1))

    return RodAlignment(
        angle_deg=angle_deg,
        used=True,
        axis_x=axis_x,
        axis_y=axis_y,
        center_y=center_y,
        left_s=left_s,
        right_s=right_s,
        left_x=left_x,
        right_x=right_x,
    )


def rotate_to_alignment(gray: np.ndarray, alignment: RodAlignment) -> np.ndarray:
    if not alignment.used:
        return gray
    rotated = ndimage.rotate(
        gray.astype(np.float32),
        alignment.angle_deg,
        reshape=False,
        order=1,
        mode="constant",
        cval=0.0,
    )
    return np.clip(rotated, 0, 255).astype(gray.dtype)
