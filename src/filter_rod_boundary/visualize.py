from __future__ import annotations

from pathlib import Path

import numpy as np

from filter_rod_boundary.bmp_io import write_rgb_bmp
from filter_rod_boundary.measurements import rod_endpoint_xs, segment_boundary_xs, segment_lengths_px
from filter_rod_boundary.models import DetectionResult

DISTANCE_COLOR = np.array([20, 220, 90], dtype=np.uint8)
ENDPOINT_COLOR = np.array([255, 160, 0], dtype=np.uint8)
ROI_COLOR = np.array([0, 180, 255], dtype=np.uint8)
TEXT_SHADOW_COLOR = np.array([0, 70, 25], dtype=np.uint8)

_GLYPHS = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    "p": ("110", "101", "110", "100", "100"),
    "x": ("101", "101", "010", "101", "101"),
}


def _to_rgb(gray: np.ndarray) -> np.ndarray:
    base = np.asarray(gray, dtype=np.uint8)
    return np.repeat(base[:, :, None], 3, axis=2)


def _text_size(text: str, scale: int) -> tuple[int, int]:
    glyph_width = 3 * scale
    glyph_height = 5 * scale
    if not text:
        return 0, glyph_height
    return len(text) * glyph_width + (len(text) - 1) * scale, glyph_height


def _draw_text(rgb: np.ndarray, x: int, y: int, text: str, color: np.ndarray, scale: int = 2) -> None:
    cursor_x = x
    for char in text:
        glyph = _GLYPHS.get(char)
        if glyph is None:
            cursor_x += 4 * scale
            continue
        for row_idx, row in enumerate(glyph):
            for col_idx, value in enumerate(row):
                if value != "1":
                    continue
                y0 = y + row_idx * scale
                x0 = cursor_x + col_idx * scale
                y1 = min(rgb.shape[0], y0 + scale)
                x1 = min(rgb.shape[1], x0 + scale)
                if y1 > 0 and x1 > 0:
                    rgb[max(0, y0) : y1, max(0, x0) : x1] = color
        cursor_x += 4 * scale


def _draw_distance_markers(rgb: np.ndarray, result: DetectionResult) -> None:
    boundary_xs = segment_boundary_xs(result)
    if len(boundary_xs) < 2:
        return

    y0, y1 = result.roi.y0, result.roi.y1
    height = rgb.shape[0]
    width = rgb.shape[1]
    lengths = segment_lengths_px(result)
    for idx, (left, right) in enumerate(zip(boundary_xs, boundary_xs[1:])):
        left_x = int(round(left))
        right_x = int(round(right))
        if right_x <= left_x:
            continue

        marker_y = y0 + 10 + idx * 10
        if y1 - y0 > 4:
            marker_y = int(np.clip(marker_y, y0 + 2, y1 - 2))
        marker_y = int(np.clip(marker_y, 0, height - 1))

        x_start = max(0, left_x)
        x_end = min(width - 1, right_x)
        rgb[marker_y, x_start : x_end + 1] = DISTANCE_COLOR
        for tick_x in (x_start, x_end):
            tick_y0 = max(0, marker_y - 3)
            tick_y1 = min(height, marker_y + 4)
            rgb[tick_y0:tick_y1, tick_x : min(width, tick_x + 1)] = DISTANCE_COLOR

        length = lengths[idx] if idx < len(lengths) else right - left
        label = f"{int(round(length))}px"
        text_width, text_height = _text_size(label, scale=2)
        label_x = int(round((left_x + right_x - text_width) / 2))
        label_x = int(np.clip(label_x, 0, max(0, width - text_width)))
        label_y = marker_y - text_height - 2
        if label_y < 0:
            label_y = min(height - text_height, marker_y + 2)
        label_y = int(np.clip(label_y, 0, max(0, height - text_height)))
        _draw_text(rgb, label_x + 1, label_y + 1, label, TEXT_SHADOW_COLOR, scale=2)
        _draw_text(rgb, label_x, label_y, label, DISTANCE_COLOR, scale=2)


def _draw_roi_frame(rgb: np.ndarray, result: DetectionResult) -> None:
    height, width = rgb.shape[:2]
    x0 = int(np.clip(result.roi.x0, 0, width - 1))
    x1 = int(np.clip(result.roi.x1, 0, width - 1))
    y0 = int(np.clip(result.roi.y0, 0, height - 1))
    y1 = int(np.clip(result.roi.y1, 0, height - 1))
    if x1 < x0 or y1 < y0:
        return

    rgb[y0 : min(height, y0 + 2), x0 : min(width, x1 + 1)] = ROI_COLOR
    rgb[max(0, y1 - 1) : min(height, y1 + 1), x0 : min(width, x1 + 1)] = ROI_COLOR
    rgb[y0 : min(height, y1 + 1), x0 : min(width, x0 + 2)] = ROI_COLOR
    rgb[y0 : min(height, y1 + 1), max(0, x1 - 1) : min(width, x1 + 1)] = ROI_COLOR


def make_overlay(gray: np.ndarray, result: DetectionResult) -> np.ndarray:
    rgb = _to_rgb(gray)
    y0, y1 = result.roi.y0, result.roi.y1
    _draw_roi_frame(rgb, result)

    for end_x in rod_endpoint_xs(result):
        x = int(round(end_x))
        x_start = max(0, x - 2)
        x_end = min(rgb.shape[1], x + 3)
        rgb[y0:y1, x_start:x_end] = ENDPOINT_COLOR

    for line in result.lines:
        x = int(line.x)
        x_start = max(0, x - 2)
        x_end = min(rgb.shape[1], x + 3)
        rgb[y0:y1, x_start:x_end] = [255, 32, 32]
    _draw_distance_markers(rgb, result)
    return rgb


def save_overlay(path: str | Path, gray: np.ndarray, result: DetectionResult) -> None:
    write_rgb_bmp(path, make_overlay(gray, result))


def save_response_debug(path: str | Path, result: DetectionResult) -> None:
    width = max(200, int(result.response_y.size))
    height = 220
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    values = result.response_y
    if values.size == 0:
        write_rgb_bmp(path, canvas)
        return

    xs = np.linspace(0, width - 1, values.size).astype(int)
    ys = (height - 20 - values * (height - 40)).astype(int)
    for idx in range(1, len(xs)):
        x0, x1 = xs[idx - 1], xs[idx]
        y0, y1 = ys[idx - 1], ys[idx]
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for step in range(steps + 1):
            x = int(round(x0 + (x1 - x0) * step / steps))
            y = int(round(y0 + (y1 - y0) * step / steps))
            if 0 <= x < width and 0 <= y < height:
                canvas[y, x] = [30, 90, 220]

    response_start = int(result.response_x[0]) if result.response_x.size else 0
    response_span = max(1, int(result.response_x[-1] - result.response_x[0])) if result.response_x.size else 1
    for line in result.lines:
        x_plot = int((line.x - response_start) / response_span * (width - 1))
        canvas[:, max(0, x_plot - 1) : min(width, x_plot + 2)] = [220, 40, 40]
    write_rgb_bmp(path, canvas)
