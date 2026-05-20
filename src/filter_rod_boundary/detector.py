from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks, peak_prominences

from filter_rod_boundary.alignment import estimate_rod_alignment
from filter_rod_boundary.models import DetectionConfig, DetectionResult, DetectedLine, RodEndpoints, RodRoi


def _odd_at_least(value: int, minimum: int = 3) -> int:
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


def _largest_true_run(mask: np.ndarray) -> tuple[int, int]:
    best_start = 0
    best_len = 0
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        if (not value or idx == len(mask) - 1) and start is not None:
            end = idx + 1 if value and idx == len(mask) - 1 else idx
            run_len = end - start
            if run_len > best_len:
                best_start = start
                best_len = run_len
            start = None
    return best_start, best_start + best_len


def estimate_rod_roi(gray: np.ndarray, cfg: DetectionConfig) -> RodRoi:
    image = gray.astype(np.float32)
    high = np.percentile(image, 99)
    low = np.percentile(image, 50)
    threshold = low + 0.35 * max(1.0, high - low)

    row_score = np.mean(image > threshold, axis=1)
    row_score = ndimage.uniform_filter1d(row_score, size=_odd_at_least(cfg.row_smooth), mode="nearest")
    row_mask = row_score > max(0.03, 0.35 * float(row_score.max()))
    y0, y1 = _largest_true_run(row_mask)
    if y1 - y0 < 8:
        y0 = max(0, int(gray.shape[0] * 0.35))
        y1 = min(gray.shape[0], int(gray.shape[0] * 0.70))

    band = image[y0:y1]
    col_score = np.mean(band > threshold, axis=0)
    col_score = ndimage.uniform_filter1d(col_score, size=21, mode="nearest")
    col_mask = col_score > max(0.08, 0.35 * float(col_score.max()))
    x0, x1 = _largest_true_run(col_mask)
    if x1 - x0 < gray.shape[1] * 0.25:
        x0 = int(gray.shape[1] * 0.10)
        x1 = int(gray.shape[1] * 0.90)

    return RodRoi(int(x0), int(y0), int(x1), int(y1))


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    value_min = float(values.min()) if values.size else 0.0
    value_max = float(values.max()) if values.size else 0.0
    if value_max <= value_min:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - value_min) / (value_max - value_min)).astype(np.float32)


def _response_band(gray: np.ndarray, roi: RodRoi, cfg: DetectionConfig) -> np.ndarray:
    if cfg.response_band_half_height <= 0:
        return gray[roi.y0 : roi.y1, roi.x0 : roi.x1]

    center_y = (roi.y0 + roi.y1) // 2
    y0 = max(roi.y0, center_y - cfg.response_band_half_height)
    y1 = min(roi.y1, center_y + cfg.response_band_half_height + 1)
    if y1 <= y0:
        return gray[roi.y0 : roi.y1, roi.x0 : roi.x1]
    return gray[y0:y1, roi.x0 : roi.x1]


def compute_line_response(gray: np.ndarray, roi: RodRoi, cfg: DetectionConfig) -> tuple[np.ndarray, np.ndarray]:
    roi_img = _response_band(gray, roi, cfg).astype(np.float32)
    col_mean = roi_img.mean(axis=0)
    smooth_bg = ndimage.uniform_filter1d(col_mean, size=_odd_at_least(cfg.background_window), mode="nearest")
    bright_line = np.maximum(0.0, col_mean - smooth_bg)
    derivative_peak = np.abs(np.gradient(col_mean))
    response = bright_line + cfg.derivative_weight * derivative_peak
    response = ndimage.uniform_filter1d(response, size=_odd_at_least(cfg.response_smooth), mode="nearest")
    if float(response.max()) > float(response.min()):
        response = (response - response.min()) / (response.max() - response.min())
    x = np.arange(roi.x0, roi.x1, dtype=np.int32)
    return x, response.astype(np.float32)


def _parabolic_peak_x(x: np.ndarray, values: np.ndarray, peak_idx: int) -> float:
    if peak_idx <= 0 or peak_idx >= len(values) - 1:
        return float(x[peak_idx])

    left = float(values[peak_idx - 1])
    center = float(values[peak_idx])
    right = float(values[peak_idx + 1])
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-12:
        return float(x[peak_idx])

    offset = 0.5 * (left - right) / denominator
    offset = float(np.clip(offset, -1.0, 1.0))
    step = float(x[peak_idx + 1] - x[peak_idx])
    return float(x[peak_idx]) + offset * step


def _select_peaks(x: np.ndarray, response: np.ndarray, cfg: DetectionConfig) -> tuple[list[float], list[float], list[int]]:
    margin = max(1, int(len(response) * cfg.end_margin_ratio), cfg.min_peak_distance)
    valid = np.zeros_like(response, dtype=bool)
    valid[margin : len(response) - margin] = True
    working = np.where(valid, response, 0.0)

    peaks, _ = find_peaks(working, distance=cfg.min_peak_distance)
    if len(peaks) == 0:
        return [], [], []

    prominences = peak_prominences(working, peaks)[0]
    strength = working[peaks] + prominences
    confidence_by_peak = {
        int(peak_idx): float(np.clip(working[peak_idx] + prominence, 0.0, 1.0))
        for peak_idx, prominence in zip(peaks, prominences)
    }
    if len(peaks) <= cfg.expected_lines:
        chosen = sorted(int(peak_idx) for peak_idx in peaks)
    elif len(cfg.spacing_prior) == cfg.expected_lines - 1:
        chosen = _select_by_strength_and_spacing(peaks, strength, x, cfg)
    else:
        order = np.argsort(strength)[::-1]
        chosen = []
        for peak_idx in peaks[order]:
            if all(abs(int(peak_idx) - int(other)) >= cfg.min_peak_distance for other in chosen):
                chosen.append(int(peak_idx))
            if len(chosen) == cfg.expected_lines:
                break

    chosen.sort()
    confidences = [confidence_by_peak[idx] for idx in chosen]
    candidate_x = [int(x[idx]) for idx in peaks]
    selected_x = [_parabolic_peak_x(x, working, idx) for idx in chosen]
    return selected_x, confidences, candidate_x


def _select_by_strength_and_spacing(
    peaks: np.ndarray,
    strength: np.ndarray,
    x: np.ndarray,
    cfg: DetectionConfig,
) -> list[int]:
    strength_by_peak = {int(peak_idx): float(value) for peak_idx, value in zip(peaks, strength)}
    width = max(1.0, float(x[-1] - x[0]))
    tolerance = max(0.01, cfg.spacing_prior_tolerance)
    best_score = -float("inf")
    best_combo: tuple[int, ...] | None = None

    for combo in combinations((int(peak_idx) for peak_idx in peaks), cfg.expected_lines):
        xs = [float(x[idx]) for idx in combo]
        distances = np.diff(xs) / width
        spacing_error = float(np.mean(((distances - np.asarray(cfg.spacing_prior)) / tolerance) ** 2))
        signal_score = sum(strength_by_peak[idx] for idx in combo)
        score = signal_score - cfg.spacing_penalty_weight * spacing_error
        if score > best_score:
            best_score = score
            best_combo = combo

    return list(best_combo or ())


def _estimate_segment_prior_endpoints(
    lines: list[DetectedLine],
    image_width: int,
    cfg: DetectionConfig,
) -> RodEndpoints | None:
    prior = np.asarray(cfg.segment_length_prior, dtype=np.float64)
    if not cfg.enable_segment_prior_endpoints:
        return None
    if len(lines) != cfg.expected_lines or prior.size != cfg.expected_lines + 1:
        return None

    line_xs = np.asarray(sorted(float(line.x) for line in lines), dtype=np.float64)
    internal_distances = np.diff(line_xs)
    internal_prior = prior[1:-1]
    denominator = float(np.sum(internal_prior * internal_prior))
    if denominator <= 1e-12 or np.any(internal_distances <= 0):
        return None

    total_length = float(np.sum(internal_distances * internal_prior) / denominator)
    if total_length <= 0:
        return None

    left_x = float(line_xs[0] - total_length * prior[0])
    right_x = float(line_xs[-1] + total_length * prior[-1])
    left_x = float(np.clip(left_x, 0.0, max(0.0, image_width - 1.0)))
    right_x = float(np.clip(right_x, 0.0, max(0.0, image_width - 1.0)))
    if not left_x < line_xs[0] < line_xs[-1] < right_x:
        return None
    return RodEndpoints(left_x=left_x, right_x=right_x, source="segment_prior")


def _fit_rod_edge_lines(
    gray: np.ndarray,
    roi: RodRoi,
    line_xs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    image = gray.astype(np.float32)
    gradient_y = np.gradient(ndimage.gaussian_filter(image, sigma=(1.4, 1.0)), axis=0)
    y_min = max(0, roi.y0 - 35)
    y_max = min(gray.shape[0], roi.y1 + 35)
    if y_max - y_min < 20:
        return None

    x_start = max(0, int(round(line_xs[0] + 20)))
    x_end = min(gray.shape[1] - 1, int(round(line_xs[-1] - 20)))
    if x_end <= x_start:
        return None

    top_points: list[tuple[int, int]] = []
    bottom_points: list[tuple[int, int]] = []
    for x in range(x_start, x_end, 8):
        column = gradient_y[y_min:y_max, x]
        if column.size < 20:
            continue

        top_idx = int(np.argmax(column))
        bottom_search_start = top_idx + 20
        if bottom_search_start >= column.size:
            continue
        bottom_idx = bottom_search_start + int(np.argmin(column[bottom_search_start:]))
        top_y = y_min + top_idx
        bottom_y = y_min + bottom_idx
        separation = bottom_y - top_y
        if 35 <= separation <= 120 and column[top_idx] > 3.0 and -column[bottom_idx] > 3.0:
            top_points.append((x, top_y))
            bottom_points.append((x, bottom_y))

    if len(top_points) < 8:
        return None

    top_x = np.asarray([point[0] for point in top_points], dtype=np.float64)
    top_y = np.asarray([point[1] for point in top_points], dtype=np.float64)
    bottom_x = np.asarray([point[0] for point in bottom_points], dtype=np.float64)
    bottom_y = np.asarray([point[1] for point in bottom_points], dtype=np.float64)
    return np.polyfit(top_x, top_y, 1), np.polyfit(bottom_x, bottom_y, 1)


def _edge_score_along_rod(
    gray: np.ndarray,
    top_line: np.ndarray,
    bottom_line: np.ndarray,
    x_start: int,
    x_end: int,
) -> np.ndarray:
    image = gray.astype(np.float32)
    gradient_y = np.gradient(ndimage.gaussian_filter(image, sigma=(1.2, 1.0)), axis=0)
    height, width = gray.shape
    score = np.zeros(width, dtype=np.float32)
    x_start = max(0, x_start)
    x_end = min(width, x_end)

    for x in range(x_start, x_end):
        top_y = int(round(top_line[0] * x + top_line[1]))
        bottom_y = int(round(bottom_line[0] * x + bottom_line[1]))
        if top_y < 4 or bottom_y >= height - 4 or bottom_y <= top_y + 20:
            continue

        top_response = max(0.0, float(np.max(gradient_y[top_y - 4 : top_y + 5, x])))
        bottom_response = max(0.0, float(np.max(-gradient_y[bottom_y - 4 : bottom_y + 5, x])))
        inside = image[top_y + 5 : bottom_y - 5, x]
        outside = np.concatenate(
            [
                image[max(0, top_y - 25) : top_y - 5, x],
                image[bottom_y + 5 : min(height, bottom_y + 25), x],
            ]
        )
        contrast = 0.0
        if inside.size and outside.size:
            contrast = max(0.0, float(inside.mean()) - float(outside.mean()))
        score[x] = top_response + bottom_response + 0.04 * contrast

    return ndimage.uniform_filter1d(score, size=11, mode="nearest").astype(np.float32)


def _rod_interior_y_bounds(
    top_line: np.ndarray,
    bottom_line: np.ndarray,
    x: int,
    image_height: int,
) -> tuple[int, int] | None:
    top_y = int(round(top_line[0] * x + top_line[1]))
    bottom_y = int(round(bottom_line[0] * x + bottom_line[1]))
    if bottom_y <= top_y + 20:
        return None

    pad = max(6, int((bottom_y - top_y) * 0.18))
    y0 = max(0, top_y + pad)
    y1 = min(image_height, bottom_y - pad)
    if y1 <= y0 + 5:
        return None
    return y0, y1


def _end_face_score_along_rod(
    gray: np.ndarray,
    top_line: np.ndarray,
    bottom_line: np.ndarray,
    x_start: int,
    x_end: int,
) -> np.ndarray:
    image = gray.astype(np.float32)
    horizontal_gradient = np.gradient(ndimage.gaussian_filter(image, sigma=(1.0, 1.2)), axis=1)
    height, width = gray.shape
    score = np.zeros(width, dtype=np.float32)
    x_start = max(0, x_start)
    x_end = min(width, x_end)

    for x in range(x_start, x_end):
        bounds = _rod_interior_y_bounds(top_line, bottom_line, x, height)
        if bounds is None:
            continue
        y0, y1 = bounds
        score[x] = float(np.mean(np.abs(horizontal_gradient[y0:y1, x])))

    return ndimage.uniform_filter1d(score, size=7, mode="nearest").astype(np.float32)


def _first_end_face_peak(
    score: np.ndarray,
    line_x: float,
    side: str,
    cfg: DetectionConfig,
) -> int | None:
    search = max(80, int(cfg.endpoint_edge_search_px))
    width = score.size
    line_idx = int(round(line_x))
    min_gap = 35

    if side == "left":
        start = max(0, line_idx - search)
        end = max(0, line_idx - min_gap)
        region = score[start:end]
    else:
        start = min(width - 1, line_idx + min_gap)
        end = min(width - 1, line_idx + search)
        region = score[start:end]
    if region.size < 10:
        return None

    median = float(np.median(region))
    mad = float(np.median(np.abs(region - median)))
    threshold = max(4.0, median + max(1.2, 4.0 * mad))
    distance = max(8, min(24, int(cfg.endpoint_edge_run_px // 2)))
    prominence = max(0.8, 2.0 * mad)
    peaks, _ = find_peaks(region, height=threshold, distance=distance, prominence=prominence)
    if len(peaks) == 0:
        peaks, _ = find_peaks(region, height=float(np.percentile(region, 85)), distance=distance)
    if len(peaks) == 0:
        return None

    peak_idx = int(peaks[-1] if side == "left" else peaks[0])
    return int(start + peak_idx)


def _choose_endpoint_candidate(
    edge_x: int | None,
    face_x: int | None,
    side: str,
    cfg: DetectionConfig,
) -> int | None:
    if face_x is None:
        return edge_x
    if edge_x is None:
        return face_x

    if side == "left":
        max_late_face_px = max(35, int(round(cfg.endpoint_edge_run_px * 1.25)))
        max_early_face_px = max(20, int(round(cfg.endpoint_edge_run_px * 0.75)))
        if face_x < edge_x - max_early_face_px or face_x > edge_x + max_late_face_px:
            return edge_x
        return face_x

    if face_x <= edge_x:
        return face_x
    return edge_x


def _first_sustained_edge_run(
    score: np.ndarray,
    line_x: float,
    side: str,
    threshold: float,
    cfg: DetectionConfig,
) -> int | None:
    run = max(12, int(cfg.endpoint_edge_run_px))
    search = max(run + 40, int(cfg.endpoint_edge_search_px))
    width = score.size

    if side == "left":
        start = max(0, int(round(line_x)) - search)
        end = max(0, int(round(line_x)) - 15)
        for x in range(start, end):
            local = score[x : min(width, x + run)]
            bridge = score[x : int(round(line_x))]
            if local.size >= run // 2 and bridge.size:
                if float(np.mean(local > threshold)) > 0.50 and float(np.mean(bridge > threshold)) > 0.40:
                    return x
    else:
        start = min(width - 1, int(round(line_x)) + 15)
        end = min(width - 1, int(round(line_x)) + search)
        for x in range(end, start, -1):
            local = score[max(0, x - run) : x]
            bridge = score[int(round(line_x)) : x]
            if local.size >= run // 2 and bridge.size:
                if float(np.mean(local > threshold)) > 0.50 and float(np.mean(bridge > threshold)) > 0.40:
                    return x
    return None


def _estimate_image_edge_endpoints(
    gray: np.ndarray,
    roi: RodRoi,
    lines: list[DetectedLine],
    cfg: DetectionConfig,
) -> RodEndpoints | None:
    if not cfg.enable_image_edge_endpoints or len(lines) != cfg.expected_lines:
        return None

    line_xs = np.asarray(sorted(float(line.x) for line in lines), dtype=np.float64)
    edge_lines = _fit_rod_edge_lines(gray, roi, line_xs)
    if edge_lines is None:
        return None

    x_start = int(round(line_xs[0])) - cfg.endpoint_edge_search_px
    x_end = int(round(line_xs[-1])) + cfg.endpoint_edge_search_px
    score = _edge_score_along_rod(gray, edge_lines[0], edge_lines[1], x_start, x_end)
    end_face_score = _end_face_score_along_rod(gray, edge_lines[0], edge_lines[1], x_start, x_end)
    body_score = float(np.percentile(score[int(line_xs[1]) : int(line_xs[2])], 30))
    threshold = max(2.5, body_score * 0.45)

    edge_left_x = _first_sustained_edge_run(score, line_xs[0], "left", threshold, cfg)
    edge_right_x = _first_sustained_edge_run(score, line_xs[-1], "right", threshold, cfg)
    face_left_x = _first_end_face_peak(end_face_score, line_xs[0], "left", cfg)
    face_right_x = _first_end_face_peak(end_face_score, line_xs[-1], "right", cfg)
    left_x = _choose_endpoint_candidate(edge_left_x, face_left_x, "left", cfg)
    right_x = _choose_endpoint_candidate(edge_right_x, face_right_x, "right", cfg)
    if left_x is None or right_x is None:
        return None
    if not left_x < line_xs[0] < line_xs[-1] < right_x:
        return None
    return RodEndpoints(left_x=float(left_x), right_x=float(right_x), source="image_edge")


def detect_segments(gray: np.ndarray, image_path: str, cfg: DetectionConfig | None = None) -> DetectionResult:
    cfg = cfg or DetectionConfig()
    roi = estimate_rod_roi(gray, cfg)
    alignment = estimate_rod_alignment(gray, roi, cfg)
    response_x, response_y = compute_line_response(gray, roi, cfg)
    selected_x, confidences, candidate_x = _select_peaks(response_x, response_y, cfg)

    lines = [
        DetectedLine(x=x_value, confidence=conf, response=conf)
        for x_value, conf in zip(selected_x, confidences)
    ]
    endpoints = _estimate_image_edge_endpoints(gray, roi, lines, cfg)
    if endpoints is None:
        endpoints = _estimate_segment_prior_endpoints(lines, gray.shape[1], cfg)
    overall = float(min(confidences)) if confidences else 0.0
    if len(lines) != cfg.expected_lines:
        status = "failed"
    elif overall >= cfg.min_ok_confidence:
        status = "ok"
    elif overall >= cfg.min_low_confidence:
        status = "low_confidence"
    else:
        status = "failed"

    return DetectionResult(
        image_path=image_path,
        status=status,
        roi=roi,
        lines=lines,
        overall_confidence=overall,
        response_x=response_x,
        response_y=response_y,
        candidate_x=candidate_x,
        alignment=alignment,
        endpoints=endpoints,
    )
