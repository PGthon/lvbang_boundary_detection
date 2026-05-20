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
