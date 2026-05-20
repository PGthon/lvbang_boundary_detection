from pathlib import Path

import numpy as np

from filter_rod_boundary.bmp_io import read_gray_bmp
from filter_rod_boundary.detector import _select_peaks, detect_segments, estimate_rod_roi
from filter_rod_boundary.models import DetectionConfig
from filter_rod_boundary.visualize import make_overlay, save_response_debug


def make_synthetic_image(
    width: int = 360,
    height: int = 160,
    lines: tuple[int, ...] = (80, 130, 250, 300),
) -> np.ndarray:
    image = np.zeros((height, width), dtype=np.uint8)
    image[62:100, 30:330] = 145
    ramp = np.linspace(0, 35, 300, dtype=np.uint8)
    image[62:100, 30:330] = np.clip(image[62:100, 30:330] + ramp[None, :], 0, 255)
    for x in lines:
        image[62:100, x - 1 : x + 2] = 230
    image[20:45, 120:150] = 210
    image[112:135, 250:280] = 180
    return image


def test_estimate_rod_roi_finds_horizontal_body() -> None:
    cfg = DetectionConfig(end_margin_ratio=0.05)
    image = make_synthetic_image()

    roi = estimate_rod_roi(image, cfg)

    assert 50 <= roi.y0 <= 70
    assert 92 <= roi.y1 <= 108
    assert 20 <= roi.x0 <= 40
    assert 320 <= roi.x1 <= 340


def test_default_config_expects_four_internal_lines() -> None:
    assert DetectionConfig().expected_lines == 4


def test_detect_segments_finds_four_internal_lines() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()

    result = detect_segments(image, "synthetic.bmp", cfg)

    assert result.status == "ok"
    assert len(result.lines) == 4
    xs = [line.x for line in result.lines]
    assert xs == sorted(xs)
    np.testing.assert_allclose(xs, [80, 130, 250, 300], atol=3)
    assert min(line.confidence for line in result.lines) > 0.5


def test_peak_selection_prefers_expected_spacing_over_strong_false_peak() -> None:
    cfg = DetectionConfig(min_peak_distance=20, end_margin_ratio=0.05)
    x = np.arange(0, 400, dtype=np.int32)
    response = np.zeros(400, dtype=np.float32)
    response[[80, 130, 270, 320]] = [1.0, 0.8, 0.75, 0.35]
    response[180] = 0.9

    selected_x, _, _ = _select_peaks(x, response, cfg)

    assert selected_x == [80, 130, 270, 320]


def test_peak_selection_rejects_strong_left_false_peak_when_spacing_is_wrong() -> None:
    cfg = DetectionConfig(min_peak_distance=80, end_margin_ratio=0.05)
    x = np.arange(148, 1805, dtype=np.int32)
    response = np.zeros(len(x), dtype=np.float32)
    response[280 - 148] = 0.740
    response[[572 - 148, 748 - 148, 1343 - 148, 1532 - 148]] = [0.179, 0.380, 0.498, 0.252]

    selected_x, _, _ = _select_peaks(x, response, cfg)

    assert selected_x == [572, 748, 1343, 1532]


def test_make_overlay_draws_detected_lines() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()
    result = detect_segments(image, "synthetic.bmp", cfg)

    overlay = make_overlay(image, result)

    assert overlay.shape == (image.shape[0], image.shape[1], 3)
    for line in result.lines:
        assert overlay[result.roi.y0 + 2, line.x, 0] == 255
        assert overlay[result.roi.y0 + 2, line.x, 1] < 80


def test_save_response_debug_writes_bmp(tmp_path: Path) -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()
    result = detect_segments(image, "synthetic.bmp", cfg)
    out = tmp_path / "response.bmp"

    save_response_debug(out, result)

    debug = read_gray_bmp(out)
    assert debug.shape[0] == 220
    assert debug.shape[1] >= 200
