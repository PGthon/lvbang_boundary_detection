from pathlib import Path

import numpy as np
from scipy import ndimage

from filter_rod_boundary.bmp_io import read_gray_bmp
from filter_rod_boundary.detector import (
    _parabolic_peak_x,
    _select_peaks,
    compute_line_response,
    detect_segments,
    estimate_rod_roi,
)
from filter_rod_boundary.models import DetectionConfig, RodRoi
from filter_rod_boundary.measurements import rod_endpoint_xs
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


def make_tilted_synthetic_image(angle_deg: float = 5.0) -> np.ndarray:
    image = make_synthetic_image(width=460, height=220, lines=(110, 170, 310, 370))
    return ndimage.rotate(image, angle_deg, reshape=False, order=1, mode="constant", cval=0).astype(np.uint8)


def make_clamp_distractor_image() -> np.ndarray:
    image = np.zeros((520, 2100), dtype=np.uint8)
    rod_left = 280
    rod_right = 1820
    y0, y1 = 250, 315
    image[y0:y1, rod_left:rod_right] = 140
    ramp = np.linspace(0, 35, rod_right - rod_left, dtype=np.uint8)
    image[y0:y1, rod_left:rod_right] = np.clip(image[y0:y1, rod_left:rod_right] + ramp[None, :], 0, 255)
    image[230:335, 135:285] = 175
    image[245:325, 170:315] = 120
    for x in (570, 753, 1345, 1532):
        image[y0:y1, x - 2 : x + 3] = 230
    return image


def make_bright_right_distractor_image() -> np.ndarray:
    image = np.zeros((520, 2100), dtype=np.uint8)
    rod_left = 280
    rod_right = 1820
    y0, y1 = 250, 315
    image[y0:y1, rod_left:rod_right] = 140
    ramp = np.linspace(0, 35, rod_right - rod_left, dtype=np.uint8)
    image[y0:y1, rod_left:rod_right] = np.clip(image[y0:y1, rod_left:rod_right] + ramp[None, :], 0, 255)
    image[y0:y1, rod_right:1888] = 225
    image[242:323, 1835:1888] = 235
    for x in (570, 753, 1345, 1532):
        image[y0:y1, x - 2 : x + 3] = 230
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


def test_detect_segments_estimates_endpoints_from_image_edges_when_roi_includes_left_clamp() -> None:
    cfg = DetectionConfig(min_peak_distance=80, end_margin_ratio=0.04)
    image = make_clamp_distractor_image()

    result = detect_segments(image, "clamp.bmp", cfg)
    left_x, right_x = rod_endpoint_xs(result)

    assert result.status == "ok"
    assert result.roi.x0 < 220
    assert result.endpoints is not None
    assert result.endpoints.source == "image_edge"
    assert abs(left_x - 280) < 30
    assert abs(right_x - 1820) < 30


def test_detect_segments_uses_rod_end_face_before_bright_right_distractor() -> None:
    cfg = DetectionConfig(min_peak_distance=80, end_margin_ratio=0.04)
    image = make_bright_right_distractor_image()

    result = detect_segments(image, "bright_right_distractor.bmp", cfg)
    _, right_x = rod_endpoint_xs(result)

    assert result.status == "ok"
    assert result.endpoints is not None
    assert result.endpoints.source == "image_edge"
    assert abs(right_x - 1820) < 20


def test_detect_segments_records_alignment_for_tilted_rod() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05, enable_alignment=True)
    image = make_tilted_synthetic_image(angle_deg=5.0)

    result = detect_segments(image, "tilted.bmp", cfg)

    assert abs(result.alignment.angle_deg) > 3.0
    assert result.alignment.used
    assert len(result.lines) == 4


def test_detect_segments_does_not_align_by_default() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_tilted_synthetic_image(angle_deg=5.0)

    result = detect_segments(image, "tilted.bmp", cfg)

    assert result.alignment.angle_deg == 0.0
    assert not result.alignment.used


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


def test_parabolic_peak_x_refines_subpixel_peak_position() -> None:
    x = np.arange(20, 25, dtype=np.float32)
    values = 1.0 - 0.5 * (x - 22.25) ** 2

    refined = _parabolic_peak_x(x, values, 2)

    assert abs(refined - 22.25) < 1e-6


def test_midpoint_band_response_ignores_top_and_bottom_distractors() -> None:
    image = np.zeros((180, 420), dtype=np.uint8)
    image[62:100, 30:390] = 120
    for x in (90, 150, 280, 340):
        image[76:86, x - 1 : x + 2] = 210
    image[62:74, 55:62] = 255
    image[88:100, 360:367] = 255
    roi = RodRoi(30, 62, 390, 100)

    full_x, full_response = compute_line_response(
        image,
        roi,
        DetectionConfig(response_band_half_height=0, end_margin_ratio=0.04),
    )
    mid_x, mid_response = compute_line_response(
        image,
        roi,
        DetectionConfig(response_band_half_height=8, end_margin_ratio=0.04),
    )

    full_peak_x = int(full_x[int(np.argmax(full_response))])
    mid_peak_x = int(mid_x[int(np.argmax(mid_response))])

    assert full_peak_x in range(55, 63) or full_peak_x in range(360, 368)
    assert any(abs(mid_peak_x - expected) <= 3 for expected in (90, 150, 280, 340))


def test_make_overlay_draws_detected_lines() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()
    result = detect_segments(image, "synthetic.bmp", cfg)

    overlay = make_overlay(image, result)

    assert overlay.shape == (image.shape[0], image.shape[1], 3)
    for line in result.lines:
        x = int(round(line.x))
        assert overlay[result.roi.y0 + 2, x, 0] == 255
        assert overlay[result.roi.y0 + 2, x, 1] < 80


def test_make_overlay_does_not_draw_roi_frame() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()
    result = detect_segments(image, "synthetic.bmp", cfg)

    overlay = make_overlay(image, result)

    mid_x = (result.roi.x0 + result.roi.x1) // 2
    assert overlay[result.roi.y0, mid_x].tolist() != [0, 180, 255]


def test_make_overlay_draws_distance_markers_between_lines() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()
    result = detect_segments(image, "synthetic.bmp", cfg)

    overlay = make_overlay(image, result)

    first_x = int(round(result.lines[0].x))
    second_x = int(round(result.lines[1].x))
    marker_x = (first_x + second_x) // 2
    marker_y = min(result.roi.y1 - 2, result.roi.y0 + 20)
    assert overlay[marker_y, marker_x].tolist() == [20, 220, 90]


def test_make_overlay_draws_endpoint_markers_and_five_segment_distances() -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()
    result = detect_segments(image, "synthetic.bmp", cfg)

    overlay = make_overlay(image, result)

    left_end_x_f, right_end_x_f = rod_endpoint_xs(result)
    left_end_x = int(round(left_end_x_f))
    right_end_x = int(round(right_end_x_f))
    first_line_x = int(round(result.lines[0].x))
    last_line_x = int(round(result.lines[-1].x))
    first_segment_x = (left_end_x + first_line_x) // 2
    last_segment_x = (last_line_x + right_end_x) // 2
    assert overlay[result.roi.y0 + 2, left_end_x].tolist() == [255, 160, 0]
    assert overlay[result.roi.y0 + 2, min(overlay.shape[1] - 1, right_end_x)].tolist() == [255, 160, 0]
    assert overlay[min(result.roi.y1 - 2, result.roi.y0 + 10), first_segment_x].tolist() == [20, 220, 90]
    assert overlay[min(result.roi.y1 - 2, result.roi.y0 + 50), last_segment_x].tolist() == [20, 220, 90]


def test_save_response_debug_writes_bmp(tmp_path: Path) -> None:
    cfg = DetectionConfig(min_peak_distance=30, end_margin_ratio=0.05)
    image = make_synthetic_image()
    result = detect_segments(image, "synthetic.bmp", cfg)
    out = tmp_path / "response.bmp"

    save_response_debug(out, result)

    debug = read_gray_bmp(out)
    assert debug.shape[0] == 220
    assert debug.shape[1] >= 200
