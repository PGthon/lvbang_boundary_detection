from __future__ import annotations

from filter_rod_boundary.models import DetectionResult


def rod_endpoint_xs(result: DetectionResult) -> tuple[float, float]:
    if result.alignment.used:
        return result.alignment.left_x, result.alignment.right_x
    if result.endpoints is not None:
        return result.endpoints.left_x, result.endpoints.right_x
    return float(result.roi.x0), float(result.roi.x1)


def segment_boundary_xs(result: DetectionResult) -> list[float]:
    left_x, right_x = rod_endpoint_xs(result)
    line_xs = sorted(float(line.x) for line in result.lines)
    return [left_x, *line_xs, right_x]


def _line_position_px(result: DetectionResult, x: float) -> float:
    if not result.alignment.used:
        return float(x)
    alignment = result.alignment
    return float(x) * alignment.axis_x + alignment.center_y * alignment.axis_y


def segment_boundary_positions_px(result: DetectionResult) -> list[float]:
    if not result.alignment.used:
        return segment_boundary_xs(result)
    line_positions = sorted(_line_position_px(result, line.x) for line in result.lines)
    return [result.alignment.left_s, *line_positions, result.alignment.right_s]


def segment_lengths_px(result: DetectionResult) -> list[float]:
    positions = segment_boundary_positions_px(result)
    return [right - left for left, right in zip(positions, positions[1:])]


def total_length_px(result: DetectionResult) -> float:
    if result.alignment.used:
        return result.alignment.right_s - result.alignment.left_s
    left_x, right_x = rod_endpoint_xs(result)
    return right_x - left_x
