from __future__ import annotations

from filter_rod_boundary.models import DetectionResult


def rod_endpoint_xs(result: DetectionResult) -> tuple[float, float]:
    return float(result.roi.x0), float(result.roi.x1)


def segment_boundary_xs(result: DetectionResult) -> list[float]:
    left_x, right_x = rod_endpoint_xs(result)
    line_xs = sorted(float(line.x) for line in result.lines)
    return [left_x, *line_xs, right_x]


def segment_lengths_px(result: DetectionResult) -> list[float]:
    xs = segment_boundary_xs(result)
    return [right - left for left, right in zip(xs, xs[1:])]


def total_length_px(result: DetectionResult) -> float:
    left_x, right_x = rod_endpoint_xs(result)
    return right_x - left_x
