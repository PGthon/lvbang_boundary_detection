from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    expected_lines: int = 4
    end_margin_ratio: float = 0.08
    min_peak_distance: int = 80
    row_smooth: int = 31
    response_smooth: int = 7
    response_band_half_height: int = 0
    derivative_weight: float = 0.25
    background_window: int = 81
    spacing_prior: tuple[float, ...] = (0.12, 0.39, 0.12)
    spacing_prior_tolerance: float = 0.05
    spacing_penalty_weight: float = 0.8
    min_ok_confidence: float = 0.45
    min_low_confidence: float = 0.25


@dataclass(frozen=True)
class RodRoi:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class DetectedLine:
    x: float
    confidence: float
    response: float


@dataclass
class DetectionResult:
    image_path: str
    status: str
    roi: RodRoi
    lines: list[DetectedLine]
    overall_confidence: float
    response_x: np.ndarray = field(repr=False)
    response_y: np.ndarray = field(repr=False)
    candidate_x: list[int] = field(default_factory=list)
