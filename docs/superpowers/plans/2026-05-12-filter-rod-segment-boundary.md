# Filter Rod Segment Boundary Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python tool that detects four internal vertical segment boundaries in each current filter rod BMP image and saves CSV, overlay, and debug outputs for human review.

**Architecture:** Use a small dependency-light Python package under `src/filter_rod_boundary`. Read grayscale BMP images, estimate the rod ROI, compute a one-dimensional vertical-line response, select four constrained peaks, and write overlays plus CSV results. Keep the response and peak selection layers reusable so future long-rod support can replace only the final selection policy.

**Tech Stack:** Python 3.10, NumPy, SciPy, pytest, standard-library `argparse`, `csv`, and `pathlib`. Use custom BMP read/write helpers so the first version can run without OpenCV or Pillow.

---

## File Structure

- Create `pyproject.toml`: package metadata, pytest configuration, and dependencies.
- Create `src/filter_rod_boundary/__init__.py`: package exports.
- Create `src/filter_rod_boundary/bmp_io.py`: BMP grayscale reading and RGB BMP writing.
- Create `src/filter_rod_boundary/models.py`: dataclasses for config, ROI, detected lines, and image-level result.
- Create `src/filter_rod_boundary/detector.py`: ROI estimation, response computation, peak selection, confidence scoring.
- Create `src/filter_rod_boundary/visualize.py`: overlay and debug response image generation.
- Create `src/filter_rod_boundary/cli.py`: command-line entry point that walks inputs and writes outputs.
- Create `tests/test_bmp_io.py`: BMP round-trip tests.
- Create `tests/test_detector_synthetic.py`: synthetic detector tests for four segment lines.
- Create `tests/test_cli_outputs.py`: end-to-end CLI test on a synthetic BMP.
- Create `outputs/` only when the CLI is run.

## Task 1: Project Scaffold And BMP IO

**Files:**
- Create: `pyproject.toml`
- Create: `src/filter_rod_boundary/__init__.py`
- Create: `src/filter_rod_boundary/bmp_io.py`
- Test: `tests/test_bmp_io.py`

- [ ] **Step 1: Write the failing BMP IO tests**

Create `tests/test_bmp_io.py`:

```python
from pathlib import Path

import numpy as np

from filter_rod_boundary.bmp_io import read_gray_bmp, write_rgb_bmp


def test_read_gray_bmp_8bit_bottom_up(tmp_path: Path) -> None:
    path = tmp_path / "gray8.bmp"
    width, height = 4, 3
    pixels = np.array(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
        ],
        dtype=np.uint8,
    )
    row_stride = 4
    palette = b"".join(bytes([i, i, i, 0]) for i in range(256))
    pixel_data = b"".join(pixels[y].tobytes() for y in range(height - 1, -1, -1))
    offset = 14 + 40 + len(palette)
    file_size = offset + len(pixel_data)
    header = (
        b"BM"
        + file_size.to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + offset.to_bytes(4, "little")
        + (40).to_bytes(4, "little")
        + width.to_bytes(4, "little", signed=True)
        + height.to_bytes(4, "little", signed=True)
        + (1).to_bytes(2, "little")
        + (8).to_bytes(2, "little")
        + (0).to_bytes(4, "little")
        + len(pixel_data).to_bytes(4, "little")
        + (0).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little", signed=True)
        + (256).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
    )
    assert row_stride == 4
    path.write_bytes(header + palette + pixel_data)

    loaded = read_gray_bmp(path)

    np.testing.assert_array_equal(loaded, pixels)


def test_write_rgb_bmp_can_be_read_back_as_gray(tmp_path: Path) -> None:
    path = tmp_path / "rgb24.bmp"
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0] = [255, 0, 0]
    rgb[0, 1] = [0, 255, 0]
    rgb[0, 2] = [0, 0, 255]
    rgb[1, :, :] = 120

    write_rgb_bmp(path, rgb)
    gray = read_gray_bmp(path)

    assert gray.shape == (2, 3)
    assert gray.dtype == np.uint8
    assert gray[1, 1] == 120
```

- [ ] **Step 2: Add project metadata**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "filter-rod-boundary"
version = "0.1.0"
description = "Filter rod internal segment boundary detector"
requires-python = ">=3.10"
dependencies = [
  "numpy",
  "scipy",
]

[project.optional-dependencies]
dev = [
  "pytest",
]

[project.scripts]
filter-rod-boundary = "filter_rod_boundary.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

Create `src/filter_rod_boundary/__init__.py`:

```python
"""Filter rod segment boundary detection."""
```

- [ ] **Step 3: Run the BMP IO tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_bmp_io.py -v
```

Expected: FAIL because `filter_rod_boundary.bmp_io` does not exist yet.

- [ ] **Step 4: Implement BMP IO**

Create `src/filter_rod_boundary/bmp_io.py`:

```python
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_gray_bmp(path: str | Path) -> np.ndarray:
    data = Path(path).read_bytes()
    if data[:2] != b"BM":
        raise ValueError(f"{path} is not a BMP file")

    pixel_offset = int.from_bytes(data[10:14], "little")
    dib_size = int.from_bytes(data[14:18], "little")
    if dib_size < 40:
        raise ValueError(f"{path} uses an unsupported BMP DIB header")

    width = int.from_bytes(data[18:22], "little", signed=True)
    height_raw = int.from_bytes(data[22:26], "little", signed=True)
    planes = int.from_bytes(data[26:28], "little")
    bits_per_pixel = int.from_bytes(data[28:30], "little")
    compression = int.from_bytes(data[30:34], "little")
    if planes != 1 or compression != 0:
        raise ValueError(f"{path} must be an uncompressed BMP")
    if width <= 0 or height_raw == 0:
        raise ValueError(f"{path} has invalid BMP dimensions")

    height = abs(height_raw)
    top_down = height_raw < 0

    if bits_per_pixel == 8:
        row_stride = ((width + 3) // 4) * 4
        rows = []
        for row_idx in range(height):
            start = pixel_offset + row_idx * row_stride
            rows.append(np.frombuffer(data[start : start + width], dtype=np.uint8).copy())
        arr = np.vstack(rows)
    elif bits_per_pixel == 24:
        row_stride = ((width * 3 + 3) // 4) * 4
        rows = []
        for row_idx in range(height):
            start = pixel_offset + row_idx * row_stride
            bgr = np.frombuffer(data[start : start + width * 3], dtype=np.uint8).reshape(width, 3)
            rgb = bgr[:, ::-1].astype(np.float32)
            gray = np.clip(0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2], 0, 255)
            rows.append(gray.astype(np.uint8))
        arr = np.vstack(rows)
    else:
        raise ValueError(f"{path} uses unsupported {bits_per_pixel}-bit BMP data")

    if not top_down:
        arr = arr[::-1]
    return arr


def write_rgb_bmp(path: str | Path, rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("rgb must have shape (height, width, 3)")

    height, width, _ = arr.shape
    row_stride = ((width * 3 + 3) // 4) * 4
    padding = b"\x00" * (row_stride - width * 3)
    pixel_rows = []
    for y in range(height - 1, -1, -1):
        bgr = arr[y, :, ::-1].tobytes()
        pixel_rows.append(bgr + padding)
    pixel_data = b"".join(pixel_rows)

    pixel_offset = 14 + 40
    file_size = pixel_offset + len(pixel_data)
    header = (
        b"BM"
        + file_size.to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + pixel_offset.to_bytes(4, "little")
        + (40).to_bytes(4, "little")
        + width.to_bytes(4, "little", signed=True)
        + height.to_bytes(4, "little", signed=True)
        + (1).to_bytes(2, "little")
        + (24).to_bytes(2, "little")
        + (0).to_bytes(4, "little")
        + len(pixel_data).to_bytes(4, "little")
        + (0).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
    )
    path.write_bytes(header + pixel_data)
```

- [ ] **Step 5: Run BMP IO tests and verify they pass**

Run:

```powershell
python -m pytest tests/test_bmp_io.py -v
```

Expected: PASS for both BMP IO tests.

- [ ] **Step 6: Commit if git is available**

Run:

```powershell
git add pyproject.toml src/filter_rod_boundary/__init__.py src/filter_rod_boundary/bmp_io.py tests/test_bmp_io.py
git commit -m "feat: add BMP IO scaffold"
```

Expected in the current shell: this may fail with `git` not found. If so, record that in the final implementation notes and continue.

## Task 2: Detector Models And Synthetic ROI Detection

**Files:**
- Create: `src/filter_rod_boundary/models.py`
- Create: `src/filter_rod_boundary/detector.py`
- Test: `tests/test_detector_synthetic.py`

- [ ] **Step 1: Write failing synthetic ROI and response tests**

Create `tests/test_detector_synthetic.py`:

```python
import numpy as np

from filter_rod_boundary.detector import detect_segments, estimate_rod_roi
from filter_rod_boundary.models import DetectionConfig


def make_synthetic_image(width: int = 360, height: int = 160, lines: tuple[int, ...] = (80, 130, 180, 230)) -> np.ndarray:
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
    np.testing.assert_allclose(xs, [80, 130, 180, 230], atol=3)
    assert min(line.confidence for line in result.lines) > 0.5
```

- [ ] **Step 2: Run detector tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_detector_synthetic.py -v
```

Expected: FAIL because `models.py` and `detector.py` do not exist yet.

- [ ] **Step 3: Implement detector dataclasses**

Create `src/filter_rod_boundary/models.py`:

```python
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
    background_window: int = 81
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
    x: int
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
```

Replace `src/filter_rod_boundary/__init__.py`:

```python
"""Filter rod segment boundary detection."""

from filter_rod_boundary.models import DetectionConfig, DetectionResult, DetectedLine, RodRoi

__all__ = ["DetectionConfig", "DetectionResult", "DetectedLine", "RodRoi"]
```

- [ ] **Step 4: Implement ROI, response, and four-line detection**

Create `src/filter_rod_boundary/detector.py`:

```python
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks, peak_prominences

from filter_rod_boundary.models import DetectionConfig, DetectionResult, DetectedLine, RodRoi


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


def compute_line_response(gray: np.ndarray, roi: RodRoi, cfg: DetectionConfig) -> tuple[np.ndarray, np.ndarray]:
    roi_img = gray[roi.y0 : roi.y1, roi.x0 : roi.x1].astype(np.float32)
    col_mean = roi_img.mean(axis=0)
    smooth_bg = ndimage.uniform_filter1d(col_mean, size=_odd_at_least(cfg.background_window), mode="nearest")
    bright_line = np.maximum(0.0, col_mean - smooth_bg)
    grad = np.abs(np.gradient(col_mean))
    response = bright_line + 0.25 * grad
    response = ndimage.uniform_filter1d(response, size=_odd_at_least(cfg.response_smooth), mode="nearest")
    if float(response.max()) > float(response.min()):
        response = (response - response.min()) / (response.max() - response.min())
    x = np.arange(roi.x0, roi.x1, dtype=np.int32)
    return x, response.astype(np.float32)


def _select_peaks(x: np.ndarray, response: np.ndarray, cfg: DetectionConfig) -> tuple[list[int], list[float], list[int]]:
    margin = max(1, int(len(response) * cfg.end_margin_ratio))
    valid = np.zeros_like(response, dtype=bool)
    valid[margin : len(response) - margin] = True
    working = np.where(valid, response, 0.0)

    peaks, _ = find_peaks(working, distance=cfg.min_peak_distance)
    if len(peaks) == 0:
        return [], [], []

    prominences = peak_prominences(working, peaks)[0]
    strength = working[peaks] + prominences
    order = np.argsort(strength)[::-1]

    chosen: list[int] = []
    for peak_idx in peaks[order]:
        if all(abs(int(peak_idx) - int(other)) >= cfg.min_peak_distance for other in chosen):
            chosen.append(int(peak_idx))
        if len(chosen) == cfg.expected_lines:
            break

    chosen.sort()
    confidences = [float(np.clip(working[idx], 0.0, 1.0)) for idx in chosen]
    candidate_x = [int(x[idx]) for idx in peaks]
    selected_x = [int(x[idx]) for idx in chosen]
    return selected_x, confidences, candidate_x


def detect_segments(gray: np.ndarray, image_path: str, cfg: DetectionConfig | None = None) -> DetectionResult:
    cfg = cfg or DetectionConfig()
    roi = estimate_rod_roi(gray, cfg)
    response_x, response_y = compute_line_response(gray, roi, cfg)
    selected_x, confidences, candidate_x = _select_peaks(response_x, response_y, cfg)

    lines = [
        DetectedLine(x=x_value, confidence=conf, response=conf)
        for x_value, conf in zip(selected_x, confidences)
    ]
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
    )
```

- [ ] **Step 5: Run detector tests and verify they pass**

Run:

```powershell
python -m pytest tests/test_detector_synthetic.py -v
```

Expected: PASS for ROI and four-line synthetic detection.

- [ ] **Step 6: Commit if git is available**

Run:

```powershell
git add src/filter_rod_boundary/models.py src/filter_rod_boundary/detector.py tests/test_detector_synthetic.py
git commit -m "feat: add synthetic segment detector"
```

Expected in the current shell: this may fail with `git` not found. If so, record that in the final implementation notes and continue.

## Task 3: Visualization And Debug Artifacts

**Files:**
- Create: `src/filter_rod_boundary/visualize.py`
- Test: extend `tests/test_detector_synthetic.py`

- [ ] **Step 1: Add failing visualization tests**

Append to `tests/test_detector_synthetic.py`:

```python
from pathlib import Path

from filter_rod_boundary.bmp_io import read_gray_bmp
from filter_rod_boundary.visualize import make_overlay, save_response_debug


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
```

- [ ] **Step 2: Run visualization tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_detector_synthetic.py::test_make_overlay_draws_detected_lines tests/test_detector_synthetic.py::test_save_response_debug_writes_bmp -v
```

Expected: FAIL because `filter_rod_boundary.visualize` does not exist yet.

- [ ] **Step 3: Implement overlay and response debug images**

Create `src/filter_rod_boundary/visualize.py`:

```python
from __future__ import annotations

from pathlib import Path

import numpy as np

from filter_rod_boundary.bmp_io import write_rgb_bmp
from filter_rod_boundary.models import DetectionResult


def _to_rgb(gray: np.ndarray) -> np.ndarray:
    base = np.asarray(gray, dtype=np.uint8)
    return np.repeat(base[:, :, None], 3, axis=2)


def make_overlay(gray: np.ndarray, result: DetectionResult) -> np.ndarray:
    rgb = _to_rgb(gray)
    y0, y1 = result.roi.y0, result.roi.y1
    x0, x1 = result.roi.x0, result.roi.x1

    rgb[y0:y1, max(0, x0 - 1) : min(rgb.shape[1], x0 + 1)] = [0, 180, 255]
    rgb[y0:y1, max(0, x1 - 1) : min(rgb.shape[1], x1 + 1)] = [0, 180, 255]
    rgb[max(0, y0 - 1) : min(rgb.shape[0], y0 + 1), x0:x1] = [0, 180, 255]
    rgb[max(0, y1 - 1) : min(rgb.shape[0], y1 + 1), x0:x1] = [0, 180, 255]

    for line in result.lines:
        x = int(line.x)
        x_start = max(0, x - 2)
        x_end = min(rgb.shape[1], x + 3)
        rgb[y0:y1, x_start:x_end] = [255, 32, 32]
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
```

- [ ] **Step 4: Run visualization tests and verify they pass**

Run:

```powershell
python -m pytest tests/test_detector_synthetic.py -v
```

Expected: PASS for detector and visualization tests.

- [ ] **Step 5: Commit if git is available**

Run:

```powershell
git add src/filter_rod_boundary/visualize.py tests/test_detector_synthetic.py
git commit -m "feat: add detection visualizations"
```

Expected in the current shell: this may fail with `git` not found. If so, record that in the final implementation notes and continue.

## Task 4: CLI, CSV, And End-To-End Synthetic Output

**Files:**
- Create: `src/filter_rod_boundary/cli.py`
- Create: `tests/test_cli_outputs.py`

- [ ] **Step 1: Write failing CLI output test**

Create `tests/test_cli_outputs.py`:

```python
import csv
from pathlib import Path

from filter_rod_boundary.bmp_io import write_rgb_bmp
from filter_rod_boundary.cli import main
from tests.test_detector_synthetic import make_synthetic_image


def test_cli_writes_csv_overlay_and_debug(tmp_path: Path) -> None:
    input_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir()
    image = make_synthetic_image()
    rgb = image[:, :, None].repeat(3, axis=2)
    write_rgb_bmp(input_dir / "sample.bmp", rgb)

    exit_code = main([
        "--input",
        str(input_dir),
        "--output",
        str(output_dir),
        "--min-peak-distance",
        "30",
    ])

    assert exit_code == 0
    result_csv = output_dir / "results.csv"
    assert result_csv.exists()
    rows = list(csv.DictReader(result_csv.open(newline="", encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["line_1_x"]
    assert rows[0]["line_4_x"]
    assert "line_5_x" not in rows[0]
    assert (output_dir / "overlays" / "sample.bmp").exists()
    assert (output_dir / "debug" / "sample_response.bmp").exists()
```

- [ ] **Step 2: Run CLI test and verify it fails**

Run:

```powershell
python -m pytest tests/test_cli_outputs.py -v
```

Expected: FAIL because `filter_rod_boundary.cli` does not exist yet.

- [ ] **Step 3: Implement CLI**

Create `src/filter_rod_boundary/cli.py`:

```python
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from filter_rod_boundary.bmp_io import read_gray_bmp
from filter_rod_boundary.detector import detect_segments
from filter_rod_boundary.models import DetectionConfig, DetectionResult
from filter_rod_boundary.visualize import save_overlay, save_response_debug


def _iter_bmp_paths(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() == ".bmp" else []
    return sorted(path for path in input_path.rglob("*.bmp") if path.is_file())


def _safe_stem(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root if root.is_dir() else root.parent)
    except ValueError:
        rel = path.name
    if isinstance(rel, Path):
        parts = rel.with_suffix("").parts
    else:
        parts = (Path(rel).stem,)
    return "__".join(parts)


def _row_for_result(result: DetectionResult, expected_lines: int) -> dict[str, str]:
    row: dict[str, str] = {
        "image_path": result.image_path,
        "status": result.status,
        "overall_confidence": f"{result.overall_confidence:.4f}",
        "roi_x0": str(result.roi.x0),
        "roi_y0": str(result.roi.y0),
        "roi_x1": str(result.roi.x1),
        "roi_y1": str(result.roi.y1),
    }
    for idx in range(expected_lines):
        if idx < len(result.lines):
            row[f"line_{idx + 1}_x"] = str(result.lines[idx].x)
            row[f"line_{idx + 1}_confidence"] = f"{result.lines[idx].confidence:.4f}"
        else:
            row[f"line_{idx + 1}_x"] = ""
            row[f"line_{idx + 1}_confidence"] = ""
    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect filter rod internal segment boundaries")
    parser.add_argument("--input", default="data", help="BMP file or directory to process")
    parser.add_argument("--output", default="outputs", help="Directory for CSV, overlays, and debug images")
    parser.add_argument("--expected-lines", type=int, default=4)
    parser.add_argument("--min-peak-distance", type=int, default=80)
    parser.add_argument("--end-margin-ratio", type=float, default=0.08)
    parser.add_argument("--no-debug", action="store_true", help="Do not save response debug images")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    output_dir = Path(args.output)
    overlay_dir = output_dir / "overlays"
    debug_dir = output_dir / "debug"
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    cfg = DetectionConfig(
        expected_lines=args.expected_lines,
        min_peak_distance=args.min_peak_distance,
        end_margin_ratio=args.end_margin_ratio,
    )
    image_paths = _iter_bmp_paths(input_path)
    rows: list[dict[str, str]] = []
    for image_path in image_paths:
        gray = read_gray_bmp(image_path)
        result = detect_segments(gray, str(image_path), cfg)
        safe_stem = _safe_stem(image_path, input_path)
        save_overlay(overlay_dir / f"{safe_stem}.bmp", gray, result)
        if not args.no_debug:
            save_response_debug(debug_dir / f"{safe_stem}_response.bmp", result)
        rows.append(_row_for_result(result, args.expected_lines))

    fieldnames = [
        "image_path",
        "status",
        "overall_confidence",
        "roi_x0",
        "roi_y0",
        "roi_x1",
        "roi_y1",
    ]
    for idx in range(args.expected_lines):
        fieldnames.extend([f"line_{idx + 1}_x", f"line_{idx + 1}_confidence"])

    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"processed={len(rows)} output={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run CLI test and verify it passes**

Run:

```powershell
python -m pytest tests/test_cli_outputs.py -v
```

Expected: PASS for CLI output test.

- [ ] **Step 5: Run full unit test suite**

Run:

```powershell
python -m pytest -v
```

Expected: PASS for all tests.

- [ ] **Step 6: Commit if git is available**

Run:

```powershell
git add src/filter_rod_boundary/cli.py tests/test_cli_outputs.py
git commit -m "feat: add segment detector CLI"
```

Expected in the current shell: this may fail with `git` not found. If so, record that in the final implementation notes and continue.

## Task 5: Run Current Dataset And Tune First-Pass Defaults

**Files:**
- Modify if needed: `src/filter_rod_boundary/models.py`
- Modify if needed: `src/filter_rod_boundary/detector.py`
- Runtime outputs: `outputs/results.csv`, `outputs/overlays/`, `outputs/debug/`

- [ ] **Step 1: Run the detector on current data**

Run:

```powershell
python -m filter_rod_boundary.cli --input data --output outputs --expected-lines 4
```

Expected: command completes with `processed=20 output=outputs`.

- [ ] **Step 2: Inspect status distribution**

Run:

```powershell
python -c "import csv, collections; rows=list(csv.DictReader(open('outputs/results.csv', encoding='utf-8'))); print(len(rows)); print(collections.Counter(r['status'] for r in rows)); print(rows[:2])"
```

Expected: prints `20`, a status counter, and two sample rows with four line coordinate fields.

- [ ] **Step 3: Review overlay output filenames**

Run:

```powershell
Get-ChildItem -Recurse outputs\overlays -Filter *.bmp | Select-Object -First 10 FullName
```

Expected: at least 10 overlay BMP paths are printed, with names preserving nested input context through `__`.

- [ ] **Step 4: If most images are failed, lower selection strictness once**

Only run this step if the status counter from Step 2 shows more than half the images as `failed`.

Modify `src/filter_rod_boundary/models.py` by changing these defaults:

```python
min_peak_distance: int = 55
min_ok_confidence: float = 0.35
min_low_confidence: float = 0.18
```

Then rerun:

```powershell
python -m pytest -v
python -m filter_rod_boundary.cli --input data --output outputs --expected-lines 4
```

Expected: tests pass and the detector still processes 20 images.

- [ ] **Step 5: Create a concise review note**

Create `outputs/review_notes.txt` with these exact sections filled from the run output:

```text
Run command:
python -m filter_rod_boundary.cli --input data --output outputs --expected-lines 4

Processed images:
20

Status counts:
ok=<count>
low_confidence=<count>
failed=<count>

Human review focus:
Open outputs/overlays and check whether each image has four red vertical lines on the visible internal segment boundaries.
Open outputs/debug for any image marked low_confidence or failed.
```

Replace `<count>` values with the actual counts from Step 2.

- [ ] **Step 6: Commit if git is available**

Run:

```powershell
git add src/filter_rod_boundary/models.py src/filter_rod_boundary/detector.py outputs/results.csv outputs/review_notes.txt
git commit -m "chore: run first dataset pass"
```

Expected in the current shell: this may fail with `git` not found. If so, record that in the final implementation notes and continue.

## Plan Self-Review

- Spec coverage: Tasks cover recursive BMP input, four-line detection, confidence/status output, overlays, debug artifacts, CSV, and a visual human review loop. Long-rod support is preserved by separating response computation from peak selection.
- Placeholder scan: The plan contains concrete paths, commands, code, and expected outcomes. No task depends on an undefined file without first creating it.
- Type consistency: `DetectionConfig`, `RodRoi`, `DetectedLine`, and `DetectionResult` are introduced before use. CLI, visualization, and tests use the same property names and function signatures.
