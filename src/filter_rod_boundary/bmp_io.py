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
