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
