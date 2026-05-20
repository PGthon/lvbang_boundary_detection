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

    exit_code = main(
        [
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
            "--min-peak-distance",
            "30",
        ]
    )

    assert exit_code == 0
    result_csv = output_dir / "results.csv"
    assert result_csv.exists()
    rows = list(csv.DictReader(result_csv.open(newline="", encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["alignment_angle_deg"]
    assert rows[0]["alignment_used"] == "false"
    assert rows[0]["rod_left_x"]
    assert rows[0]["rod_right_x"]
    assert rows[0]["endpoint_source"] == "segment_prior"
    assert rows[0]["total_length_px"]
    assert rows[0]["line_1_x"]
    assert rows[0]["line_4_x"]
    assert rows[0]["distance_1_2_px"]
    assert rows[0]["distance_2_3_px"]
    assert rows[0]["distance_3_4_px"]
    assert "distance_4_5_px" not in rows[0]
    segments = [float(rows[0][f"segment_{idx}_px"]) for idx in range(1, 6)]
    assert all(segment > 0 for segment in segments)
    assert abs(sum(segments) - float(rows[0]["total_length_px"])) < 0.1
    assert "line_5_x" not in rows[0]
    assert (output_dir / "overlays" / "sample.bmp").exists()
    assert (output_dir / "debug" / "sample_response.bmp").exists()
