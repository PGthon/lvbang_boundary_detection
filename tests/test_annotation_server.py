import csv

import pytest

from filter_rod_boundary.annotation_server import AnnotationStore, load_image_records


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_load_image_records_uses_focus_order_and_predictions(tmp_path):
    results_csv = tmp_path / "results.csv"
    focus_csv = tmp_path / "focus.csv"
    fieldnames = [
        "image_path",
        "status",
        "overall_confidence",
        "roi_x0",
        "roi_y0",
        "roi_x1",
        "roi_y1",
        "rod_left_x",
        "rod_right_x",
        "line_1_x",
        "line_1_confidence",
        "line_2_x",
        "line_2_confidence",
        "line_3_x",
        "line_3_confidence",
        "line_4_x",
        "line_4_confidence",
    ]
    _write_csv(
        results_csv,
        fieldnames,
        [
            {
                "image_path": r"data\rod\a.bmp",
                "status": "ok",
                "overall_confidence": "0.9",
                "roi_x0": "10",
                "roi_y0": "20",
                "roi_x1": "110",
                "roi_y1": "80",
                "rod_left_x": "12",
                "rod_right_x": "108",
                "line_1_x": "25",
                "line_1_confidence": "0.8",
                "line_2_x": "45",
                "line_2_confidence": "0.9",
                "line_3_x": "75",
                "line_3_confidence": "1.0",
                "line_4_x": "95",
                "line_4_confidence": "0.7",
            },
            {
                "image_path": r"data\rod\b.bmp",
                "status": "failed",
                "overall_confidence": "0.2",
                "roi_x0": "11",
                "roi_y0": "21",
                "roi_x1": "111",
                "roi_y1": "81",
                "rod_left_x": "13",
                "rod_right_x": "109",
                "line_1_x": "26",
                "line_1_confidence": "0.3",
                "line_2_x": "46",
                "line_2_confidence": "0.4",
                "line_3_x": "76",
                "line_3_confidence": "0.5",
                "line_4_x": "96",
                "line_4_confidence": "0.6",
            },
        ],
    )
    _write_csv(
        focus_csv,
        ["image_path"],
        [{"image_path": r"data\rod\b.bmp"}, {"image_path": r"data\rod\a.bmp"}],
    )

    records = load_image_records(results_csv, focus_csv)

    assert [record["image_path"] for record in records] == [
        r"data\rod\b.bmp",
        r"data\rod\a.bmp",
    ]
    assert records[0]["id"] == 0
    assert records[0]["roi"] == {"x0": 11, "y0": 21, "x1": 111, "y1": 81}
    assert records[0]["endpoint_predictions"] == [{"x": 13, "kind": "left_end"}, {"x": 109, "kind": "right_end"}]
    assert records[0]["predictions"][0] == {"x": 26, "confidence": 0.3}


def test_annotation_store_upserts_six_rod_points(tmp_path):
    output_csv = tmp_path / "annotations.csv"
    store = AnnotationStore(output_csv)
    points = [
        {"x": 5.0, "y": 50.0},
        {"x": 10.2, "y": 50.7},
        {"x": 20.4, "y": 51.2},
        {"x": 30.6, "y": 51.8},
        {"x": 40.8, "y": 52.4},
        {"x": 49.0, "y": 53.0},
    ]

    store.upsert("a.bmp", "low_confidence", points, "first pass")
    store.upsert("a.bmp", "ok", points, "second pass")

    with output_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert rows[0]["image_path"] == "a.bmp"
    assert rows[0]["status"] == "ok"
    assert rows[0]["gt_left_end_x"] == "5.00"
    assert rows[0]["gt_left_end_y"] == "50.00"
    assert rows[0]["gt_l1_mid_x"] == "10.20"
    assert rows[0]["gt_l1_mid_y"] == "50.70"
    assert rows[0]["gt_l4_mid_x"] == "40.80"
    assert rows[0]["gt_l4_mid_y"] == "52.40"
    assert rows[0]["gt_right_end_x"] == "49.00"
    assert rows[0]["gt_right_end_y"] == "53.00"
    assert rows[0]["notes"] == "second pass"


def test_annotation_store_rejects_non_six_point_rows(tmp_path):
    store = AnnotationStore(tmp_path / "annotations.csv")

    with pytest.raises(ValueError, match="exactly 6"):
        store.upsert("a.bmp", "ok", [{"x": 1, "y": 2}], "")
