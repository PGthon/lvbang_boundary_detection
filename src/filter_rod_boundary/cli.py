from __future__ import annotations

import argparse
import csv
from pathlib import Path

from filter_rod_boundary.bmp_io import read_gray_bmp
from filter_rod_boundary.detector import detect_segments
from filter_rod_boundary.measurements import rod_endpoint_xs, segment_lengths_px, total_length_px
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
    left_x, right_x = rod_endpoint_xs(result)
    full_segments = segment_lengths_px(result) if len(result.lines) == expected_lines else []
    row: dict[str, str] = {
        "image_path": result.image_path,
        "status": result.status,
        "overall_confidence": f"{result.overall_confidence:.4f}",
        "alignment_angle_deg": f"{result.alignment.angle_deg:.3f}",
        "alignment_used": "true" if result.alignment.used else "false",
        "roi_x0": str(result.roi.x0),
        "roi_y0": str(result.roi.y0),
        "roi_x1": str(result.roi.x1),
        "roi_y1": str(result.roi.y1),
        "rod_left_x": f"{left_x:.2f}",
        "rod_right_x": f"{right_x:.2f}",
        "endpoint_source": result.endpoints.source if result.endpoints is not None else "alignment" if result.alignment.used else "roi",
        "total_length_px": f"{total_length_px(result):.2f}",
    }
    for idx in range(expected_lines):
        if idx < len(result.lines):
            row[f"line_{idx + 1}_x"] = f"{result.lines[idx].x:.2f}"
            row[f"line_{idx + 1}_confidence"] = f"{result.lines[idx].confidence:.4f}"
        else:
            row[f"line_{idx + 1}_x"] = ""
            row[f"line_{idx + 1}_confidence"] = ""
    for idx in range(max(0, expected_lines - 1)):
        key = f"distance_{idx + 1}_{idx + 2}_px"
        if idx + 1 < len(result.lines):
            row[key] = f"{result.lines[idx + 1].x - result.lines[idx].x:.2f}"
        else:
            row[key] = ""
    for idx in range(max(0, expected_lines + 1)):
        key = f"segment_{idx + 1}_px"
        if idx < len(full_segments):
            row[key] = f"{full_segments[idx]:.2f}"
        else:
            row[key] = ""
    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect filter rod internal segment boundaries")
    parser.add_argument("--input", default="data", help="BMP file or directory to process")
    parser.add_argument("--output", default="outputs", help="Directory for CSV, overlays, and debug images")
    parser.add_argument("--expected-lines", type=int, default=4)
    parser.add_argument("--min-peak-distance", type=int, default=80)
    parser.add_argument("--end-margin-ratio", type=float, default=0.08)
    parser.add_argument("--response-band-half-height", type=int, default=0)
    parser.add_argument("--enable-alignment", action="store_true", help="Enable experimental rod axis alignment")
    parser.add_argument("--no-alignment", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-image-edge-endpoints", action="store_true", help="Disable image-based endpoint detection")
    parser.add_argument("--enable-segment-prior-endpoints", action="store_true", help="Enable segment-ratio endpoint fallback")
    parser.add_argument("--no-segment-prior-endpoints", action="store_true", help=argparse.SUPPRESS)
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
        response_band_half_height=args.response_band_half_height,
        enable_alignment=args.enable_alignment and not args.no_alignment,
        enable_image_edge_endpoints=not args.no_image_edge_endpoints,
        enable_segment_prior_endpoints=args.enable_segment_prior_endpoints and not args.no_segment_prior_endpoints,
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
        "alignment_angle_deg",
        "alignment_used",
        "roi_x0",
        "roi_y0",
        "roi_x1",
        "roi_y1",
        "rod_left_x",
        "rod_right_x",
        "endpoint_source",
        "total_length_px",
    ]
    for idx in range(args.expected_lines):
        fieldnames.extend([f"line_{idx + 1}_x", f"line_{idx + 1}_confidence"])
    for idx in range(max(0, args.expected_lines - 1)):
        fieldnames.append(f"distance_{idx + 1}_{idx + 2}_px")
    for idx in range(max(0, args.expected_lines + 1)):
        fieldnames.append(f"segment_{idx + 1}_px")

    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"processed={len(rows)} output={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
