# -*- coding: utf-8 -*-

from dataclasses import dataclass
from pathlib import Path
import csv
import time
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
from tqdm import tqdm

try:
    import tifffile
except Exception:
    tifffile = None


@dataclass
class Config:
    # =========================
    # 输入输出路径
    # =========================
    input_dir: str = r"D:\Desk\Job\LvBang Wan"
    output_dir: str = r"D:\Desk\Job\Distance_Output"

    # =========================
    # 图片读取
    # =========================
    image_exts: tuple = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")
    recursive: bool = False
    jpg_quality: int = 95

    # =========================
    # 检测目标
    # =========================
    line_count: int = 4

    # v4 原始参数，先别大改
    edge_exclude_ratio: float = 0.065
    min_gap_ratio: float = 0.055
    candidate_limit: int = 80

    # =========================
    # 新增：局部吸附参数
    # =========================
    # 最终绿线会在当前位置左右这个范围内，重新吸附到黄色曲线最高点
    snap_radius_px: int = 55

    # 吸附后相邻线之间的最小安全距离，按原 min_gap 的比例算
    # 这里不能太大，不然会挡住真实相邻边界
    snap_safe_gap_ratio: float = 0.45

    # 是否开启局部吸附
    enable_snap: bool = True

    # 可视化
    line_thickness: int = 2
    font_scale: float = 0.65
    font_thickness: int = 2


SUPPORTED_TIF = {".tif", ".tiff"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_gray(image_path: Path) -> Optional[np.ndarray]:
    ext = image_path.suffix.lower()

    try:
        if ext in SUPPORTED_TIF and tifffile is not None:
            arr = np.asarray(tifffile.imread(str(image_path)))
        else:
            data = np.fromfile(str(image_path), dtype=np.uint8)
            arr = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None

    if arr is None:
        return None

    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3:
        if arr.shape[0] <= 4 and arr.shape[1] > 32 and arr.shape[2] > 32:
            arr = np.transpose(arr, (1, 2, 0))

        if arr.shape[-1] == 4:
            gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGRA2GRAY).astype(np.float32)
        elif arr.shape[-1] == 3:
            gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = np.mean(arr.astype(np.float32), axis=-1)
    else:
        return None

    return gray


def robust_u8(gray: np.ndarray, p_low: float = 1, p_high: float = 99) -> np.ndarray:
    gray = gray.astype(np.float32)
    low, high = np.percentile(gray, (p_low, p_high))

    if high - low < 1e-8:
        return np.zeros(gray.shape, dtype=np.uint8)

    out = (gray - low) / (high - low)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def display_u8(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32)
    low, high = float(np.min(gray)), float(np.max(gray))

    if high - low < 1e-8:
        return np.zeros(gray.shape, dtype=np.uint8)

    out = (gray - low) / (high - low)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def save_jpg(path: Path, image: np.ndarray, quality: int) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)

    ok, buf = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )

    if not ok:
        return False

    buf.tofile(str(path))
    return True


def list_images(input_dir: Path, cfg: Config) -> List[Path]:
    if cfg.recursive:
        files = [
            p for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in cfg.image_exts
        ]
    else:
        files = [
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in cfg.image_exts
        ]

    return sorted(files, key=lambda p: p.name.lower())


def moving_average(signal: np.ndarray, window: int) -> np.ndarray:
    window = int(max(3, window))

    if window % 2 == 0:
        window += 1

    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(signal.astype(np.float32), kernel, mode="same")


def normalize_01(signal: np.ndarray, low_p: float = 1, high_p: float = 99) -> np.ndarray:
    signal = signal.astype(np.float32)
    low, high = np.percentile(signal, (low_p, high_p))

    if high - low < 1e-8:
        return np.zeros_like(signal, dtype=np.float32)

    out = (signal - low) / (high - low)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def get_runs(binary_1d: np.ndarray) -> List[Tuple[int, int]]:
    runs = []
    start = None

    for i, v in enumerate(binary_1d):
        if bool(v) and start is None:
            start = i
        elif (not bool(v)) and start is not None:
            runs.append((start, i - 1))
            start = None

    if start is not None:
        runs.append((start, len(binary_1d) - 1))

    return runs


def largest_component(binary: np.ndarray) -> Optional[np.ndarray]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    if num_labels <= 1:
        return None

    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    mask = np.zeros_like(binary, dtype=np.uint8)
    mask[labels == largest_idx] = 255

    return mask


def detect_rod_mask(gray_u8: np.ndarray) -> Optional[np.ndarray]:
    blur = cv2.GaussianBlur(gray_u8, (0, 0), 4.5)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h, w = gray_u8.shape[:2]

    kernel_w = max(35, w // 60)
    kernel_h = max(5, h // 160)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    merged = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, close_kernel)
    merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, open_kernel)

    mask = largest_component(merged)
    return mask


def rotate_image(image: np.ndarray, angle_deg: float, center: Tuple[float, float], border_value=0) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def fallback_rotation(gray_u8: np.ndarray) -> Dict:
    h, w = gray_u8.shape[:2]

    return {
        "angle_deg": 0.0,
        "center": (w / 2.0, h / 2.0),
        "crop_box": (0, 0, w - 1, h - 1),
        "crop_gray": gray_u8.copy(),
        "crop_mask": np.ones_like(gray_u8, dtype=np.uint8) * 255,
        "used_rotate": False,
    }


def fit_rod_and_rotate(gray_u8: np.ndarray, mask: Optional[np.ndarray]) -> Dict:
    h, w = gray_u8.shape[:2]

    if mask is None:
        return fallback_rotation(gray_u8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return fallback_rotation(gray_u8)

    contour = max(contours, key=cv2.contourArea)
    (cx, cy), (rw, rh), rect_angle = cv2.minAreaRect(contour)

    if rw < rh:
        rect_angle += 90.0

    ys, xs = np.where(mask > 0)

    if len(xs) < 20:
        return fallback_rotation(gray_u8)

    coords = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    _, eigenvectors = cv2.PCACompute(coords, mean=None, maxComponents=2)

    axis = eigenvectors[0]
    pca_angle = float(np.degrees(np.arctan2(axis[1], axis[0])))

    while pca_angle - rect_angle > 90:
        pca_angle -= 180

    while rect_angle - pca_angle > 90:
        pca_angle += 180

    angle = 0.7 * pca_angle + 0.3 * rect_angle

    rotated_gray = rotate_image(gray_u8, angle, (float(cx), float(cy)), border_value=0)
    rotated_mask = rotate_image(mask, angle, (float(cx), float(cy)), border_value=0)
    rotated_mask = np.where(rotated_mask > 127, 255, 0).astype(np.uint8)

    ys2, xs2 = np.where(rotated_mask > 0)

    if len(xs2) < 20:
        return fallback_rotation(gray_u8)

    x1, x2 = int(xs2.min()), int(xs2.max())
    y1, y2 = int(ys2.min()), int(ys2.max())

    pad_x = max(12, int((x2 - x1 + 1) * 0.04))
    pad_y = max(10, int((y2 - y1 + 1) * 0.45))

    x1 = max(0, x1 - pad_x)
    x2 = min(w - 1, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(h - 1, y2 + pad_y)

    crop_gray = rotated_gray[y1:y2 + 1, x1:x2 + 1]
    crop_mask = rotated_mask[y1:y2 + 1, x1:x2 + 1]

    return {
        "angle_deg": float(angle),
        "center": (float(cx), float(cy)),
        "crop_box": (int(x1), int(y1), int(x2), int(y2)),
        "crop_gray": crop_gray,
        "crop_mask": crop_mask,
        "used_rotate": True,
    }


def map_crop_to_original(x: float, y: float, info: Dict) -> Tuple[int, int]:
    crop_x1, crop_y1, _, _ = info["crop_box"]

    rx = float(x) + float(crop_x1)
    ry = float(y) + float(crop_y1)

    angle = float(info["angle_deg"])
    cx, cy = info["center"]

    rad = np.deg2rad(angle)

    dx = rx - cx
    dy = ry - cy

    ox = np.cos(rad) * dx - np.sin(rad) * dy + cx
    oy = np.sin(rad) * dx + np.cos(rad) * dy + cy

    return int(round(ox)), int(round(oy))


def find_body_bounds(crop_gray: np.ndarray, crop_mask: np.ndarray) -> Tuple[int, int, int, int]:
    h, w = crop_gray.shape[:2]

    if crop_mask is not None and np.count_nonzero(crop_mask) > 20:
        row_count = np.sum(crop_mask > 0, axis=1).astype(np.float32)
        col_count = np.sum(crop_mask > 0, axis=0).astype(np.float32)

        row_thr = max(5.0, 0.20 * float(np.max(row_count)))
        col_thr = max(3.0, 0.20 * float(np.max(col_count)))

        row_runs = get_runs(row_count >= row_thr)
        col_runs = get_runs(col_count >= col_thr)

        if row_runs:
            y1, y2 = max(row_runs, key=lambda r: r[1] - r[0])
        else:
            y1, y2 = int(h * 0.35), int(h * 0.65)

        if col_runs:
            x1, x2 = max(col_runs, key=lambda r: r[1] - r[0])
        else:
            x1, x2 = 0, w - 1
    else:
        blur = cv2.GaussianBlur(crop_gray, (0, 0), 3)

        row_profile = np.percentile(blur, 80, axis=1)
        row_smooth = moving_average(row_profile, max(9, h // 60))
        thr_y = np.percentile(row_smooth, 55)

        row_runs = get_runs(row_smooth >= thr_y)

        if row_runs:
            y1, y2 = max(row_runs, key=lambda r: r[1] - r[0])
        else:
            y1, y2 = int(h * 0.35), int(h * 0.65)

        band = blur[y1:y2 + 1, :]

        col_profile = np.percentile(band, 75, axis=0)
        col_smooth = moving_average(col_profile, max(21, w // 80))
        thr_x = np.percentile(col_smooth, 45)

        col_runs = get_runs(col_smooth >= thr_x)

        if col_runs:
            x1, x2 = max(col_runs, key=lambda r: r[1] - r[0])
        else:
            x1, x2 = 0, w - 1

    rod_h = max(10, y2 - y1 + 1)
    trim_y = int(rod_h * 0.18)

    core_y1 = min(max(0, y1 + trim_y), h - 1)
    core_y2 = max(min(h - 1, y2 - trim_y), core_y1 + 5)

    rod_w = max(10, x2 - x1 + 1)
    pad_x = int(rod_w * 0.005)

    core_x1 = min(max(0, x1 + pad_x), w - 1)
    core_x2 = max(min(w - 1, x2 - pad_x), core_x1 + 10)

    return int(core_x1), int(core_y1), int(core_x2), int(core_y2)


def left_right_contrast(img: np.ndarray, half_width: int) -> np.ndarray:
    h, w = img.shape[:2]

    half_width = int(max(3, half_width))
    profile = np.zeros(w, dtype=np.float32)

    col_mean = np.mean(img.astype(np.float32), axis=0)
    integral = np.concatenate([[0.0], np.cumsum(col_mean)])

    for x in range(w):
        l1 = max(0, x - half_width)
        l2 = max(0, x)

        r1 = min(w, x)
        r2 = min(w, x + half_width)

        if l2 <= l1 or r2 <= r1:
            continue

        left_mean = (integral[l2] - integral[l1]) / max(1, l2 - l1)
        right_mean = (integral[r2] - integral[r1]) / max(1, r2 - r1)

        profile[x] = abs(float(right_mean - left_mean))

    return profile


def build_boundary_score(crop_gray: np.ndarray, body: Tuple[int, int, int, int]) -> Dict:
    x1, y1, x2, y2 = body
    rod = crop_gray[y1:y2 + 1, x1:x2 + 1]

    h, w = rod.shape[:2]

    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 4))
    enhanced = clahe.apply(rod)
    enhanced = cv2.GaussianBlur(enhanced, (0, 0), 0.9)

    bg_window = max(41, int(w * 0.075))

    if bg_window % 2 == 0:
        bg_window += 1

    background = cv2.GaussianBlur(enhanced, (bg_window, 1), 0)

    diff = enhanced.astype(np.float32) - background.astype(np.float32)

    bright = np.maximum(diff, 0.0)
    dark = np.maximum(-diff, 0.0)

    sobel_x = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    edge_x = np.abs(sobel_x)

    contrast_profiles = []

    for half_width in [max(5, w // 220), max(9, w // 140), max(13, w // 90)]:
        contrast_profiles.append(left_right_contrast(enhanced, half_width))

    contrast = np.max(np.stack(contrast_profiles, axis=0), axis=0)

    heat_2d = (
        0.38 * normalize_01(edge_x)
        + 0.34 * normalize_01(bright)
        + 0.10 * normalize_01(dark)
        + 0.18 * normalize_01(np.tile(contrast.reshape(1, -1), (h, 1)))
    )
    heat_2d = normalize_01(heat_2d)

    edge_profile = np.percentile(edge_x, 88, axis=0)
    bright_profile = np.percentile(bright, 90, axis=0)
    dark_profile = np.percentile(dark, 88, axis=0)

    high_mask = heat_2d >= np.percentile(heat_2d, 88)
    support_profile = np.mean(high_mask.astype(np.float32), axis=0)

    score = (
        0.34 * normalize_01(edge_profile)
        + 0.30 * normalize_01(bright_profile)
        + 0.08 * normalize_01(dark_profile)
        + 0.18 * normalize_01(contrast)
        + 0.10 * normalize_01(support_profile)
    )

    score = moving_average(score, max(5, int(w * 0.004)))
    score = normalize_01(score)

    return {
        "rod": rod,
        "enhanced": enhanced,
        "heat_2d": heat_2d,
        "score": score,
        "support": support_profile,
    }


def merge_candidates(candidates: List[Dict], merge_radius: int) -> List[Dict]:
    if not candidates:
        return []

    candidates = sorted(candidates, key=lambda c: c["x"])

    groups = []
    current = [candidates[0]]

    for item in candidates[1:]:
        if abs(item["x"] - current[-1]["x"]) <= merge_radius:
            current.append(item)
        else:
            groups.append(current)
            current = [item]

    groups.append(current)

    merged = []

    for group in groups:
        weights = np.array([max(1e-6, g["score"]) for g in group], dtype=np.float32)
        xs = np.array([g["x"] for g in group], dtype=np.float32)

        x = float(np.sum(xs * weights) / np.sum(weights))
        best_score = float(np.max(weights))
        support = float(np.max([g.get("support", 0.0) for g in group]))

        merged.append({
            "x": x,
            "score": best_score,
            "support": support,
        })

    return merged


def collect_candidates(score: np.ndarray, support: np.ndarray, cfg: Config) -> List[Dict]:
    n = len(score)

    margin = max(12, int(round(n * cfg.edge_exclude_ratio)))
    min_gap = max(8, int(round(n * cfg.min_gap_ratio)))

    work = score.copy()
    work[:margin] = 0
    work[n - margin:] = 0

    raw = []

    local_radius = max(4, int(n * 0.006))

    for x in range(margin + 1, n - margin - 1):
        left = max(margin, x - local_radius)
        right = min(n - margin, x + local_radius + 1)

        if work[x] >= work[x - 1] and work[x] >= work[x + 1] and work[x] >= np.max(work[left:right]):
            if work[x] > 0:
                raw.append({
                    "x": float(x),
                    "score": float(work[x]),
                    "support": float(support[x]),
                })

    for q in [72, 78, 84, 88, 92]:
        if n - margin > margin:
            thr = float(np.percentile(work[margin:n - margin], q))
        else:
            thr = 1.0

        if thr <= 0:
            continue

        mask = work >= thr
        mask[:margin] = False
        mask[n - margin:] = False

        for a, b in get_runs(mask):
            if b - a + 1 < 2:
                continue

            segment = work[a:b + 1]
            weights = np.maximum(segment, 1e-6)
            xs = np.arange(a, b + 1, dtype=np.float32)

            cx = float(np.sum(xs * weights) / np.sum(weights))

            raw.append({
                "x": cx,
                "score": float(np.max(segment)),
                "support": float(np.max(support[a:b + 1])),
            })

    candidates = merge_candidates(raw, merge_radius=max(3, int(min_gap * 0.25)))

    candidates = sorted(
        candidates,
        key=lambda c: c["score"] + 0.12 * c["support"],
        reverse=True
    )

    selected = []

    for item in candidates:
        x = item["x"]

        if any(abs(x - old["x"]) < min_gap for old in selected):
            continue

        selected.append(item)

        if len(selected) >= cfg.candidate_limit:
            break

    return selected


def choose_four(candidates: List[Dict], width: int, cfg: Config) -> Tuple[List[Dict], str]:
    if len(candidates) < cfg.line_count:
        return sorted(candidates, key=lambda c: c["x"]), "not_enough"

    min_gap = max(8, int(round(width * cfg.min_gap_ratio)))
    inner_span_min = 0.28

    candidates = candidates[: min(len(candidates), cfg.candidate_limit)]

    best_combo = None
    best_score = -1e9

    from itertools import combinations

    for combo in combinations(candidates, cfg.line_count):
        combo = sorted(combo, key=lambda c: c["x"])

        xs = np.array([c["x"] for c in combo], dtype=np.float32)
        gaps = np.diff(xs)

        if np.any(gaps < min_gap):
            continue

        span_ratio = float((xs[-1] - xs[0]) / max(1, width))

        if span_ratio < inner_span_min:
            continue

        base = float(sum(c["score"] for c in combo))
        support = float(sum(c.get("support", 0.0) for c in combo))

        gap_mean = float(np.mean(gaps))
        gap_std = float(np.std(gaps))

        uneven_penalty = 0.08 * gap_std / max(1.0, gap_mean)

        edge_penalty = 0.0

        for c in combo:
            edge_dist = min(c["x"], width - 1 - c["x"]) / max(1, width)

            if edge_dist < cfg.edge_exclude_ratio + 0.015:
                edge_penalty += 0.18

        final_score = base + 0.10 * support + 0.12 * span_ratio - uneven_penalty - edge_penalty

        if final_score > best_score:
            best_score = final_score
            best_combo = combo

    if best_combo is None:
        fallback = sorted(candidates[: cfg.line_count], key=lambda c: c["x"])
        return fallback, "fallback"

    return list(best_combo), "ok"


def snap_selected_lines_to_local_peaks(
    picked: List[Dict],
    score: np.ndarray,
    width: int,
    cfg: Config
) -> Tuple[List[Dict], str]:
    if not cfg.enable_snap:
        return picked, "no_snap"

    if len(picked) != cfg.line_count:
        return picked, "snap_skip"

    picked_sorted = sorted(picked, key=lambda c: c["x"])

    margin = max(12, int(round(width * cfg.edge_exclude_ratio)))
    base_gap = max(8, int(round(width * cfg.min_gap_ratio)))
    safe_gap = max(8, int(round(base_gap * cfg.snap_safe_gap_ratio)))

    radius = max(10, int(cfg.snap_radius_px))

    score_work = score.copy()
    score_work[:margin] = 0
    score_work[width - margin:] = 0

    snapped = []

    for i, item in enumerate(picked_sorted):
        old_x = int(round(item["x"]))

        left = max(margin, old_x - radius)
        right = min(width - margin - 1, old_x + radius)

        if i > 0:
            left = max(left, int(round(snapped[-1]["x"])) + safe_gap)

        if i < len(picked_sorted) - 1:
            next_old_x = int(round(picked_sorted[i + 1]["x"]))
            right = min(right, next_old_x - safe_gap)

        if right <= left:
            snapped.append(dict(item))
            continue

        segment = score_work[left:right + 1]

        if segment.size == 0 or float(np.max(segment)) <= 0:
            snapped.append(dict(item))
            continue

        best_offset = int(np.argmax(segment))
        new_x = float(left + best_offset)
        new_score = float(score_work[int(round(new_x))])

        snapped_item = dict(item)
        snapped_item["x"] = new_x
        snapped_item["score"] = max(float(item.get("score", 0.0)), new_score)
        snapped_item["snap_from"] = float(item["x"])
        snapped_item["snap_to"] = float(new_x)

        snapped.append(snapped_item)

    snapped = sorted(snapped, key=lambda c: c["x"])

    xs = [c["x"] for c in snapped]

    for i in range(len(xs) - 1):
        if xs[i + 1] - xs[i] < safe_gap:
            return picked_sorted, "snap_rejected"

    return snapped, "snap"


def detect_four_lines(gray: np.ndarray, cfg: Config) -> Dict:
    original_display = display_u8(gray)
    gray_u8 = robust_u8(gray)

    mask = detect_rod_mask(gray_u8)
    info = fit_rod_and_rotate(gray_u8, mask)

    crop_gray = info["crop_gray"]
    crop_mask = info["crop_mask"]

    body = find_body_bounds(crop_gray, crop_mask)
    score_pack = build_boundary_score(crop_gray, body)

    x1, y1, x2, y2 = body
    width = x2 - x1 + 1

    candidates = collect_candidates(score_pack["score"], score_pack["support"], cfg)
    picked, status = choose_four(candidates, width, cfg)

    snapped, snap_status = snap_selected_lines_to_local_peaks(
        picked=picked,
        score=score_pack["score"],
        width=width,
        cfg=cfg
    )

    if snap_status == "snap":
        picked = snapped
        status = f"{status}_snap"

    line_x_crop = [float(x1 + c["x"]) for c in sorted(picked, key=lambda c: c["x"])]
    scores = [float(c["score"]) for c in sorted(picked, key=lambda c: c["x"])]

    distances = []

    if len(line_x_crop) == cfg.line_count:
        distances = [
            float(line_x_crop[i + 1] - line_x_crop[i])
            for i in range(cfg.line_count - 1)
        ]

    return {
        "original_display": original_display,
        "rotation_info": info,
        "crop_gray": crop_gray,
        "body": body,
        "score_pack": score_pack,
        "candidates": candidates,
        "status": status,
        "snap_status": snap_status,
        "line_x_crop": line_x_crop,
        "scores": scores,
        "distances": distances,
    }


def draw_original_overlay(result: Dict, image_name: str, cfg: Config) -> np.ndarray:
    base = cv2.cvtColor(result["original_display"], cv2.COLOR_GRAY2BGR)

    info = result["rotation_info"]
    body = result["body"]

    x1, y1, x2, y2 = body

    line_xs = result["line_x_crop"]
    distances = result["distances"]

    green = (0, 255, 0)
    yellow = (0, 255, 255)
    cyan = (255, 255, 0)
    orange = (0, 180, 255)

    for idx, line_x in enumerate(line_xs):
        p1 = map_crop_to_original(line_x, y1, info)
        p2 = map_crop_to_original(line_x, y2, info)

        cv2.line(base, p1, p2, green, cfg.line_thickness, cv2.LINE_AA)

        mid = map_crop_to_original(line_x, y1 - 8, info)

        cv2.putText(
            base,
            f"L{idx + 1}",
            mid,
            cv2.FONT_HERSHEY_SIMPLEX,
            cfg.font_scale,
            green,
            cfg.font_thickness,
            cv2.LINE_AA
        )

    if len(line_xs) == cfg.line_count:
        arrow_y = max(0, y1 - 18)

        for i, dist in enumerate(distances):
            p_left = map_crop_to_original(line_xs[i], arrow_y, info)
            p_right = map_crop_to_original(line_xs[i + 1], arrow_y, info)

            cv2.arrowedLine(base, p_left, p_right, orange, 2, cv2.LINE_AA, tipLength=0.025)
            cv2.arrowedLine(base, p_right, p_left, orange, 2, cv2.LINE_AA, tipLength=0.025)

            mid_x = (p_left[0] + p_right[0]) // 2
            mid_y = (p_left[1] + p_right[1]) // 2

            cv2.putText(
                base,
                f"D{i + 1} = {dist:.1f}px",
                (max(5, mid_x - 70), max(20, mid_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                cfg.font_scale,
                yellow,
                cfg.font_thickness,
                cv2.LINE_AA
            )

    info_lines = [
        image_name,
        f"status = {result['status']}",
        "L = [" + ", ".join(f"{x:.1f}" for x in line_xs) + "]",
        "D = [" + ", ".join(f"{d:.1f}" for d in distances) + "] px",
    ]

    ty = 24

    for text in info_lines:
        cv2.putText(
            base,
            text,
            (12, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            cfg.font_scale,
            cyan,
            cfg.font_thickness,
            cv2.LINE_AA
        )
        ty += 26

    return base


def draw_aligned_overlay(result: Dict, image_name: str, cfg: Config) -> np.ndarray:
    crop_gray = result["crop_gray"]
    body = result["body"]

    x1, y1, x2, y2 = body

    line_xs = result["line_x_crop"]
    distances = result["distances"]

    vis = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)

    h, w = vis.shape[:2]

    green = (0, 255, 0)
    yellow = (0, 255, 255)
    cyan = (255, 255, 0)
    orange = (0, 180, 255)

    cv2.rectangle(vis, (x1, y1), (x2, y2), (90, 90, 90), 1)

    for i, line_x in enumerate(line_xs):
        xi = int(round(line_x))

        cv2.line(vis, (xi, y1), (xi, y2), green, cfg.line_thickness, cv2.LINE_AA)

        cv2.putText(
            vis,
            f"L{i + 1}",
            (xi + 4, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            cfg.font_scale,
            green,
            cfg.font_thickness,
            cv2.LINE_AA
        )

    arrow_y = max(22, y1 - 24)

    if arrow_y > h - 20:
        arrow_y = min(h - 20, y1 + 18)

    for i, dist in enumerate(distances):
        xa = int(round(line_xs[i]))
        xb = int(round(line_xs[i + 1]))

        cv2.arrowedLine(vis, (xa, arrow_y), (xb, arrow_y), orange, 2, cv2.LINE_AA, tipLength=0.025)
        cv2.arrowedLine(vis, (xb, arrow_y), (xa, arrow_y), orange, 2, cv2.LINE_AA, tipLength=0.025)

        mid = (xa + xb) // 2

        cv2.putText(
            vis,
            f"D{i + 1} = {dist:.1f}px",
            (max(5, mid - 70), max(20, arrow_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            cfg.font_scale,
            yellow,
            cfg.font_thickness,
            cv2.LINE_AA
        )

    info_lines = [
        image_name,
        f"status = {result['status']}",
        "D = [" + ", ".join(f"{d:.1f}" for d in distances) + "] px",
    ]

    ty = 24

    for text in info_lines:
        cv2.putText(
            vis,
            text,
            (12, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            cfg.font_scale,
            cyan,
            cfg.font_thickness,
            cv2.LINE_AA
        )
        ty += 26

    return vis


def draw_heatmap_debug(result: Dict, image_name: str, cfg: Config) -> np.ndarray:
    crop_gray = result["crop_gray"]
    body = result["body"]

    x1, y1, x2, y2 = body

    pack = result["score_pack"]
    score = pack["score"]
    heat = pack["heat_2d"]

    candidates = result["candidates"]
    line_xs = result["line_x_crop"]

    crop_vis = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)

    h, w = crop_vis.shape[:2]

    heat_u8 = np.clip(heat * 255, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    heat_full = np.zeros_like(crop_vis)

    heat_full[y1:y2 + 1, x1:x2 + 1] = cv2.resize(
        heat_color,
        (x2 - x1 + 1, y2 - y1 + 1),
        interpolation=cv2.INTER_LINEAR
    )

    overlay = cv2.addWeighted(crop_vis, 0.45, heat_full, 0.75, 0)

    green = (0, 255, 0)
    red = (0, 0, 255)
    cyan = (255, 255, 0)
    yellow = (0, 255, 255)

    for c in candidates[:20]:
        x = int(round(x1 + c["x"]))
        cv2.line(overlay, (x, y1), (x, y2), red, 1, cv2.LINE_AA)

    for line_x in line_xs:
        x = int(round(line_x))
        cv2.line(overlay, (x, 0), (x, h - 1), green, cfg.line_thickness, cv2.LINE_AA)

    curve_h = 120
    canvas = np.zeros((h + curve_h, w, 3), dtype=np.uint8)
    canvas[:h] = overlay

    score_n = normalize_01(score)

    for i in range(1, len(score_n)):
        xa = x1 + i - 1
        xb = x1 + i

        if xa < 0 or xb >= w:
            continue

        ya = h + curve_h - int(score_n[i - 1] * (curve_h - 12)) - 6
        yb = h + curve_h - int(score_n[i] * (curve_h - 12)) - 6

        cv2.line(canvas, (xa, ya), (xb, yb), yellow, 1, cv2.LINE_AA)

    for line_x in line_xs:
        x = int(round(line_x))
        cv2.line(canvas, (x, h), (x, h + curve_h - 1), green, 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        image_name,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        cfg.font_scale,
        cyan,
        cfg.font_thickness,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        "red = candidates, green = final, snap = local peak alignment",
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        cfg.font_scale,
        cyan,
        cfg.font_thickness,
        cv2.LINE_AA
    )

    return canvas


def main() -> None:
    cfg = Config()

    input_dir = Path(cfg.input_dir)
    output_dir = Path(cfg.output_dir)

    original_dir = output_dir / "original_visualizations_jpg"
    aligned_dir = output_dir / "aligned_visualizations_jpg"
    heat_dir = output_dir / "heatmap_debug_jpg"
    csv_path = output_dir / "measure_results.csv"

    ensure_dir(output_dir)
    ensure_dir(original_dir)
    ensure_dir(aligned_dir)
    ensure_dir(heat_dir)

    if not input_dir.exists():
        print(f"输入目录不存在: {input_dir}")
        return

    image_files = list_images(input_dir, cfg)

    if not image_files:
        print(f"没有找到图片: {input_dir}")
        return

    print("=" * 100)
    print("开始检测完整滤棒内部 4 条模糊边界，并计算 3 段像素距离")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"原图可视化: {original_dir}")
    print(f"拉直可视化: {aligned_dir}")
    print(f"热力图调试: {heat_dir}")
    print(f"结果 CSV: {csv_path}")
    print(f"局部吸附: {cfg.enable_snap}, 半径: {cfg.snap_radius_px}px")
    print(f"图片数量: {len(image_files)}")
    print("=" * 100)

    rows = []
    start = time.time()

    for image_path in tqdm(image_files, desc="检测中"):
        gray = read_gray(image_path)

        if gray is None:
            rows.append({
                "file": image_path.name,
                "status": "read_failed",
                "line_1_crop_x": "",
                "line_2_crop_x": "",
                "line_3_crop_x": "",
                "line_4_crop_x": "",
                "distance_1_2_px": "",
                "distance_2_3_px": "",
                "distance_3_4_px": "",
                "score_1": "",
                "score_2": "",
                "score_3": "",
                "score_4": "",
            })
            continue

        try:
            result = detect_four_lines(gray, cfg)

            original_vis = draw_original_overlay(result, image_path.name, cfg)
            aligned_vis = draw_aligned_overlay(result, image_path.name, cfg)
            heat_vis = draw_heatmap_debug(result, image_path.name, cfg)

            save_jpg(original_dir / f"{image_path.stem}.jpg", original_vis, cfg.jpg_quality)
            save_jpg(aligned_dir / f"{image_path.stem}.jpg", aligned_vis, cfg.jpg_quality)
            save_jpg(heat_dir / f"{image_path.stem}.jpg", heat_vis, cfg.jpg_quality)

            line_xs = result["line_x_crop"]
            distances = result["distances"]
            scores = result["scores"]

            rows.append({
                "file": image_path.name,
                "status": result["status"],
                "line_1_crop_x": round(line_xs[0], 3) if len(line_xs) > 0 else "",
                "line_2_crop_x": round(line_xs[1], 3) if len(line_xs) > 1 else "",
                "line_3_crop_x": round(line_xs[2], 3) if len(line_xs) > 2 else "",
                "line_4_crop_x": round(line_xs[3], 3) if len(line_xs) > 3 else "",
                "distance_1_2_px": round(distances[0], 3) if len(distances) > 0 else "",
                "distance_2_3_px": round(distances[1], 3) if len(distances) > 1 else "",
                "distance_3_4_px": round(distances[2], 3) if len(distances) > 2 else "",
                "score_1": round(scores[0], 4) if len(scores) > 0 else "",
                "score_2": round(scores[1], 4) if len(scores) > 1 else "",
                "score_3": round(scores[2], 4) if len(scores) > 2 else "",
                "score_4": round(scores[3], 4) if len(scores) > 3 else "",
            })

        except Exception as exc:
            rows.append({
                "file": image_path.name,
                "status": f"error: {exc}",
                "line_1_crop_x": "",
                "line_2_crop_x": "",
                "line_3_crop_x": "",
                "line_4_crop_x": "",
                "distance_1_2_px": "",
                "distance_2_3_px": "",
                "distance_3_4_px": "",
                "score_1": "",
                "score_2": "",
                "score_3": "",
                "score_4": "",
            })

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "file",
            "status",
            "line_1_crop_x",
            "line_2_crop_x",
            "line_3_crop_x",
            "line_4_crop_x",
            "distance_1_2_px",
            "distance_2_3_px",
            "distance_3_4_px",
            "score_1",
            "score_2",
            "score_3",
            "score_4",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok_count = sum(1 for r in rows if r["line_1_crop_x"] != "" and r["line_4_crop_x"] != "")
    fail_count = len(rows) - ok_count

    print("=" * 100)
    print("检测完成")
    print(f"成功数量: {ok_count}")
    print(f"失败数量: {fail_count}")
    print(f"结果 CSV: {csv_path}")
    print(f"原图可视化: {original_dir}")
    print(f"拉直可视化: {aligned_dir}")
    print(f"热力图调试: {heat_dir}")
    print(f"总耗时: {time.time() - start:.2f} 秒")
    print("=" * 100)


if __name__ == "__main__":
    main()