from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


ANNOTATION_FIELDNAMES = [
    "image_path",
    "status",
    "gt_left_end_x",
    "gt_left_end_y",
    "gt_l1_mid_x",
    "gt_l1_mid_y",
    "gt_l2_mid_x",
    "gt_l2_mid_y",
    "gt_l3_mid_x",
    "gt_l3_mid_y",
    "gt_l4_mid_x",
    "gt_l4_mid_y",
    "gt_right_end_x",
    "gt_right_end_y",
    "notes",
    "updated_at",
]

POINT_FIELDS = [
    ("gt_left_end_x", "gt_left_end_y"),
    ("gt_l1_mid_x", "gt_l1_mid_y"),
    ("gt_l2_mid_x", "gt_l2_mid_y"),
    ("gt_l3_mid_x", "gt_l3_mid_y"),
    ("gt_l4_mid_x", "gt_l4_mid_y"),
    ("gt_right_end_x", "gt_right_end_y"),
]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _int_or_none(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def _float_or_none(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def load_image_records(results_csv: str | Path, focus_csv: str | Path | None = None) -> list[dict[str, Any]]:
    rows = _read_csv_rows(Path(results_csv))
    if not rows:
        return []

    by_path = {row["image_path"]: row for row in rows}
    if focus_csv:
        focus_paths = [row["image_path"] for row in _read_csv_rows(Path(focus_csv)) if row.get("image_path")]
        ordered_rows = [by_path[path] for path in focus_paths if path in by_path]
    else:
        ordered_rows = rows

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ordered_rows):
        predictions = []
        for line_idx in range(1, 5):
            x = _int_or_none(row.get(f"line_{line_idx}_x"))
            confidence = _float_or_none(row.get(f"line_{line_idx}_confidence"))
            if x is not None:
                predictions.append({"x": x, "confidence": confidence})

        endpoint_predictions = []
        left_x = _int_or_none(row.get("rod_left_x"))
        right_x = _int_or_none(row.get("rod_right_x"))
        if left_x is not None:
            endpoint_predictions.append({"x": left_x, "kind": "left_end"})
        if right_x is not None:
            endpoint_predictions.append({"x": right_x, "kind": "right_end"})

        records.append(
            {
                "id": idx,
                "image_path": row["image_path"],
                "status": row.get("status", ""),
                "overall_confidence": _float_or_none(row.get("overall_confidence")),
                "roi": {
                    "x0": _int_or_none(row.get("roi_x0")),
                    "y0": _int_or_none(row.get("roi_y0")),
                    "x1": _int_or_none(row.get("roi_x1")),
                    "y1": _int_or_none(row.get("roi_y1")),
                },
                "endpoint_predictions": endpoint_predictions,
                "predictions": predictions,
            }
        )
    return records


class AnnotationStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load_rows(self) -> list[dict[str, str]]:
        rows = _read_csv_rows(self.path)
        normalized = []
        for row in rows:
            normalized.append({field: row.get(field, "") for field in ANNOTATION_FIELDNAMES})
        return normalized

    def by_image_path(self) -> dict[str, dict[str, str]]:
        return {row["image_path"]: row for row in self.load_rows()}

    def ensure_file(self) -> None:
        if self.path.exists():
            return
        self._write_rows([])

    def upsert(self, image_path: str, status: str, points: list[dict[str, Any]], notes: str = "") -> None:
        if len(points) != len(POINT_FIELDS):
            raise ValueError("annotation must contain exactly 6 rod points")

        row = {field: "" for field in ANNOTATION_FIELDNAMES}
        row["image_path"] = image_path
        row["status"] = status
        row["notes"] = notes
        row["updated_at"] = datetime.now().isoformat(timespec="seconds")
        for point, (x_field, y_field) in zip(points, POINT_FIELDS):
            row[x_field] = f"{float(point['x']):.2f}"
            row[y_field] = f"{float(point['y']):.2f}"

        rows = self.load_rows()
        replaced = False
        for row_idx, existing in enumerate(rows):
            if existing["image_path"] == image_path:
                rows[row_idx] = row
                replaced = True
                break
        if not replaced:
            rows.append(row)
        self._write_rows(rows)

    def _write_rows(self, rows: list[dict[str, str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)


class AnnotatorApp:
    def __init__(self, root: Path, records: list[dict[str, Any]], store: AnnotationStore):
        self.root = root.resolve()
        self.records = records
        self.store = store

    def image_path_for_id(self, image_id: int) -> Path:
        if image_id < 0 or image_id >= len(self.records):
            raise IndexError("image id out of range")
        image_path = Path(self.records[image_id]["image_path"])
        if not image_path.is_absolute():
            image_path = self.root / image_path
        return image_path

    def image_payload(self) -> list[dict[str, Any]]:
        annotations = self.store.by_image_path()
        payload = []
        for record in self.records:
            item = dict(record)
            item["annotation"] = annotations.get(record["image_path"])
            item["image_url"] = f"/image/{record['id']}"
            payload.append(item)
        return payload

    def save_annotation(self, body: dict[str, Any]) -> dict[str, Any]:
        image_id = int(body["id"])
        if image_id < 0 or image_id >= len(self.records):
            raise ValueError("image id out of range")
        record = self.records[image_id]
        points = body.get("points")
        if not isinstance(points, list):
            raise ValueError("points must be a list")
        self.store.upsert(record["image_path"], record.get("status", ""), points, str(body.get("notes", "")))
        return {"ok": True, "annotation": self.store.by_image_path().get(record["image_path"])}


def _json_bytes(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def make_handler(app: AnnotatorApp) -> type[BaseHTTPRequestHandler]:
    class AnnotatorHandler(BaseHTTPRequestHandler):
        server_version = "FilterRodAnnotator/0.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/":
                    self._send_bytes(HTTPStatus.OK, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif parsed.path == "/api/images":
                    self._send_json(HTTPStatus.OK, app.image_payload())
                elif parsed.path == "/api/annotations.csv":
                    app.store.ensure_file()
                    self._send_bytes(
                        HTTPStatus.OK,
                        app.store.path.read_bytes(),
                        "text/csv; charset=utf-8",
                        {"Content-Disposition": 'attachment; filename="rod_six_points.csv"'},
                    )
                elif parsed.path.startswith("/image/"):
                    image_id = int(parsed.path.rsplit("/", 1)[-1])
                    image_path = app.image_path_for_id(image_id)
                    if not image_path.exists():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"image not found: {image_path}"})
                        return
                    self._send_bytes(HTTPStatus.OK, image_path.read_bytes(), "image/bmp")
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/annotation":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                self._send_json(HTTPStatus.OK, app.save_annotation(body))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            self._send_bytes(status, _json_bytes(payload), "application/json; charset=utf-8")

        def _send_bytes(
            self,
            status: HTTPStatus,
            payload: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)

    return AnnotatorHandler


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>滤棒分段中点标注</title>
  <style>
    :root {
      color-scheme: light;
      font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #1d2430;
      --muted: #697386;
      --line: #d7dce5;
      --accent: #1f6feb;
      --warn: #cc6b00;
      --good: #0f8f57;
      --mark: #d32232;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      min-height: 100vh;
    }
    header {
      height: 56px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 0 18px;
      background: var(--panel);
      border-bottom: 1px solid var(--line);
      position: sticky;
      top: 0;
      z-index: 3;
    }
    .title {
      font-size: 16px;
      font-weight: 650;
      white-space: nowrap;
    }
    .toolbar, .nav {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    button, a.button {
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 6px;
      min-height: 34px;
      padding: 6px 11px;
      font-size: 14px;
      text-decoration: none;
      cursor: pointer;
    }
    button.primary {
      border-color: var(--accent);
      background: var(--accent);
      color: white;
    }
    button:disabled {
      opacity: 0.45;
      cursor: default;
    }
    main {
      display: grid;
      grid-template-columns: minmax(260px, 1fr) 330px;
      gap: 14px;
      padding: 14px;
    }
    .stage {
      background: #10151d;
      border: 1px solid #202938;
      border-radius: 8px;
      min-height: calc(100vh - 84px);
      overflow: auto;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 12px;
    }
    canvas {
      max-width: 100%;
      height: auto;
      background: #222;
      cursor: crosshair;
      image-rendering: auto;
    }
    aside {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-height: calc(100vh - 84px);
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .meta {
      display: grid;
      gap: 8px;
      font-size: 14px;
    }
    .path {
      word-break: break-all;
      color: var(--muted);
      line-height: 1.45;
    }
    .status-line {
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }
    .pill {
      border-radius: 999px;
      padding: 3px 9px;
      background: #eef2f8;
      color: #32415a;
      font-size: 12px;
    }
    .pill.saved { background: #e7f6ee; color: var(--good); }
    .pill.pending { background: #fff2df; color: var(--warn); }
    .points {
      border-top: 1px solid var(--line);
      border-bottom: 1px solid var(--line);
      padding: 10px 0;
      display: grid;
      gap: 7px;
      font-variant-numeric: tabular-nums;
      font-size: 14px;
    }
    .point-row {
      display: grid;
      grid-template-columns: 54px 1fr;
      gap: 8px;
    }
    .empty { color: var(--muted); }
    textarea {
      width: 100%;
      min-height: 74px;
      resize: vertical;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
      font: inherit;
    }
    .list {
      flex: 1;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 6px;
      min-height: 120px;
    }
    .item {
      width: 100%;
      text-align: left;
      border: 0;
      border-bottom: 1px solid var(--line);
      border-radius: 0;
      padding: 8px 10px;
      min-height: 38px;
      display: flex;
      justify-content: space-between;
      gap: 8px;
    }
    .item.active {
      background: #eaf2ff;
      color: #0f4da0;
      font-weight: 650;
    }
    .item .name {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .item .done {
      color: var(--good);
      flex: 0 0 auto;
    }
    .hint {
      display: none;
    }
    .guide {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }
    @media (max-width: 980px) {
      header { height: auto; min-height: 56px; align-items: flex-start; padding: 10px 12px; }
      main { grid-template-columns: 1fr; }
      aside { min-height: auto; }
    }
  </style>
</head>
<body>
  <header>
    <div class="title">滤棒分段中点标注</div>
    <div class="nav">
      <button id="prevBtn">上一张</button>
      <button id="nextBtn">下一张</button>
      <button id="undoBtn">撤销</button>
      <button id="resetBtn">重标本图</button>
      <button id="saveBtn" class="primary">保存</button>
      <a class="button" href="/api/annotations.csv">下载 CSV</a>
    </div>
  </header>
  <main>
    <section class="stage">
      <canvas id="canvas"></canvas>
    </section>
    <aside>
      <div class="meta">
        <div class="status-line">
          <span id="counter" class="pill">0 / 0</span>
          <span id="imageStatus" class="pill">status</span>
          <span id="saveStatus" class="pill pending">未保存</span>
        </div>
        <div id="path" class="path"></div>
        <div class="guide">Click 6 points in order: Left, L1, L2, L3, L4, Right. The page auto-saves after point 6.</div>
        <div class="hint">从左到右点 4 个分段边界的竖直中点。第 4 个点后会自动保存；需要改就点“重标本图”。</div>
      </div>
      <div id="points" class="points"></div>
      <textarea id="notes" placeholder="备注，可不填"></textarea>
      <div class="toolbar">
        <button id="skipBtn">跳过</button>
      </div>
      <div id="imageList" class="list"></div>
    </aside>
  </main>
  <script>
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const image = new Image();
    let records = [];
    let index = 0;
    let points = [];
    let savedPathSet = new Set();
    const annotationFields = [
      {label: "Left", x: "gt_left_end_x", y: "gt_left_end_y"},
      {label: "L1", x: "gt_l1_mid_x", y: "gt_l1_mid_y"},
      {label: "L2", x: "gt_l2_mid_x", y: "gt_l2_mid_y"},
      {label: "L3", x: "gt_l3_mid_x", y: "gt_l3_mid_y"},
      {label: "L4", x: "gt_l4_mid_x", y: "gt_l4_mid_y"},
      {label: "Right", x: "gt_right_end_x", y: "gt_right_end_y"},
    ];
    const requiredPointCount = annotationFields.length;

    const els = {
      counter: document.getElementById("counter"),
      imageStatus: document.getElementById("imageStatus"),
      saveStatus: document.getElementById("saveStatus"),
      path: document.getElementById("path"),
      points: document.getElementById("points"),
      notes: document.getElementById("notes"),
      list: document.getElementById("imageList"),
      prev: document.getElementById("prevBtn"),
      next: document.getElementById("nextBtn"),
      undo: document.getElementById("undoBtn"),
      reset: document.getElementById("resetBtn"),
      save: document.getElementById("saveBtn"),
      skip: document.getElementById("skipBtn"),
    };

    async function loadRecords() {
      const res = await fetch("/api/images");
      records = await res.json();
      savedPathSet = new Set(records.filter(r => isCompleteAnnotation(r.annotation)).map(r => r.image_path));
      index = firstUnlabeledIndex();
      renderList();
      loadCurrent();
    }

    function firstUnlabeledIndex() {
      const idx = records.findIndex(r => !isCompleteAnnotation(r.annotation));
      return idx === -1 ? 0 : idx;
    }

    function isCompleteAnnotation(annotation) {
      return annotationToPoints(annotation).length === requiredPointCount;
    }

    function annotationToPoints(annotation) {
      if (!annotation) return [];
      const output = [];
      for (const field of annotationFields) {
        const x = Number(annotation[field.x]);
        const y = Number(annotation[field.y]);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return [];
        output.push({x, y});
      }
      return output;
    }

    function loadCurrent() {
      const record = records[index];
      if (!record) return;
      points = annotationToPoints(record.annotation);
      els.notes.value = record.annotation?.notes || "";
      image.onload = () => {
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
        draw();
      };
      image.src = `${record.image_url}?t=${Date.now()}`;
      updatePanel();
      renderList();
    }

    function draw() {
      const record = records[index];
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0);
      drawRoi(record.roi);
      drawPredictions(record);
      drawPoints();
    }

    function drawRoi(roi) {
      if (!roi || roi.x0 == null) return;
      ctx.save();
      ctx.strokeStyle = "rgba(31, 111, 235, 0.85)";
      ctx.lineWidth = 2;
      ctx.setLineDash([8, 7]);
      ctx.strokeRect(roi.x0, roi.y0, roi.x1 - roi.x0, roi.y1 - roi.y0);
      ctx.restore();
    }

    function drawPredictions(record) {
      const roi = record.roi || {};
      const y0 = roi.y0 ?? 0;
      const y1 = roi.y1 ?? canvas.height;
      ctx.save();
      ctx.strokeStyle = "rgba(255, 128, 0, 0.95)";
      ctx.lineWidth = 3;
      ctx.setLineDash([]);
      for (const pred of record.endpoint_predictions || []) {
        ctx.beginPath();
        ctx.moveTo(pred.x, y0);
        ctx.lineTo(pred.x, y1);
        ctx.stroke();
      }
      ctx.strokeStyle = "rgba(255, 169, 38, 0.9)";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 5]);
      for (const pred of record.predictions || []) {
        ctx.beginPath();
        ctx.moveTo(pred.x, y0);
        ctx.lineTo(pred.x, y1);
        ctx.stroke();
      }
      ctx.restore();
    }

    function drawPoints() {
      ctx.save();
      ctx.font = "24px Microsoft YaHei, Segoe UI, Arial";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let i = 0; i < points.length; i++) {
        const p = points[i];
        ctx.strokeStyle = "rgba(211, 34, 50, 0.95)";
        ctx.fillStyle = "rgba(211, 34, 50, 0.95)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(p.x - 16, p.y);
        ctx.lineTo(p.x + 16, p.y);
        ctx.moveTo(p.x, p.y - 16);
        ctx.lineTo(p.x, p.y + 16);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(p.x, p.y, 13, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.fillText(String(i + 1), p.x, p.y + 1);
      }
      ctx.restore();
    }

    function updatePanel() {
      const record = records[index];
      els.counter.textContent = `${index + 1} / ${records.length}`;
      els.imageStatus.textContent = record.status || "unknown";
      els.path.textContent = record.image_path;
      const saved = savedPathSet.has(record.image_path);
      els.saveStatus.textContent = saved ? "已保存" : "未保存";
      els.saveStatus.textContent = saved ? "Saved" : "Pending";
      els.saveStatus.className = saved ? "pill saved" : "pill pending";
      els.prev.disabled = index <= 0;
      els.next.disabled = index >= records.length - 1;
      els.undo.disabled = points.length === 0;
      els.save.disabled = points.length !== requiredPointCount;
      renderPoints();
    }

    function renderPoints() {
      const rows = [];
      for (let i = 0; i < requiredPointCount; i++) {
        const field = annotationFields[i];
        const p = points[i];
        const value = p ? `x=${p.x.toFixed(2)}, y=${p.y.toFixed(2)}` : `<span class="empty">Waiting</span>`;
        rows.push(`<div class="point-row"><strong>${field.label}</strong><div>${value}</div></div>`);
      }
      els.points.innerHTML = rows.join("");
      return;
      for (let i = 0; i < 4; i++) {
        const p = points[i];
        const value = p ? `x=${p.x.toFixed(2)}, y=${p.y.toFixed(2)}` : `<span class="empty">等待点击</span>`;
        rows.push(`<div class="point-row"><strong>L${i + 1}</strong><div>${value}</div></div>`);
      }
      els.points.innerHTML = rows.join("");
    }

    function renderList() {
      els.list.innerHTML = records.map((record, i) => {
        const parts = record.image_path.split(/[\\/]/);
        const name = parts.slice(-2).join("/");
        const done = savedPathSet.has(record.image_path) ? `<span class="done">已标</span>` : "";
        return `<button class="item ${i === index ? "active" : ""}" data-index="${i}"><span class="name">${name}</span>${done}</button>`;
      }).join("");
      els.list.querySelectorAll(".item").forEach(btn => {
        btn.addEventListener("click", () => {
          index = Number(btn.dataset.index);
          loadCurrent();
        });
      });
    }

    function canvasPointFromEvent(event) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: (event.clientX - rect.left) * canvas.width / rect.width,
        y: (event.clientY - rect.top) * canvas.height / rect.height,
      };
    }

    canvas.addEventListener("click", async (event) => {
      if (points.length >= requiredPointCount) return;
      points.push(canvasPointFromEvent(event));
      draw();
      updatePanel();
      if (points.length === requiredPointCount) {
        await saveAnnotation(true);
      }
    });

    async function saveAnnotation(autoAdvance) {
      if (points.length !== requiredPointCount) return;
      const record = records[index];
      const res = await fetch("/api/annotation", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({id: record.id, points, notes: els.notes.value}),
      });
      const body = await res.json();
      if (!res.ok || !body.ok) {
        alert(body.error || "保存失败");
        return;
      }
      record.annotation = body.annotation;
      savedPathSet.add(record.image_path);
      updatePanel();
      renderList();
      if (autoAdvance && index < records.length - 1) {
        setTimeout(() => {
          index += 1;
          loadCurrent();
        }, 500);
      }
    }

    els.prev.addEventListener("click", () => { if (index > 0) { index -= 1; loadCurrent(); } });
    els.next.addEventListener("click", () => { if (index < records.length - 1) { index += 1; loadCurrent(); } });
    els.skip.addEventListener("click", () => { if (index < records.length - 1) { index += 1; loadCurrent(); } });
    els.undo.addEventListener("click", () => { points.pop(); draw(); updatePanel(); });
    els.reset.addEventListener("click", () => { points = []; els.notes.value = ""; draw(); updatePanel(); });
    els.save.addEventListener("click", () => saveAnnotation(false));
    els.notes.addEventListener("input", updatePanel);

    document.addEventListener("keydown", (event) => {
      if (event.target.tagName === "TEXTAREA") return;
      if (event.key === "Backspace") { points.pop(); draw(); updatePanel(); }
      if (event.key === "ArrowLeft" && index > 0) { index -= 1; loadCurrent(); }
      if (event.key === "ArrowRight" && index < records.length - 1) { index += 1; loadCurrent(); }
    });

    loadRecords().catch(err => {
      document.body.innerHTML = `<pre style="padding:20px;color:#b00020">${err.stack || err}</pre>`;
    });
  </script>
</body>
</html>
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local filter rod six-point annotation web tool")
    parser.add_argument("--results", default="outputs/results.csv", help="Detection CSV to annotate")
    parser.add_argument("--annotations", default="annotations/rod_six_points.csv", help="Annotation CSV output")
    parser.add_argument("--focus", default=None, help="Optional CSV with image_path rows to annotate first/only")
    parser.add_argument("--root", default=".", help="Workspace root used to resolve relative image paths")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_image_records(args.results, args.focus)
    if not records:
        raise SystemExit(f"no image records found in {args.results}")
    app = AnnotatorApp(Path(args.root), records, AnnotationStore(args.annotations))
    handler = make_handler(app)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"annotator serving {len(records)} images at http://{args.host}:{args.port}/")
    print(f"annotations: {Path(args.annotations).resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
