# Midpoint Annotator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local browser annotator for clicking four vertical midpoint boundary points per filter rod image and saving them to CSV.

**Architecture:** A Python standard-library HTTP server serves the image list, BMP image bytes, an embedded HTML annotator, and a CSV-backed annotation API. The browser draws the image on a canvas, overlays current predicted boundaries, records four clicks, and posts the midpoint coordinates back to the server.

**Tech Stack:** Python 3.10-compatible standard library, existing CSV outputs, browser HTML/CSS/JavaScript.

---

### Task 1: Annotation Data Layer

**Files:**
- Create: `src/filter_rod_boundary/annotation_server.py`
- Test: `tests/test_annotation_server.py`

- [ ] **Step 1: Write failing tests**

Test loading image records from `outputs/results.csv`-style data, respecting focus CSV order, and test upserting four midpoint coordinates into a UTF-8 CSV.

- [ ] **Step 2: Verify tests fail**

Run: `python -m pytest tests/test_annotation_server.py -v`
Expected: fails because `filter_rod_boundary.annotation_server` does not exist yet.

- [ ] **Step 3: Implement data layer**

Add `load_image_records()` and `AnnotationStore` with CSV load/save/upsert behavior.

- [ ] **Step 4: Verify tests pass**

Run: `python -m pytest tests/test_annotation_server.py -v`
Expected: pass.

### Task 2: Local Web Annotator

**Files:**
- Modify: `src/filter_rod_boundary/annotation_server.py`

- [ ] **Step 1: Add HTTP routes**

Serve `/`, `/api/images`, `/image/<id>`, `/api/annotation`, and `/api/annotations.csv`.

- [ ] **Step 2: Add embedded HTML UI**

The UI supports click-to-label four midpoint points, undo, reset, previous/next image, skip, notes, autosave after four points, and CSV download.

- [ ] **Step 3: Run all tests**

Run: `python -m pytest -q`
Expected: all tests pass.

### Task 3: Start Server

**Files:**
- No source changes expected.

- [ ] **Step 1: Start local server**

Run: `Start-Process -WindowStyle Hidden python ...`
Expected: server listens on localhost and writes annotations to `annotations/segment_midpoints.csv`.

- [ ] **Step 2: Smoke check API**

Run: `Invoke-WebRequest http://127.0.0.1:<port>/api/images`
Expected: HTTP 200 and JSON image list.
