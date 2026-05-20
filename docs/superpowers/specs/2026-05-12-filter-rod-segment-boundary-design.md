# Filter Rod Segment Boundary Detection Design

## Goal

Build a first working detector for filter rod internal segment boundaries. The current data contains short rods where each image should have exactly four internal vertical segment lines. The first version should reliably detect those four lines, save visual overlays for human review, and produce structured numeric results.

The design should also avoid hard-coding assumptions that would block future support for a long uncut filter rod. Future long-rod detection can reuse the same line-response logic with a scanning or periodicity layer.

## Current Context

- Workspace currently contains data and reference PDFs, but no implementation code.
- Images live under `data/` and are BMP files.
- Current sample set has 20 images split into large-angle and small-angle views.
- All inspected images are grayscale-like BMPs with size `2048 x 1496`.
- The target is the internal segment boundary, not the outer rod contour or the left/right rod ends.
- There is no ground-truth annotation yet.
- User environment is `py310cu121`. The first implementation does not require CUDA.

## Scope

In scope for the first version:

- Recursively read `.bmp` images from `data/`.
- Detect four internal vertical segment boundaries per image.
- Output each detected line as an `x` coordinate with a confidence score.
- Generate overlay images for human inspection.
- Generate debug artifacts that make tuning practical.
- Mark uncertain images instead of silently pretending every result is correct.

Out of scope for the first version:

- Training a neural network.
- Defect classification.
- Automated numeric accuracy metrics against ground truth.
- Full long uncut rod support.
- Production camera integration or online rejection control.

## Recommended Approach

Use a traditional computer vision baseline with stability constraints.

The detector should first isolate the visible rod body, then compute a one-dimensional response curve over the x-axis. Internal segment boundaries appear as thin vertical bright lines or local contrast changes inside the rod body, so they should create peaks in that response curve. Candidate peaks are then filtered and selected using the expected count, minimum spacing, and margin constraints.

This approach is recommended because the current dataset is small and unannotated. It is explainable, fast to iterate, and produces debug outputs that the user can judge visually. A learning-based approach remains a future option after enough reviewed results or manual labels exist.

## Inputs

The command-line entry point should accept:

- `--input`: image file or directory. Default: `data`.
- `--output`: output directory. Default: `outputs`.
- `--expected-lines`: current default `4`.
- `--debug`: whether to save ROI and response-curve debug images. Default: enabled for early development.

The implementation should support nested directories and preserve enough path information in outputs to avoid filename collisions.

## Outputs

The first version should write:

- `outputs/overlays/`: preview images with detected vertical lines drawn over the source image.
- `outputs/results.csv`: one row per image with image path, status, detected x coordinates, per-line confidence scores, and overall confidence.
- `outputs/debug/`: optional artifacts such as the rod ROI, x-axis response curve, candidate peaks, and selected peaks.

Statuses:

- `ok`: four plausible lines were found with clear responses and reasonable spacing.
- `low_confidence`: four lines were produced, but one or more confidence or spacing checks were weak.
- `failed`: the detector could not produce a plausible set of four lines.

## Algorithm

1. Load image as grayscale.
2. Estimate the rod body region.
   - Use brightness and geometry to find the long horizontal rod region.
   - Keep only the central body region between the outer rod boundaries.
   - Exclude left and right end areas where clamps and end highlights are likely.
3. Build a vertical line response over x.
   - Work only inside the rod ROI.
   - For each x position, measure vertical boundary evidence using local contrast, vertical bright-line strength, or x-gradient response.
   - Smooth the one-dimensional response to reduce texture noise.
4. Generate candidate peaks.
   - Detect local maxima in the response curve.
   - Merge peaks that are closer than a minimum distance.
   - Drop candidates near excluded margins or outside the reliable rod body.
5. Select the final four lines.
   - Prefer stronger peaks.
   - Enforce a minimum spacing between selected peaks.
   - Prefer a plausible distribution across the rod body.
6. Score and classify the result.
   - Per-line confidence should come from normalized response strength and local peak prominence.
   - Overall confidence should combine count success, line strengths, and spacing sanity.
7. Save outputs.
   - Write coordinates and confidence scores to CSV.
   - Draw selected lines on overlay images.
   - Save debug plots for tuning and error analysis.

## Parameter And Tuning Strategy

Start with conservative defaults for the current images:

- `expected_lines = 4`
- left/right margin exclusion to avoid clamp and rod-end interference
- minimum peak distance to avoid duplicate detection of the same segment line
- smoothing window for the x response
- confidence thresholds for `ok`, `low_confidence`, and `failed`

These parameters should live in one place, either a config object or a small YAML/JSON config file. The first implementation can expose the most important parameters through CLI flags if that keeps tuning fast.

## Human Review Loop

Because there is no ground truth yet, first validation is visual:

1. Run the detector on all current images.
2. Review overlay images.
3. Mark wrong, weak, or missing detections.
4. Tune parameters using debug response curves.
5. Once a batch looks correct, save reviewed x coordinates as lightweight ground truth for future automatic evaluation.

The initial success criterion is practical: each of the current 20 images should show four vertical lines aligned with the visible internal segment boundaries, with questionable cases marked as `low_confidence` rather than hidden.

## Future Long-Rod Extension

For an uncut long filter rod, the same response curve can be computed over the longer rod axis. The selection layer should change from fixed four-line selection to one of these modes:

- estimate periodic spacing from the response curve and select repeated peaks
- scan fixed-size windows and merge detections across windows
- use a product configuration that supplies expected segment pitch

This future layer should reuse the current ROI extraction, response computation, peak detection, overlay, CSV, and confidence reporting.

## Open Notes

- The PDF references have not yet been fully extracted because local PDF text tooling is not installed.
- Git is not available in the current shell, so committing the design document may not be possible from this environment.
- CUDA is available in the user's target environment, but this first design intentionally does not depend on GPU execution.
