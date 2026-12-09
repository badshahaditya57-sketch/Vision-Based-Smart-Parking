# Research Roadmap: From Crop Classification to Parking-Scene Understanding

## Current, verified scope

The current system classifies **one already-cropped parking-space image** as empty or occupied. It is not yet a parking-space detector, vehicle detector, multi-camera tracker, or live CCTV product.

The existing benchmark reports date-grouped out-of-fold results on 3,991 PKLot-derived crops from 98 acquisition dates. The CNN's pooled accuracy and macro-F1 are reported as 95.99%. These results are dataset-specific; they do not establish performance on a new car park, camera, season, or weather condition.

## Priority 1 — Establish an external evaluation set

**Goal:** Measure whether the crop classifier transfers beyond the data used for model development.

1. Select a legally usable, independently sourced parking dataset or collect a small consented test set.
2. Record source, license/permission, camera/site, date, weather/lighting, and label protocol.
3. Freeze the current model before inspecting external test labels.
4. Report per-site and per-condition precision, recall, macro-F1, confusion matrices, and confidence intervals.
5. Compare against a simple baseline and document any domain shift.

**Acceptance gate:** No external-test tuning. Publish the dataset provenance and a reproducible evaluation command. If external data cannot be obtained, explicitly mark this milestone as pending rather than presenting synthetic perturbations as external validation.

## Priority 2 — Move from crops to complete scenes

**Goal:** Accept a full parking-lot frame and infer occupancy for each marked space.

Recommended staged design:

1. **Space definition:** Start with manually defined polygon/ quadrilateral regions for a fixed camera. Store coordinates in a versioned JSON configuration.
2. **Perspective handling:** Normalize each region to the classifier's expected 64 × 128 grayscale input while preserving the original frame for overlays.
3. **Occupancy inference:** Run the existing classifier per region and return per-space label and score.
4. **Temporal smoothing:** Use a short, documented rolling window or hysteresis rule to reduce flicker. Evaluate the delay this introduces.
5. **Overlay and count:** Draw region boundaries, labels, occupied/available counts, and timestamp on the original frame.

This fixed-camera prototype is a more defensible first step than claiming general-purpose parking-space detection. A learned detector can be considered later when representative bounding-box or segmentation annotations are available.

**Acceptance gate:** Demonstrate on held-out full frames from a camera not used to configure the regions. Report per-space and lot-level metrics, processing latency, and failure cases.

## Priority 3 — Measure operational performance

Benchmark the complete pipeline, not just the neural-network forward pass:

- hardware, operating system, Python and library versions;
- image resolution, number of spaces, batch size and warm-up procedure;
- median and p95 end-to-end latency, throughput (FPS), and peak memory;
- performance on CPU and, where available, GPU;
- behavior on unreadable frames, camera outages, glare, shadows, rain and occlusion.

Do not label the dashboard as live or real-time unless a live source is actually connected and measured.

## Priority 4 — Calibration, reliability and interpretability

- Evaluate calibration with reliability diagrams, Brier score and expected calibration error on held-out data.
- Choose an abstention/“needs review” threshold from validation data; do not treat raw softmax as calibrated confidence.
- Report class-specific error costs. A false-empty prediction can be more operationally costly than a false-occupied prediction.
- Use Grad-CAM as a qualitative diagnostic, not proof that the model reasons correctly.
- Keep a versioned error gallery with anonymized examples and known failure categories.

## Reproducibility checklist

- [ ] Pin tested dependency versions and record Python version.
- [ ] Keep raw data and private footage out of Git; document provenance and access instructions.
- [ ] Save random seeds, split assignments, model configuration and checkpoint hash.
- [ ] Keep all model selection inside training/validation partitions.
- [ ] Preserve the date-grouped outer test folds for final reporting.
- [ ] Run automated tests and syntax checks on every pull request.
- [ ] Distinguish cross-validation, robustness experiments, external validation and deployment measurements in all reports.

## Suggested research questions

1. How much does performance change when an entire acquisition date or camera is held out?
2. Which visual conditions explain the observed sensitivity to reduced contrast and image noise?
3. Does temporal smoothing improve lot-level occupancy accuracy without unacceptable detection delay?
4. How well calibrated are empty/occupied probabilities under camera and lighting shift?
5. Which model offers the best accuracy-latency trade-off on low-cost edge hardware?

## Reporting rule

Every result must name its dataset, split protocol, sample count, metric definition and evaluation stage. Planned capabilities must remain labelled as planned until implemented and measured.
