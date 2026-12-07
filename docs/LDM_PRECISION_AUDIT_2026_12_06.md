# LDM precision audit and correction — 2026-12-06

Scope: the database-free S3 service (`backend/service/`), used by the UI's Image Analysis, Video Analysis and
Results pages. Brief: clean pavement detected as food wrappers; correct the pavement ROI; binary outcome; compact
dashboard; four screenshots + one six-column CSV per video. Production weights (`models/litter_yolo/v3_store_cctv`)
are **unchanged**; no database or S3 history was deleted.

## 1. Root cause of "clean pavement detected as food wrapper"

Measured on 45 real CCTV screenshots from 4 store-front cameras plus indoor/corrupt controls (ground truth marked by
eye on every screenshot; not yet owner-verified, see §7).

| # | Cause | Evidence |
|---|-------|----------|
| 1 | **The automatic ROI included `road`.** SegFormer ground classes were `road, sidewalk, path, earth`: the road, parked bikes and car bodies were "monitored pavement". | 5 of the 5 baseline false positives were on or next to road/vehicles or the frame border; ablation: old ROI + new rules = 1.00 precision, new ROI alone = 0.75. |
| 2 | **Model calibration gap.** On these cameras the model scores genuine litter low and certain textures high. | Real litter 0.10–0.45 (teal wrapper 0.10–0.17); frame-border slivers, tile joints, OSD digits (0.80), the EZVIZ logo, car tail lights 0.50–0.80. A higher threshold alone would remove the real litter first. |
| 3 | **No spatial validation.** Border-cut tiles, thin tile-joint slivers, boxes on people/vehicles and duplicate boxes were all accepted. | 8 false positives ≥ 0.45 touched the picture border; joint slivers had aspect 2.1–5.8, real crumpled litter 0.9–1.7. |
| 4 | **"Under review / possible" boxes were drawn and listed**, so operators read uncertain boxes as detections. | Annotated images showed LOW/REVIEW boxes. |
| 5 | **Damaged decodes were analysed.** HEVC decode damage (magenta garbage, smear) produced detections and was reported as "needs review" instead of an error. | Export `20261102_180402`: magenta share 0.86, texture-less share 0.60. |

## 2. What changed (files)

| File | Change |
|------|--------|
| `backend/service/roi.py` | Auto ground classes `sidewalk, path` (no road). Camera calibration reuse: manual polygons per camera ID, view-signature match; **camera identification** from the picture (≥ 0.80 similarity; real cameras match themselves 0.93–1.00, other cameras ≤ 0.37). |
| `backend/service/validation.py` (new) | Final validation rules: outside ROI, frame edge, pavement-joint shape, threshold 0.55 (0.40 when the same object is seen in another screenshot of the video), person/vehicle overlap (COCO detector, only when a box is left), duplicates. No colour rule. Override: `LDM_VALIDATION_JSON`. |
| `backend/service/annotate.py` (new) | Clean result image: copy of the source, thin ROI outline, validated boxes only (red-orange, class + confidence), banner `LITTER DETECTED (n)` / green `NO LITTER DETECTED - CLEAN` / grey `NOT ANALYSED`. |
| `backend/sampling/frame_quality.py` | `integrity_problem()`: decoder grey fill / blank (existing) + magenta colour garbage + texture-less smear. |
| `backend/service/analysis.py` | One pipeline for image and video: integrity → ROI resolve (calibrated → identified → automatic) → detector on the unchanged full frame → validation across the screenshots → binary outcome or ERROR. |
| `backend/service/report.py` (new) | Six-column report, dashboard statistics and alerts, all from the same stored screenshot records. |
| `backend/service/documents.py` | `report.csv` stored in each analysis folder (create-once). |
| `backend/service/app.py` | Binary job summary; `/api/dashboard`, `/api/alerts`, `/api/cameras`, `PUT/DELETE /api/cameras/{id}/roi`; `/api/results/document.csv` and `/api/detect/video/{id}/report?format=csv` = six-column report; `/api/results/checks` binary + errors. 11-column document (`format=document`, `/api/v1/reports/complete.csv`) kept for compatibility. |
| `frontend/…` | Sidebar: Dashboard, Image Analysis, Video Analysis, Results, Alerts. New Dashboard, Alerts, calibration editor (`features/ldm/`); result cards and Results page binary; six-column report table. |
| `tests/test_precision.py` (new), `tests/test_service*.py`, `frontend/tests/*` | Rules, integrity, identification, calibration API, report/dashboard/alerts, binary contract. |

## 3. Outcome contract

* Screenshot: **LITTER_DETECTED** (≥ 1 validated object) or **NO_LITTER_DETECTED** (analysed, nothing validated).
* **ERROR** (separate, never clean, never litter): corrupted/unreadable frame, no monitored pavement determined,
  automatic pavement unreliable, pavement covered by people/vehicles. Errors raise no alert and have no CSV row.
* Analysis: LITTER_DETECTED if any screenshot has litter; NO_LITTER_DETECTED if the judged screenshots are clean;
  ERROR if none could be judged.
* CSV (`report.csv`, per analysis and cumulative): `store_id,camera_id,timestamp,litter_class,confidence_score,detection_status`.
  One row per validated object; one row with empty class/score per clean screenshot. `confidence_score` is 0–100 with
  2 decimals (same scale as the existing document CSV). `timestamp` is the recording/capture time; when none is
  known it is the analysis **date only** (`YYYY-MM-DD`), never an invented time of day.
* Historical analyses stored before this change are read with the same mapping (`view_blocked` → ERROR); their
  litter lists were validated by the earlier rules (confirmed ≥ 0.60 only), so they stay comparable.

## 4. Measured comparison (same 45 screenshots, same model)

| Pipeline | Precision | Recall | F1 | Screenshot accuracy | Clean screenshots correct | Errors reported as errors |
|----------|-----------|--------|----|---------------------|---------------------------|---------------------------|
| Baseline (auto ROI with road, candidate/confirmed) | 0.545 (6 TP / 5 FP) | 0.162 | 0.25 | 0.774 | 12/12 | 0/22 (all "needs review") |
| **New, calibrated cameras** | **1.00 (13 TP / 0 FP)** | **0.351** | **0.52** | **0.903** | 12/12 | 22/22 |
| New, automatic ROI only (no calibration) | 1.00 | 0.27 | — | — | — | 16 screenshots not judged (forecourt, kiosk, cam02 need calibration) |
| Ablation: calibrated ROI, old rules | 0.75 | 0.162 | — | — | — | — |
| Ablation: new rules, old road ROI | 1.00 | 0.351 | — | — | — | — |

Latency (CPU, tiled YOLO11s): detection 3.2–4.2 s per screenshot in both pipelines (unchanged — same detector, one
pass per screenshot). ROI: automatic SegFormer ≈ 14.5 s per video; **calibrated camera 6–56 ms** (polygon + view
signature, no segmentation). The person/vehicle detector runs only on screenshots that still have a candidate box.

Not measured separately: small-object recall and false-positive rate per clean frame (the audit set is too small
to split by object size reliably; FPR on the 12 clean screenshots is 0/12 for both pipelines). The recall gain comes
from the persistence rule (a static object seen at ≥ 0.40 in two screenshots is validated) and from the ROI no
longer excluding pavement next to the road. Small-object recall remains the model's main limitation (§6).

## 5. Live validation of the running application

See §8 (filled from the live run on S3 prefix `_service_test/precision_2026_12_06/`).

## 6. Limitations

* **Recall is bounded by the model.** v3 scores most real litter on these cameras below 0.40; no rule can recover an
  object the model scores 0.10. The rules buy precision, not recall.
* Persistence assumes a fixed camera; a camera that moved between screenshots gets the single threshold (0.55).
* Uncalibrated cameras whose pavement the automatic ROI cannot find are reported as ERROR ("calibrate this camera's
  pavement once") rather than guessed — by design.
* Camera identification uses the overall view; a camera whose view changes strongly (re-aimed, heavy night/day
  change on a weak signature) must be re-calibrated (the calibration editor overwrites the record).
* The four calibrations in `config/camera_roi.json` were drawn by Claude on the audit screenshots and are marked
  `calibrated_by: claude (… awaiting owner check)`; an operator should confirm or redraw them in the UI.
* Ground truth of the audit set was marked by Claude, not by the owner.

## 7. Retraining (separate workflow — production weights untouched)

Needed to raise recall. Proposed, not run (no labels, no GPU in this environment):

1. **Labels:** annotate the v4 workspace (215 frames, 0 labels today) + the audit screenshots: every genuine litter
   object, including small/low-contrast ones.
2. **Hard negatives:** add the false-positive crops as empty-label images — tile joints, frame-border slivers, OSD
   timestamps/logos, tail lights, tyres, road markings, shadows, compression blocks (the rejected-box reasons in each
   screenshot's `rejected` diagnostics list them; mine them from `_service_test` analyses).
3. Train **v4** into a new folder (`models/litter_yolo/v4_store_cctv/`), never over `v3_store_cctv`; same 10 classes.
4. Evaluate v4 vs v3 with the same harness on a held-out camera, report precision/recall/F1/FPR/small-object recall.
5. Switch with `LDM_MODEL_PATH` only after owner approval; rollback = unset it.

## 8. Live validation results

(filled in below after the live run)
