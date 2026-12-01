# Shadow / surface false positives: investigation and validation experiment

Status: **investigation complete; lightweight validation implemented but NOT accepted (off by default).**
The model-level correction (section 5) is the recommended next step and needs owner approval.

## 1. Reproduction (problem footage)

Video `20261119_20261119163013_20261119163458_163015.mp4`, Quick-check job `sv_20261201_111145_f76137`
(v3_store_cctv, 2560x1440, monitored region on, tiled inference on the region crop at imgsz 1280).

| screenshot | confirmed "litter" | what it actually is |
|---|---|---|
| s2 | plastic_piece 0.71 at (752,527), 21x7 px | paver joint on the tip of the person's head shadow |
| s2 | plastic_piece 0.61 at (832,1375) | wet paver fragment |
| s3 | plastic_piece 0.80 + food_wrapper 0.63 at (753,516-535) | same joint, shadow boundary |
| s4 | food_wrapper 0.73 at (1010,443), 14x7 px | paver joint at the tree-shadow edge |
| s4 | plastic_piece 0.70 at (752,527) | same joint, shadow boundary |
| s4 | food_wrapper 0.63 at (0,989), 6x6 px | joint at the image border |

The real litter in the scene (green snack packet near (780,1030)) receives no box at all.
Crops: every one of the 18 confirmed/candidate boxes is a 6-21 px element of the interlocking-paver joint pattern;
the confirmed ones sit where a shadow edge crosses a joint.

## 2. Root cause

1. **Model**: v3_store_cctv was fine-tuned (imgsz 640, base = a synthetic-data model) on data with no hard negatives
   for paver joints / shadow boundaries; its validation metrics (mAP50 0.995) come from the same distribution and say
   nothing about real CCTV surfaces. A dark groove with a bright rim at 14x7 px looks like the small synthetic litter
   it learnt.
2. **Inference resolution amplifies it**: tiled inference at native 2560x1440 lets the detector see individual joint
   grooves as separate 10-20 px objects.
3. **Promotion rule**: a still screenshot is confirmed on confidence alone (`confirm_single_image`,
   conf >= 0.60) - no other evidence is required, so any texture response above 0.60 becomes "litter".
4. Not the cause: preprocessing, the class mapping, CSV/dashboard code (they faithfully report the detector's
   confirmed boxes), or the ROI (the joints are inside the pavement region it is supposed to keep).

## 3. What was tried (backend/detection/object_validation.py)

Camera-independent evidence at original resolution, before confirmation/annotation/alerts/CSV:
recurrence of the patch in its neighbourhood (zero-mean NCC on log reflectance with shading removed by an
edge-preserving median), LAB chromaticity distinctiveness, reflectance distinctiveness. Reject only when the patch
recurs AND shows no colour/reflectance evidence; weak evidence -> under review. Integrated in `detect_image`
(images, Quick-check screenshots) and the full-video frame loop; rejected boxes are labelled "not litter: shadow edge /
surface pattern" without class or score. Switch: `validation.enabled` (DetectionSettings).

## 4. Results (development data only; held-out test videos were not used)

Safety set: 1,864 verified genuine litter boxes (dataset/exp_aug100, generated street scenes, mostly tiny) assessed
as if detected, also with synthetic shadows (hard/soft edges, bluish/neutral) cast fully, partly or near.

| setting | problem-run boxes rejected | confirmed FPs still confirmed | genuine litter rejected (none / full / partial / near shadow) |
|---|---|---|---|
| v1 (NCC on raw intensity) | 8/16 | 2 | 4.9 / 5.9 / **24.8** / 4.2 % |
| + shading removal | 9/16 | 3 | 5.1 / 6.9 / 8.2 / 4.8 % |
| + reflectance cue, light_pct 0.2 (best balance) | 8/16 | 4 of 6 | 3.7 / 5.6 / 6.1 / 3.7 % |
| NCC 0.65 | 9/16 | 2 of 6 | 9.3 / 13.0 / 15.2 / 8.5 % |
| NCC 0.62 | 12/16 | 1 of 6 | 16.5 / 22.3 / 24.5 / 18.4 % |

Conclusion: no setting removes the shadow-boundary joints without losing a material share of genuine small litter.
Per the brief ("do not conceal the limitation through excessive post-processing"), the validation stays OFF by default
(production detection unchanged) and the correction moves to the model.

## 5. Model-level correction plan (separate controlled experiment; needs approval)

* Hard negatives (no labels = background): frames of the problem camera and of every pavement camera with shadows of
  people, trees, buildings, vehicles; shadow boundaries across joints; wet patches; night light pools - sampled
  across the day (`backend/services/negative_mining.py` already mines candidate boxes for human review).
* Positives under sunlight, full shadow, partial shadow and mixed light, including small wrappers on joints; the
  green snack packet of the problem video is a known miss.
* Split by video/camera (never by frame); evaluate the candidate against v3 on an independent set with the metrics of
  the brief (precision, recall, F1, shadow-FP rate, small-object recall, recall inside shadows).
* Production weights are never overwritten; a candidate is registered as a new version only after approval.

Blockers: human-verified labels for real CCTV frames (none exist beyond the generated exp_aug100 set) and a GPU or
long CPU training window.

## 6. Reproduce

    python -m experiments.shadow_validation.harness dump --run run1     # baseline detector output, 62 frames
    python -m experiments.shadow_validation.safety                       # genuine-litter safety set
    python -m experiments.shadow_validation.tune '{"light_pct": 0.2}'    # parameter sweep (dev data)
