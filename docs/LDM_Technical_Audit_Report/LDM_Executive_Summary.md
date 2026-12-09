# Yatrikart CCTV Litter Detection Model (LDM): Executive Summary

**Audit date:** 2026-10-24. **Basis:** read-only inspection of the LDM repository, its model files, database, documentation and handover evidence. Full details and evidence references are in `LDM_Complete_Technical_Report.md`.

## What it is
LDM is a local software system that watches CCTV footage of the shop entrance and pavement and flags litter: food wrappers, plastic packaging, paper, cups, bottles and similar items. For each piece of litter it finds, it records:
- a time-stamped alert,
- a photo of the scene and a close-up,
- the type of litter and the model's confidence.

An administrator reviews these in a web dashboard.

## Why it was built
Watching hours of footage to spot litter is slow and inconsistent. LDM's aim is to replace that with a short list of photo evidence. It is also designed not to raise alarms for:
- products on display,
- vehicles,
- people walking past.

## How it works, in plain terms
1. Footage arrives in one of three ways:
   - **upload** of an image or video,
   - **automatic pickup** of video exported from the CCTV recorder,
   - **live connection** to the recorder. The code exists but has not been connected yet.
2. About two frames per second are analysed by an AI object detector (YOLO11s) trained on frames from the store's own camera.
3. Only objects inside the marked pavement area count. Objects that move, appear only briefly, or are faint, tiny or oddly shaped are ignored.
4. An object seen in the same place in 3 of 5 analysed frames, with good average confidence, becomes one alert with photo evidence. Repeat sightings within 15 minutes update that alert instead of creating new ones.

## Where it stands

| | Status |
|---|---|
| Upload image/video → detect → alert → dashboard | **Working** (demonstrated; 18/18 application checks at handover) |
| AI model (v3, store camera) | **Present and integrity-verified**; real-world accuracy **not yet measured** |
| Automatic pickup of footage exported from KVMS Pro Lite | **Built**; tested with renamed store clips, not with a real KVMS export |
| Live CCTV connection (CP PLUS recorder) | **Built but never connected**; needs authorised access and details |
| Email/Telegram/webhook alerts | **Built but not proven** (no delivery evidence) |
| Login and user roles | **Built**; off by default; the latest security work is not yet committed |
| Overall | **Ready for a controlled demonstration, not for production or a pilot** (handover, 2026-10-12, still accurate) |

## Results so far: measured versus expected
**Measured:**
- A 60-second recorded clip was analysed in 30 seconds on the current laptop. It produced 6 litter detections, none checked by a person.
- A still image takes about a quarter of a second.
- A known false alarm: a shoe sole was reported as a "plastic piece".

**Not measured:**
- how accurate the system is on real pavement footage,
- how much review time it saves.

The model's published scores (precision 0.96, recall 0.99) come from a check on footage of the same scene it was trained on, so they overstate real-world performance.

## Main blockers
1. **No independent test.** No hand-labelled real footage exists to measure accuracy.
2. **Training data not labelled.** 215 new frames are collected; 0 are annotated.
3. **No authorised CCTV access.** The recorder's connection details, channel and network path are unconfirmed, and no real export file has been processed.
4. **Pavement area not set.** The camera view and pavement boundary (ROI) are not configured.
5. **Hardware.** A 2-core laptop with 8 GB RAM and no graphics card. Adequate for demonstration, slow for live multi-camera use, unsuitable for retraining.
6. **Security and housekeeping.** The newest security changes are uncommitted, login is off by default, and old evidence is never deleted.

## Recommended next steps, in order
1. Obtain authorised CCTV details and footage that clearly shows the target pavement, and mark the pavement area in the system.
2. Label a set of independent real footage and measure accuracy, including false alarms on a clean pavement.
3. Collect "look-alike" examples (shoes, bags, products, shadows) and retrain on a GPU machine.
4. Commit the security work, turn on login if more than one person will use it, and add an evidence-retention policy.
5. Prove one alert channel end to end. Then run the system on the live or exported feed for at least a week, with staff reviewing every alert.
