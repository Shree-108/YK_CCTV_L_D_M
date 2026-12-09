# Yatrikart CCTV Litter Detection Model (LDM): Complete Technical Report

| Item | Value |
|---|---|
| Report type | Evidence-based technical audit and documentation |
| Repository audited | `YK_CCTV_L_D_M` (local path `C:\SHREE\YATRIKART\PROJECTS\YK_CCTV_L_D_M_main\YK_CCTV_L_D_M`) |
| Audit date | 2026-10-24 |
| Git state at audit | Branch `security/step1-local-only`; HEAD `85e365c`; 30 modified tracked files and 9 untracked paths (uncommitted "API security Step 4") |
| Audit method | Read-only inspection of source code, configuration, model artefacts, dataset folders, SQLite database (opened read-only), documentation and handover evidence. Nothing was modified, retrained, run against cameras, or reconfigured. Tests were **not** executed during this audit. |
| Companion documents | `LDM_Executive_Summary.md`, `LDM_System_Architecture.md`, `LDM_Hardware_Software_Inventory.md`, `LDM_Testing_and_Validation_Plan.md`, `LDM_Installation_and_Deployment_Guide.md`, `LDM_Project_Status_and_Blockers.md` |

## How to read this report

All file paths below are relative to the repository root unless stated otherwise. Every implementation claim is marked with one of these labels:

| Label | Meaning |
|---|---|
| **VERIFIED IMPLEMENTED** | The code exists, and runtime evidence exists: test results, stored outputs, or database records. |
| **PARTIALLY IMPLEMENTED** | The code exists but is incomplete, or part of the intended behaviour is missing. |
| **CONFIGURED BUT UNVERIFIED** | The code and configuration exist, but there is no evidence it has worked in the real environment. |
| **PLANNED** | Described in documentation only. |
| **BLOCKED** | Cannot proceed until an external dependency is resolved. |
| **NOT FOUND** | No code, configuration or artefact supports it. |
| **UNKNOWN** | It cannot be established from the available evidence. |

Two distinctions are kept throughout:
- **Code exists** versus **it has been shown to work**.
- **Confidence threshold**, a cut-off value used at runtime, versus **accuracy**, a measured result on labelled data.

Secrets, credentials, camera URLs, IP addresses and device serial numbers are deliberately left out.

---

## Table of contents

1. Executive Summary
2. Problem Statement and Business Requirements
3. System Scope and Boundaries
4. End-to-End System Architecture
5. Hardware Inventory and Requirements
6. Software Inventory
7. AI Model and Computer Vision Methodology
8. Dataset Preparation and Annotation
9. Model Training and Evaluation
10. CCTV Integration
11. ROI, False Positives and Real-World Detection
12. Processing Pipeline and Algorithms
13. Backend, Database and File Storage
14. Administrator Dashboard and Alerts
15. Installation and Execution Guide
16. Testing and Validation
17. Security and Privacy
18. Performance and Reliability
19. Deployment and Operations
20. Current Project Status and Blockers
21. Risks and Limitations
22. Future Scope and Improvement Roadmap
23. Conclusion
- Appendices A–L

---

## 1. Executive Summary

### 1.1 What the project is
The Yatrikart CCTV Litter Detection Model (LDM) is a local web application for one shop. It looks at CCTV images and video of the shop entrance and the pavement in front of it, and flags litter such as food wrappers, plastic packaging, paper, cups and bottles.

It has two parts:
- **Backend:** a Python service (FastAPI) runs an object-detection neural network (YOLO11s) on each image or sampled video frame. It keeps only detections inside a configured pavement area (the ROI). Over several frames it confirms that an object is really lying there rather than passing through. It then records an alert with evidence snapshots.
- **Dashboard:** a web interface (Next.js) lets an administrator upload footage, view results, review alerts and manage cameras and models.

### 1.2 The business problem
Checking hours of CCTV footage by eye for litter is slow and inconsistent. The project aims to:
- turn footage into a short list of confirmed litter events,
- attach timestamps and photographic evidence to each event,
- avoid alerts for shop merchandise, vehicles and people walking past.

### 1.3 Current status (verified)

| Area | Status | Evidence |
|---|---|---|
| Image and uploaded-video detection with ROI, temporal confirmation, alerts and evidence snapshots | **VERIFIED IMPLEMENTED** | `backend/services/pipeline.py`; handover smoke checks 18/18 (`handover/evidence/uat_app/app_smoke_18_checks.txt`); DB holds 1,470 detections and 15 alerts |
| Active model `v3_store_cctv` (YOLO11s, 10 classes, 640 px) | **VERIFIED IMPLEMENTED** (as a checkpoint) | `models/litter_yolo/v3_store_cctv/best.pt`, SHA-256 `d1de9cb6…862bc6` (recomputed) |
| Real-world model accuracy | **UNKNOWN / not independently verified** | Only training-time validation metrics exist (P 0.96, R 0.99, mAP50 0.995), on a validation clip from the same scene as training (`handover/MODEL_EVALUATION_SUMMARY.md`) |
| Export-folder ingest of recorded footage (KVMS manual export) | **PARTIALLY IMPLEMENTED** | `ingest/export_folder.py` was tested with store-camera clips given synthetic names; never tested with a real KVMS Pro Lite export (`handover/CCTV_INTEGRATION_STATUS.md`) |
| Live RTSP connection to the CP PLUS NVR | **CONFIGURED BUT UNVERIFIED / BLOCKED** | Code exists (`backend/cameras/*`); never connected to the real NVR; 0 cameras configured |
| Notifications (email, webhook, Telegram) | **CONFIGURED BUT UNVERIFIED** | `backend/alerts/notifier.py`; no delivery evidence |
| Login, roles and security hardening | **PARTIALLY IMPLEMENTED** | Steps 1–3 committed. Step 4 (role permissions, CSP) is **uncommitted**. Login is off by default. |
| Dataset for further training (`ldm_v4_workspace`) | **BLOCKED** | 215 images, **0 annotations** (`dataset/ldm_v4_workspace/reports/gap_report.md`) |
| Overall readiness | "READY FOR CONTROLLED DEMONSTRATION", not ready for a pilot | `handover/README.md` line 3 (2026-10-12) |

### 1.4 Main outstanding blockers
1. **No independent model evaluation.** No labelled real-CCTV test set exists, so false-positive and false-negative rates in the field are unknown.
2. **No annotated data for the next training round:** 215 frames were collected and 0 labelled.
3. **No authorised live CCTV access.** RTSP, channel mapping and network reachability for the CP PLUS CP-UNR-104F1 NVR are unconfirmed, and no real KVMS export file has been processed.
4. **The pavement ROI is not configured.** There are 0 cameras in the database and no saved ROI.
5. **Security Step 4 is uncommitted.** Login is off by default.
6. **The hardware is CPU-only:** a 2-core laptop with no GPU. That limits throughput and makes retraining impractical locally.

### 1.5 Benefits: expected versus measured
- **Expected, not measured:** less manual footage review; consistent, time-stamped evidence for each litter event; fewer false alarms thanks to ROI and temporal confirmation.
- **Measured:**
  - A 60-second recorded clip was analysed in 30.4 s on the current laptop (120 frames at 2 fps). It produced 6 confirmed litter objects, none reviewed by a person.
  - Still-image inference takes 218–272 ms once warm.
  - No measurement exists of time saved, precision or recall in operation.

---

## 2. Problem Statement and Business Requirements

### 2.1 Why manual review is inefficient
- Litter is a small object, usually a few hundred pixels at 640×368 store-camera resolution (observed footage, `handover/evidence/phase9_export_ingest/results/*/summary.json`).
- It appears at unpredictable times.
- A person reviewing footage has to watch long periods of mostly empty pavement, often at low resolution and with changing light, and tell litter apart from shop products, shoes, bags and vehicles.
- Automating the first pass (detect → confirm → evidence) reduces review to examining a short list of snapshots.

### 2.2 How outdoor litter detection supports premises monitoring
- **Target area:** the pavement and outdoor area in front of or opposite the shop.
- **Region of interest (ROI):** a polygon drawn on the camera image that marks this target area. Only detections whose bottom-centre "footpoint" falls inside the polygon count (`backend/detection/filters.py`).
- **Exclude zones** can mask areas such as display shelves or parking spots.

### 2.3 Requirements found in the project

No signed requirements specification was found. The requirements below come from documentation and code. Items marked *(recommendation)* are proposed by this audit.

| ID | Requirement | Source / status |
|---|---|---|
| FR-1 | Detect litter in uploaded images | Implemented (`POST /api/detect/image`) |
| FR-2 | Detect litter in uploaded or recorded videos as a background job, with annotated output | Implemented (`POST /api/detect/video`) |
| FR-3 | Restrict detection to a target pavement area (ROI include/exclude polygons) | Implemented (`filters.py`, `PUT /api/roi/{camera_id}`) |
| FR-4 | Confirm litter over several frames and ignore moving objects | Implemented (`backend/tracking/tracker.py`) |
| FR-5 | Create an alert with snapshot evidence, severity and status workflow | Implemented (`backend/alerts/manager.py`) |
| FR-6 | Avoid duplicate alerts for the same object | Implemented (dedup window 900 s, `settings.py`) |
| FR-7 | Ingest exported NVR recordings automatically | Partially implemented (`ingest/export_folder.py`) |
| FR-8 | Connect to the live CCTV stream or take periodic screenshots | Code exists; unverified with real hardware |
| FR-9 | Notify the administrator (email/webhook/Telegram) | Code exists; unverified |
| FR-10 | Dashboard for alerts, history, analytics and settings | Implemented (`frontend/features/*`) |
| NFR-1 | Local-only operation (no LAN/internet exposure) | Implemented (`backend/api/local_only.py`, `deploy/start-ldm.ps1` refuses `-Lan`) |
| NFR-2 | Run on a CPU-only Windows laptop | Demonstrated (`handover/UAT_REPORT.md`) |
| NFR-3 | Accuracy target | *Proposed only:* `docs/LDM_FINETUNE_PLAN.md` gives acceptance criteria for a future v4. No target is agreed for the current system. |
| NFR-4 | Latency target | NOT FOUND. *(Recommendation: confirmed alert within 60 s of litter appearing, for live use.)* |
| NFR-5 | Evidence retention period | NOT FOUND. A proposal exists in `docs/LDM_MONITORING.md`, but nothing is implemented. |

### 2.4 Acceptance criteria *(recommendations: none are formally agreed)*
- On an **independent**, human-labelled set of real store/pavement footage (at least 8 sessions, day and dusk), confirmed-alert precision ≥ 0.80 and recall ≥ 0.70 for the litter classes. These figures are guidance, to be agreed with the business owner.
- Zero alerts on clean-pavement footage over 1 hour.
- Each alert has a snapshot, crop, timestamp, camera and model version.
- A 60-minute recording is processed in under 60 minutes on the deployment PC.
- The system restarts cleanly and keeps its configuration.

---

## 3. System Scope and Boundaries

### 3.1 Included
- Litter detection on still images, uploaded videos, live RTSP streams (unverified), scheduled snapshots (unverified with real hardware) and an export-folder watcher.
- ROI include/exclude zones, filtering, temporal confirmation, deduplication and severity.
- Alert lifecycle: new → acknowledged / resolved / false_positive, with notes and a timeline.
- Evidence snapshots (full frame and crop) and JSON metadata.
- Model registry, model activation, evaluation, test lab, dataset browsing, ground-truth editing and hard-example tracking.
- Local login with viewer/operator/admin roles (off by default; Step 4 uncommitted).

### 3.2 Excluded / not present
- **Customer footfall counting, customer tracking, payments, POS reconciliation and order prediction:** NOT FOUND in this repository. These belong to the separate CCTV Customer Footfall Analytics System and are out of scope.
- **Uniform compliance:** separate application (`YK_CCTV_U_D_M`). LDM's scheduler can run a `uniform` task only if such a model is configured (`backend/cameras/scheduler.py` `_model_check`); none is.
- **Invoice extraction:** removed in commit `265e98a`. Only sample files under `invoices/samples/` remain.
- **Face or person identification:** NOT FOUND.
- **Cloud storage (e.g. AWS S3):** NOT FOUND (no boto3 or cloud SDK in `backend/`).
- **Alert video clips:** NOT FOUND (only JPEG snapshots).

### 3.3 Supported inputs

| Input | Formats / limits | Evidence |
|---|---|---|
| Image upload | `.jpg .jpeg .png .bmp .webp`, ≤ 25 MB | `backend/api/deps.py` `IMAGE_EXTS`; `MAX_IMAGE_UPLOAD_MB` |
| Video upload | `.mp4 .avi .mov .mkv .m4v .webm`, ≤ 500 MB, ≤ 3600 s processed | `deps.py` `VIDEO_EXTS`; `MAX_VIDEO_UPLOAD_MB`; `video.max_video_seconds` |
| Export folder | Same video formats; `.dav` rejected | `ingest/export_folder.py` |
| Live stream | RTSP over TCP (OpenCV/FFmpeg), `env:VAR` sources, webcam index, file path | `backend/cameras/manager.py` |

### 3.4 Supported litter categories (active model v3)
`plastic_bag`, `plastic_packaging`, `food_wrapper`, `paper`, `cardboard`, `plastic_bottle`, `cup`, `newspaper`, `plastic_piece`, `other_litter`. Source: `models/litter_yolo/v3_store_cctv/class_names.json`.

Notes:
- **Not litter classes:** the model has no class for vehicles, tyres, people or shop products. Telling litter apart from those relies on ROI, filters and temporal logic (Chapter 11).
- **Missing class metadata:** `backend/core/class_metadata.json` has no entries for `cup`, `newspaper` or `plastic_piece`. Their priority and severity rules therefore never apply (verified by search).
- **Untested class:** `newspaper` had **zero** validation instances (v3 confusion matrix).

### 3.5 Operating environment
- One Windows 11 PC, with the backend on 127.0.0.1:8000 and the UI on 127.0.0.1:3010.
- A CP PLUS NVR (CP-UNR-104F1, 4-channel, as stated in `docs/CCTV_RECORDING_RETRIEVAL.md` line 3) with KVMS Pro Lite as the viewing and export software.

### 3.6 Administrator responsibilities
- Export footage from KVMS into the watched folder (manual).
- Configure the camera and ROI.
- Review alerts and mark them as false positives.
- Set `ADMIN_API_TOKEN`, or create users if login is enabled.
- Run backups (`deploy/backup-ldm.ps1`).

### 3.7 External dependencies
- Authorised CCTV access: credentials, RTSP or export procedure, channel mapping and network path.
- Footage that actually shows the target pavement with sufficient resolution and lighting.
- Labelled data for evaluation and retraining.
- A GPU for retraining (Colab or a GPU PC, per `handover/UAT_REPORT.md`).

---

## 4. End-to-End System Architecture

The diagrams are in Mermaid format; any Mermaid-capable Markdown viewer renders them. Arrow styles mean:
- `==>` working and evidenced
- `-->` code exists, unverified in the real environment
- `-.->` planned or not implemented

### 4.1 High-level architecture

```mermaid
flowchart LR
  subgraph Site["Shop premises"]
    CAM["CCTV camera(s)<br/>model NOT VERIFIED"] --> NVR["CP PLUS NVR CP-UNR-104F1<br/>(stated in docs)"]
    NVR --> KVMS["KVMS Pro Lite<br/>(manual export)"]
  end
  subgraph PC["LDM Windows PC (127.0.0.1 only)"]
    EXP["Export folder"] ==> ING["ingest/export_folder.py"]
    UP["Browser upload"] ==> API
    ING ==> API["FastAPI backend :8000"]
    API ==> PIPE["Detection pipeline<br/>ROI · YOLO11s v3 · filters · tracker"]
    PIPE ==> ALM["AlertManager<br/>dedup · severity · snapshots"]
    ALM ==> DB[("SQLite<br/>storage/litter_monitor.db")]
    ALM ==> FS[("Local disk<br/>storage/alerts, videos, captures")]
    API ==> UI["Next.js dashboard :3010"]
    ALM --> NOTE["Notifier<br/>email / webhook / Telegram"]
  end
  KVMS ==>|"manual copy (tested only with renamed store clips)"| EXP
  NVR -->|"RTSP (never connected)"| API
  NVR -.->|"ONVIF / SDK / playback API: NOT FOUND"| API
  NOTE -->|"unverified"| ADMIN["Administrator"]
  UI ==> ADMIN
```

### 4.2 Component diagram

```mermaid
flowchart TB
  subgraph Frontend["Frontend (app/, frontend/)"]
    AG["AuthGate / LoginScreen"] --> SH["AppShell + nav"]
    SH --> PAGES["Feature pages: dashboard, detect image/video,<br/>live-cctv, alerts, analytics, settings, lab pages"]
    PAGES --> CL["frontend/api/client.ts + endpoints.ts"]
    STORE["stores/app.tsx (SSE /api/stream)"]
  end
  subgraph Backend["Backend (backend/)"]
    MW["Middleware: LocalOnly → SecurityHeaders* → CORS"] --> R1["routes.py"]
    MW --> R2["routes_lab.py"]
    MW --> R3["routes_auth.py"]
    R1 & R2 --> AZ["authz.py* permissions"]
    R1 --> ST["services/state.py AppState"]
    ST --> PL["services/pipeline.py"]
    PL --> EN["detection/engine.py YoloEngine"]
    PL --> FL["detection/filters.py ROI + filters"]
    PL --> TR["tracking/tracker.py"]
    PL --> VZ["services/visualization.py"]
    PL --> AM["alerts/manager.py"]
    AM --> NT["alerts/notifier.py"]
    ST --> CM["cameras/manager.py (live workers)"]
    ST --> SC["cameras/scheduler.py"]
    SC --> GR["cameras/grabber.py (subprocess)"]
    CM --> CC["cameras/cctv.py (RTSP config/test)"]
    ST --> MR["services/model_registry.py"]
    ST --> EV["services/evaluation.py, datasets.py, experiments.py"]
    ST --> DBM["database/db.py (SQLite)"]
    R3 --> AU["auth/ (scrypt, sessions, auth.db)"]
  end
  CL -->|HTTP JSON + cookie| MW
  STORE -->|SSE| MW
```
\* = present on disk but **uncommitted** (Step 4).

### 4.3 Data-flow diagram

```mermaid
flowchart LR
  V["Video / image / RTSP frame"] --> D["Decode (OpenCV)"]
  D --> S["Sample (2 fps) + static-frame reuse"]
  S --> R["ROI crop window"]
  R --> Y["YOLO11s inference<br/>conf ≥ 0.30, IoU 0.50, imgsz 640<br/>(+ tiling if > 1280 px)"]
  Y --> F["Filters: class, size, aspect, ROI footpoint"]
  F --> T["Tracker: 3 of 5 frames, mean conf ≥ 0.60, stationary"]
  T --> A["Alert: dedup 900 s, severity"]
  A --> E["Evidence: alert_NNNNN.jpg, _crop.jpg, .json"]
  A --> DB[("alerts / confirmed_objects")]
  F --> DL[("detections table: every detection with status/reason")]
  T --> W["Annotated MP4 + detections.json / events.json / stats.json"]
```

### 4.4 Deployment diagram

```mermaid
flowchart TB
  subgraph Laptop["Windows 11 laptop (CPU only) — current demo host"]
    PS["deploy/start-ldm.ps1"] --> UV["uvicorn backend.main:app<br/>127.0.0.1:8000"]
    PS --> NX["next start -H 127.0.0.1 -p 3010<br/>(.next-demo build)"]
    UV --> SQ[("storage/litter_monitor.db<br/>storage/auth.db")]
    UV --> ST[("storage/ alerts, videos, captures, uploads")]
    UV --> MD["models/litter_yolo/v3_store_cctv/best.pt"]
    BR["Browser on same PC"] --> NX
    BR --> UV
  end
  NVRNET["CP PLUS NVR network<br/>(reachability UNKNOWN; may be cloud/P2P only)"] -. "RTSP 554 (unconfirmed)" .-> UV
```

### 4.5 Sequence: one sampled video frame

```mermaid
sequenceDiagram
  participant J as Video job (ThreadPool, 1 worker)
  participant P as StreamPipeline
  participant E as YoloEngine (lock)
  participant T as LitterTracker
  participant A as AlertManager
  participant N as Notifier thread
  J->>J: read frame idx (cv2), keep if idx % step == 0
  J->>J: plan_reuse (thumbnail diff < 2.0 and < 5 s) ?
  J->>E: detect_in_roi(frame crop)
  E-->>J: boxes (conf ≥ 0.30)
  J->>P: process(frame, detections)
  P->>P: apply_filters → weak / candidate / rejected(reason)
  P->>T: update(candidates, weak)
  T-->>P: events: confirmed / lost
  P->>A: on_confirmed(track)
  A->>A: find_duplicate (900 s, IoU ≥ 0.30 or centre ≤ 4 %)
  alt new object
    A->>A: insert alert, save snapshot + crop + json
    A->>N: dispatch (if severity ≥ NOTIFY_MIN_SEVERITY)
  else duplicate
    A->>A: occurrences += 1
  end
  P->>P: insert_detections (DB log)
  J->>J: write annotated frame to annotated.mp4
```

### 4.6 Which integrations work

| Link | Status | Evidence |
|---|---|---|
| Browser upload → API → pipeline → alerts → UI | **VERIFIED IMPLEMENTED** | Smoke checks 18/18; DB rows |
| Export folder → ingest → `/api/detect/video` | **PARTIALLY IMPLEMENTED** (tested with renamed store clips; not with a real KVMS export) | `handover/evidence/phase9_export_ingest/*` |
| NVR → RTSP → live worker | **CONFIGURED BUT UNVERIFIED / BLOCKED** | `docs/LIVE_CCTV_SETUP.md`; `TEST_CASES.md` C12 BLOCKED |
| Scheduler → grabber → detect | **CONFIGURED BUT UNVERIFIED** (tests skipped because the v1 model is missing) | `backend/cameras/scheduler.py` |
| Notifier → email/webhook/Telegram | **CONFIGURED BUT UNVERIFIED** | `backend/alerts/notifier.py` |
| ONVIF / vendor SDK / NVR playback search | **NOT FOUND** | `docs/CCTV_RECORDING_RETRIEVAL.md` §1 |

---

## 5. Hardware Inventory and Requirements

### 5.1 Verified hardware

| Item | Specification | Purpose | Evidence |
|---|---|---|---|
| Workstation (current demo/development PC) | Lenovo 82H8 laptop; Intel Core i3-1115G4, 2 cores / 4 threads; 7.8 GB RAM; Intel UHD integrated graphics, **no NVIDIA GPU**; Windows 11 Home 10.0.26300 64-bit; 475 GB SSD (325 GB free on 2026-10-24) | Runs backend, frontend, inference and storage | Queried from the OS during this audit. It matches the description in `handover/DEPLOYMENT_AND_ROLLBACK.md` §1 ("2-core/4-thread CPU, 7.8 GB RAM, no GPU"). |
| Observed store-camera footage | 640×368 at ≈ 19.97 fps | Input to the model | `handover/evidence/phase9_export_ingest/results/*/summary.json` |

### 5.2 Stated but not physically verified

| Item | Statement | Status | Evidence |
|---|---|---|---|
| NVR | CP PLUS CP-UNR-104F1, 4-channel | Stated in documentation; firmware UNKNOWN; not reached by the software | `docs/CCTV_RECORDING_RETRIEVAL.md` L3 |
| CCTV client | KVMS Pro Lite (viewing and manual export) | Stated by the user; export format UNKNOWN (no sample export) | same file, L11 |
| Cameras | Manufacturer, model, lens, rated resolution and fps | **NOT VERIFIED** | — |
| Channels in use, channel-to-view mapping | — | **UNKNOWN** (only synthetic `ch1/ch2` test folders exist) | `handover/TEST_CASES.md` A02 |
| Network path PC ↔ NVR | Possibly cloud/P2P only; RTSP port 554 assumed | **UNKNOWN** | retrieval doc §1, §4 Q5 |
| Training machine for v3 | A different PC (the run path in `args.yaml` is on another machine's D: drive); trained on CPU in 8,811.9 s | Hardware details UNKNOWN | `models/litter_yolo/v3_store_cctv/args.yaml`, `results.csv` |

### 5.3 Required hardware

The minimums are what is demonstrated to work. The recommendations are this audit's.

| Item | Demonstrated minimum | Recommended | Bottleneck / note |
|---|---|---|---|
| CPU | 2C/4T i3-1115G4 | 4–8 cores (i5/i7 or Ryzen 5/7) | Inference is serialised by a single engine lock (`engine.py`); every camera, job and upload shares one model |
| RAM | 7.8 GB (≈ 0.7 GB free during the demo) | 16 GB | Next.js, Python, torch and OpenCV together leave little headroom |
| GPU | None (CPU inference ≈ 180–270 ms/frame) | NVIDIA GPU with CUDA ≥ 4 GB VRAM for live multi-camera use or retraining | `half` precision and batching activate only on CUDA (`engine.py`, `pipeline.py`) |
| Storage | SSD, ≈ 325 GB free | SSD ≥ 256 GB, plus an external backup drive | No retention cleanup exists; storage grows without limit |
| Network | Not needed for upload/ingest | Wired LAN to the NVR (or approved VPN) for RTSP | Reachability unconfirmed |
| Display | Any | 1080p | — |

### 5.4 Optional hardware
- **GPU PC or a cloud GPU (e.g. Colab):** needed for the v4 fine-tune plan (`docs/LDM_FINETUNE_PLAN.md`; blocker B-06).
- **UPS** for the PC and NVR *(recommendation)*.
- **Better camera placement or lighting for the pavement** *(recommendation)*. The observed 640×368 sub-stream gives litter only a few pixels.

---

## 6. Software Inventory

### 6.1 Runtime and languages

| Software | Version | Purpose | Evidence |
|---|---|---|---|
| Python | 3.14.8 (global interpreter; no repo venv) | Backend, training, tools | `py --list`; `deploy/SETUP.md` L7 |
| Node.js | 24.21.0 (no `engines` pin) | Frontend build/runtime | `node --version`; `deploy/SETUP.md` L8 |
| TypeScript | 5.7.3 | Frontend | `package.json` |
| Windows PowerShell | 5.1 (Windows built-in) | Deploy scripts | `deploy/*.ps1` |

### 6.2 Python packages

`requirements.txt` gives lower bounds only. The installed versions below come from the global site-packages.

| Package | Spec | Installed | Used for | Evidence |
|---|---|---|---|---|
| ultralytics | ≥ 8.4, < 9 | 8.4.173 | YOLO training/inference | `backend/detection/engine.py`, `training/train.py` |
| torch | ≥ 2.2 | 2.14.1 (CPU build) | Neural-network runtime | via ultralytics |
| torchvision | not listed | 0.29.1 | Ultralytics dependency | — |
| opencv-python | ≥ 4.9 | 5.0.0.93 | Decode, encode, draw, RTSP | `pipeline.py`, `manager.py` |
| numpy | ≥ 1.26 | 2.5.3 | Arrays | throughout |
| scipy | ≥ 1.11 | 1.18.1 | Hungarian matching | `tracking/tracker.py` |
| fastapi | ≥ 0.115 | 0.142.2 (starlette 1.7.0) | REST API | `backend/main.py` |
| uvicorn[standard] | ≥ 0.30 | 0.54.0 | ASGI server | `deploy/start-ldm.ps1` |
| python-multipart | ≥ 0.0.9 | 0.0.32 | Uploads | `routes.py` |
| pydantic | ≥ 2.6, < 3 | 2.13.5 | Settings and validation | `backend/core/settings.py` |
| python-dotenv | ≥ 1.0 | 1.2.4 | `.env` loading and password storage | `config.py`, `cctv.py` |
| psutil | ≥ 5.9 | 7.2.2 | System health | `routes_lab.py` |
| pyyaml | ≥ 6.0 | 6.0.3 | Dataset YAML | `services/datasets.py` |
| pandas | ≥ 2.1 | 3.0.6 | Reports | `monitoring/` |
| matplotlib | ≥ 3.8 | 3.11.2 | Plots | training artefacts |
| httpx | ≥ 0.27 | 0.28.1 | Test client | `tests/` |
| pytest | ≥ 8.0 | 9.1.1 | Tests | `pytest.ini` |
| scikit-learn, joblib | ≥ 1.4 / ≥ 1.3 | 1.9.1 / not checked | Legacy classical engine only | `backend/legacy/` |

### 6.3 Frontend packages
- **Core:** Next.js 16.3.3 (exact pin), React ^19 (lock files disagree: 19.3.0 in `package-lock.json`, 19.2.4 in `pnpm-lock.yaml`), Tailwind CSS 4.3.3, lucide-react 1.46.0.
- **Charts:** custom (`frontend/components/ui/charts.tsx`).
- **Apparently unused scaffold dependencies:** `@vercel/analytics`, `shadcn`, `@base-ui/react`.

### 6.4 Data, storage and external services

| Component | Status | Evidence |
|---|---|---|
| SQLite (WAL) — `storage/litter_monitor.db`, `storage/auth.db` | **VERIFIED IMPLEMENTED** | `backend/database/db.py`, `backend/auth/store.py` |
| Local filesystem storage | **VERIFIED IMPLEMENTED** | `storage/*` |
| AWS S3 / cloud storage | **NOT FOUND** | no SDK in the code |
| SMTP / webhook / Telegram | **CONFIGURED BUT UNVERIFIED** | `backend/alerts/notifier.py` |
| KVMS Pro Lite | External; used manually to export | `docs/CCTV_RECORDING_RETRIEVAL.md` |
| CVAT / Label Studio / LabelImg | Supported formats for annotation import/export; no evidence they have been used yet | `training/annotation_io.py` |
| Git (branches incl. `security/step1-local-only`) | In use | `git log` |
| Docker / Windows service / Task Scheduler | **NOT FOUND** | `deploy/SETUP.md` |
| `vercel.json` (Vercel service declaration) | Leftover; conflicts with the local-only design | repo root |

---

## 7. AI Model and Computer Vision Methodology

### 7.1 Model in use
- **File:** `models/litter_yolo/v3_store_cctv/best.pt`, 19,158,106 bytes, git-tracked. SHA-256 `d1de9cb6ca7a8fe4348bd9a8c81bc3fdc5d0699965c263639b494486e2862bc6`, recomputed during this audit. It matches the backup in `models/backups/v3_store_cctv_20261012/SHA256SUMS` and `governance/model_change_log.csv`.
- **Family and architecture:** Ultralytics YOLO11s (small), a single-stage convolutional object detector. In one forward pass it predicts bounding boxes, class probabilities and confidence for every object.
- **Lineage:** `yolo11s.pt` (COCO-pretrained) → fine-tuned on a synthetic dataset to give **v1** `v1_litter_s1_synthetic` (13 classes) → fine-tuned on store CCTV frames to give **v3** `v3_store_cctv` (10 classes).
  - v3's `args.yaml` lists `model: models/litter_yolo/v1_litter_s1_synthetic/best.pt` and `freeze: 10` (the first 10 layers frozen).
- **Classes:** 10 (see §3.4).
- **Other model folders:**
  - `v2_yoloe_openvocab`: a zero-shot YOLOE-11L open-vocabulary model, never trained. Metadata only; weights absent.
  - `v1`: weights absent.
  - The registry only loads folders containing `best.pt` (`services/model_registry.py`), so **v3 is the only loadable model**.

### 7.2 How the model is selected at runtime
1. `backend/services/state.py` creates `ModelRegistry(db, models/litter_yolo)` and syncs folders that have `best.pt`.
2. `load_engine()` takes the DB row with `active = 1`. At audit time that was `v3_store_cctv`, the only row in the `models` table.
3. `YoloEngine(path)` calls `ultralytics.YOLO(weights)` (`backend/detection/engine.py`).
4. To switch models, call `POST /api/models/activate` (admin). This hot-swaps the engine and applies any `recommended_settings` from `model_meta.json`.

No configuration key names the weights file directly.

### 7.3 Inference parameters in force
The DB `settings` table is empty, so the defaults in `backend/core/settings.py` apply.

| Parameter | Value | Meaning |
|---|---|---|
| `confidence.weak_threshold` | 0.30 | Passed to YOLO as `conf`. Boxes below this are discarded. |
| `confidence.candidate_threshold` | 0.45 | A box at or above this counts as a "hit" for temporal confirmation |
| `confidence.confirmed_threshold` | 0.60 | Mean hit confidence needed to confirm (video). A still image needs a single box ≥ 0.60. |
| `inference.iou` | 0.50 | Non-maximum suppression IoU (training/validation used 0.7) |
| `inference.image_size` | 640 | Letterbox input size |
| `inference.max_det` | 300 | Maximum boxes per image |
| `inference.device` | auto | CUDA → MPS → CPU. On this PC: CPU. |
| `inference.half` | true | Applies only on CUDA |
| `inference.agnostic_nms` | false | Class-aware NMS |
| Tiling | auto, tile 1024, overlap 0.2, when the longest side > 1280 px, with the full frame also included | Improves small-object recall on large frames. Off for video by default. |
| Video sampling | `sample_fps` 2.0; `live_process_fps` 2.0 | Litter is static, so 2 analysed frames per second is enough |
| Static-frame reuse | thumbnail mean-abs-diff < 2.0 and < 5 s since the last inference | Skips inference on unchanged frames |
| Batch | 8 only on CUDA without tiling; otherwise 1 | `pipeline.py` |

**Important:** these thresholds are decision cut-offs, **not** accuracy measures.

### 7.4 Preprocessing
- There is no custom normalisation. Ultralytics letterboxes to 640 and scales to 0–1.
- When an ROI exists, the model runs on the padded bounding rectangle of the include zones, provided that covers ≤ 90 % of the frame. Boxes are then mapped back to full-frame coordinates (`pipeline.py` `roi_window`, `detect_in_roi`). This raises effective resolution on the pavement.

### 7.5 Post-processing (plain English, then technical)
- **Plain English:** the model suggests boxes. The software throws away anything too faint, too small, too large, oddly shaped or outside the pavement area. It then waits until the same object has been seen in the same place in at least 3 of the last 5 analysed frames, with good average confidence, and has not moved. Only then does it count as litter and raise one alert. If the same item is seen again later within 15 minutes, the existing alert's count goes up instead of a new alert being created.
- **Technical:**
  1. `apply_filters` tags each detection with a reason: low_confidence, class_not_allowed, class_blocked, too_small (< 36 px²), too_large (> 25 % of the frame), bad_aspect_ratio (> 12), or outside_roi (footpoint test with a 2 % margin).
  2. `LitterTracker` matches tracks to detections with Hungarian IoU matching: 0.30 for candidates, 0.50 for weak detections keeping a track alive. It smooths boxes with an EMA (α 0.6) and votes on the class.
  3. A track is confirmed when it has ≥ 3 hits in a 5-frame window, mean confidence ≥ 0.60, and its centre has moved ≤ 5 % of the frame diagonal.
  4. Unmatched tracks are dropped after 15 missed frames.
  5. `AlertManager` deduplicates on camera + job, a 900 s window, class group, and IoU ≥ 0.30 or centre distance ≤ 4 %.

### 7.6 Distractor suppression (vehicles, tyres, shop window)
`engine.py` can use an open-vocabulary `vocab.json` with 25 distractor prompts: car, motorcycle, person, shoe, tyre, shop window, poster and others. Litter boxes that sit inside a stronger distractor box are suppressed.
- **Status: PARTIALLY IMPLEMENTED / inactive.** Only `v2_yoloe_openvocab` has a `vocab.json`, and its weights are absent. The active v3 has no `vocab.json`, so this suppression does nothing today.

### 7.7 What the system cannot do
- **The model alone cannot tell whether an object was discarded.** It classifies appearance. Ownership and intent ("dropped" versus "set down briefly") are approximated only by stationarity and persistence over a few seconds.
- **A stationary product or shoe that looks like a litter class can be confirmed.** The UAT case M04 confirmed a shoe sole as `plastic_piece` (0.63), recorded as defect D-07.

---

## 8. Dataset Preparation and Annotation

### 8.1 Datasets referenced

| Dataset | Role | Images on disk | Stated contents | Evidence |
|---|---|---|---|---|
| `cctv_litter_dataset_v1` | Trained v1 | **None** (README and YAML only) | "150 positive CCTV-style images + 60 hard negatives", 13 classes, **synthetic** | `dataset/cctv_litter_dataset_v1/README.txt` |
| `cctv_real_v1_autolabel` | Auto-labelled by v2 YOLOE | **None** | "UNREVIEWED" pseudo-labels | its README |
| `cctv_store_v2` | **Trained v3** | **None** | Split by source clip: c3min + real clips → train; "realistic" clip → val; "clear" clip → test; street scenes; hard-negative crops; v1 synthetic remapped 13→10 classes in train/val. **No counts recorded anywhere.** | `training/build_store_dataset.py`; `docs/LDM_FINETUNE_PLAN.md` L19 ("images and labels are still missing") |
| `ldm_v4_workspace` | Next round (v4) | **215 images, 0 label files** (counted) | Sessions: `store_entrance_footfall` 88, `store_entrance_poc3min` 28, `street_aug100` 99. 116 real CCTV, 99 synthetic. All 215 unreviewed. 70 flagged with a burned-in overlay. | `dataset/ldm_v4_workspace/manifest.csv`, `reports/*` |
| `annotation_batches/real_priority1` | First CVAT batch | 46 images | 19 footfall + 27 poc3min; `obj.names` and `cvat_labels.json` | its README |

**Conflict:** the v1 model notes say "120 train / 20 val images", while the dataset README says 150 positives + 60 negatives. Neither can be checked, because the images are not on this PC.

### 8.2 Collection and preparation tools (implemented)
- `training/extract_frames.py`: samples one frame every 2 s, keeps a frame only if its dHash differs by ≥ 10 bits, and flags overlays.
- `training/import_images.py`: requires `--source-type` (real_cctv / synthetic / other_real), skips exact and near duplicates (dHash ≤ 4), and refuses the app's own outputs.
- `training/annotation_io.py`: CVAT YOLO 1.1, Label Studio and LabelImg import/export; refuses mismatched class lists.
- `training/build_ldm_dataset.py`: group-aware 70/15/15 split. Sessions are never split, near-duplicates are tied together, and synthetic or previously used footage is locked to train. **Never run** (no `dataset/cctv_ldm_v4`).
- `training/validate_ldm_dataset.py`: label/image/duplicate/leakage checks. The last report shows 0 errors, 0 warnings and 16 near-duplicate notices.
- `training/autolabel.py`, `training/propose.py`: pseudo-labels and proposals from v2. Both default to v2 weights that are missing.
- Annotation format is YOLO TXT (normalised `class cx cy w h`). Class definitions and box rules are in `docs/LDM_ANNOTATION_GUIDE.md`.

### 8.3 Augmentation
`training/train.py` `CCTV_AUG`: hsv_h 0.015, hsv_s 0.5, hsv_v 0.45, degrees 5, translate 0.1, scale 0.5, shear 1, perspective 0.0003, fliplr 0.5, flipud 0, mosaic 1, mixup 0.05, copy_paste 0, close_mosaic 10. v3's `args.yaml` matches these values exactly.

### 8.4 Data leakage and limitations
- **v3's validation clip comes from the same scene as training.** The README notes it was "used only to pick the epoch". Its validation metrics are therefore optimistic.
- **v3's test split was never evaluated.**
- **Probable overlap:** the `poc3min` workspace session is "probably the '3min' clip v3 was trained on" (workspace README). It must be locked to train in v4.
- **One camera, daytime only:** both real sessions are the same store-entrance camera. There is no night, rain or IR footage.
- **Gap report** (`reports/gap_report.md`): 0 usable images. Still needed: 300 real litter images, 200 hard negatives, 100 clean images, 50 boxes per class, and 8 independent sessions.
- **No synthetic-generation script** is in the repo. The synthetic sets were produced externally.

---

## 9. Model Training and Evaluation

### 9.1 Training pipeline (as implemented)
- **Script:** `training/train.py` calls `YOLO(model).train(...)`. Defaults: yolo11s.pt, imgsz 1280, 100 epochs, patience 25, auto batch, seed 0, deterministic, cos_lr, `CCTV_AUG`. Output goes to `storage/runs/<name>`, then the run is auto-registered via `ModelRegistry.register_run`.
- **v3 run (from `args.yaml`):**
  - parent model = v1 best.pt, data `dataset/cctv_store_v2/data.yaml`
  - 30 epochs (all 30 run), patience 10, batch 8, imgsz 640, device CPU
  - `optimizer: auto` (lr0 0.01 configured), freeze 10, seed 0, AMP on, close_mosaic 10
  - training time 8,811.9 s
- **Optimizer (inference, not recorded):** with `optimizer: auto`, Ultralytics probably chose AdamW at an automatic learning rate, ≈ 0.0007 peak in `results.csv`.
- **Command:** matching parameters suggest v3 was trained with `training/train.py --freeze 10`, but no log of the exact command exists.
- **Checkpoint and registration:** best.pt and last.pt are kept per run; `training/register_model.py` copies a run into `models/litter_yolo/<version>/` (immutable).
- **Reproducibility:** the v3 run folder (`storage/runs/v3_store_cctv`, on another machine) and the `cctv_store_v2` images are **not available**. v3 therefore **cannot be reproduced** from this repository.

### 9.2 Verified metrics

| Model | Split | P | R | mAP@0.5 | mAP@0.5:0.95 | Source |
|---|---|---|---|---|---|---|
| v3_store_cctv | Training-time **validation** (same scene as train), best epoch 22 | 0.9616 | 0.9944 | 0.995 | 0.8387 | `model_meta.json`; `results.csv` row 22 |
| v3_store_cctv | Validation, final epoch 30 | 0.9846 | 0.9858 | 0.995 | 0.8276 | `results.csv` |
| v1 (synthetic) | Synthetic validation, epoch 7 of 7 | 0.8882 | 0.8844 | 0.9838 | 0.7922 | v1 `model_meta.json` |

**v3 validation confusion matrix** (read from `confusion_matrix.png`, so the counts are approximate):
- 199 ground-truth boxes, no visible misses.
- 9 background false positives: food_wrapper 4, other_litter 3, cardboard 1, plastic_piece 1.
- `newspaper` had **0** validation instances.

These numbers **are not independent test performance**.

### 9.3 Independent and real-world evaluation
- **Test-set evaluation:** none. `storage/evaluations/` does not exist. Test cases M15, R2 and R3 are BLOCKED (`handover/TEST_CASES.md`).
- **Qualitative UAT** on 11 images (`handover/evidence/uat_model/model_uat_raw.json`), reviewed by eye with no ground truth:
  - Genuine store litter detected as `food_wrapper` 0.83–0.91 (M01, M02).
  - It survived darkening, blur, 1/3 resolution and heavy JPEG at 0.79–0.83 (M08–M11). These are synthetic degradations of M01, not new scenes.
  - **False positive:** M04, a shoe sole confirmed as `plastic_piece` 0.63. Open defect D-07.
  - Not tested: clean pavement (M13) and night/IR/rain (M14).
  - M06 and M07 used synthetic images that were probably seen in training.
- **Operational precision:** 1,470 detections and 15 alerts are stored, but **0 have been reviewed**, so precision cannot be computed (`storage/monitoring/20261012_232157/report.md`: "NOT ENOUGH REVIEWED EVIDENCE").
- **Conclusion: real-world detection performance has not been independently verified.**

### 9.4 Latency evidence

| Measurement | Value | Backed by raw data? |
|---|---|---|
| Still image, warm (CPU) | 218–272 ms; first call 2,729 ms | Yes (`model_uat_raw.json`) |
| 60 s clip, 120 analysed frames | 30.4 s total | Yes (phase9 `summary.json`) |
| Video job | mean inference 177.4 ms, 9.6 processing fps, 37.6 s wall | Yes (`storage/monitoring/.../report.md`) |
| "Median 132 ms / p90 171 ms" | — | **No raw data found** (`docs/LDM_FINETUNE_PLAN.md` L22) |

### 9.5 Planned training
`docs/LDM_FINETUNE_PLAN.md` describes a v4 fine-tune: SGD lr0 0.002, 60 epochs, freeze 10, with acceptance criteria. Status: **NOT APPROVED, NOT RUN, BLOCKED** on annotation.

---

## 10. CCTV Integration

### 10.1 Methods

| Method | Status | Evidence |
|---|---|---|
| Manual export from KVMS Pro Lite → watched folder → `ingest/export_folder.py` → `POST /api/detect/video` | **PARTIALLY IMPLEMENTED**. It waits for files to stabilise, de-duplicates by SHA-256 (ledger `storage/ingest/ingest.db`), takes the camera from the sub-folder and the start time from a filename regex, retries when the API is down, takes a lock file, and writes `summary.json` and CSVs. Windows-only (`msvcrt`). `.dav` rejected. **Tested only with store clips renamed to `ch1_20260925…mp4`**; the real KVMS file format and naming are UNKNOWN. | `ingest/export_folder.py`; `handover/evidence/phase9_export_ingest/` |
| Live RTSP (OpenCV/FFmpeg, TCP, open/read timeouts 5000 ms, buffer 1, reconnect backoff 1→30 s) | **CONFIGURED BUT UNVERIFIED** (never connected to the real NVR) | `backend/cameras/manager.py` |
| RTSP configuration and connection test: TCP check → raw-socket DESCRIBE with Basic/Digest → decode a frame in a subprocess | **CONFIGURED BUT UNVERIFIED** | `backend/cameras/cctv.py` `test_connection` |
| Scheduled screenshots (random 120–180 min, 3 attempts, 30 s hard timeout, recovery after restart) | **CONFIGURED BUT UNVERIFIED** (automated tests skipped) | `backend/cameras/scheduler.py`, `grabber.py` |
| ONVIF discovery / profiles | **NOT FOUND** | — |
| Vendor SDK / CGI / HTTP snapshot | **NOT FOUND** | — |
| NVR recording search / playback download | **NOT FOUND** (documented as not implemented) | `docs/CCTV_RECORDING_RETRIEVAL.md` §1 |

### 10.2 Authentication flow and secret handling
- **Lookup order:** credentials come from environment variables, per camera first (`CCTV_<ID>_USERNAME/PASSWORD`), then shared (`CCTV_USERNAME/PASSWORD`).
- **Password typed in the UI:** written to `.env` (`cctv.store_password`), never to the database.
- **RTSP URL:** built in memory only. Logs and responses are sanitised (`cctv.sanitize`, `mask_source`), and FFmpeg logging is silenced.
- **Default RTSP path:** `/cam/realmonitor?channel={channel}&subtype={subtype}` (0 = main, 1 = sub). The code marks it "CONFIRM per site".
- **Residual risk:** the generic camera `source` field accepts a URL with embedded credentials and stores it in the DB in plain text (masked on output only).
- **Local `.env`:** all `CCTV_*` values are empty. No CCTV integration is configured.

### 10.3 Documented contradictions
1. **Overstated isolation.** The README says every camera read runs in a separate process. In fact, only the scheduler and the connection test use the `grabber` subprocess; the continuous live worker reads in a thread inside the API process.
2. **`LM_START_CAMERAS=false` does not stop the scheduler loop** (`state.py`). A schedule saved as "running" would still contact the NVR.

### 10.4 Information required from the authorised CCTV administrator / CP PLUS
This list matches and extends `docs/CCTV_RECORDING_RETRIEVAL.md` §4.
1. Confirmed NVR model and firmware version.
2. Whether RTSP is enabled; port; the exact RTSP path format for this model; main or sub-stream resolution and fps.
3. Channel-to-camera mapping, and which channel shows the target pavement.
4. Network path from the LDM PC to the NVR (same LAN, VLAN, VPN), or confirmation that it is reachable only through CP PLUS cloud/P2P.
5. A dedicated **least-privilege, view-only** NVR account for LDM.
6. Whether ONVIF (Profile S/G/T) is supported and enabled.
7. A sample **real KVMS Pro Lite export** (file container, codec and naming) and the export procedure.
8. Retention period on the NVR, and the policy on exporting footage.

No access should be attempted without written authorisation.

---

## 11. ROI, False Positives and Real-World Detection

### 11.1 ROI selection
- **Model:** named polygons in normalised 0–1 coordinates (`ROIZone` in `filters.py`). Each zone has a type (sidewalk, road_edge, ground, parking, entrance, custom) and a mode (include or exclude). Exclude zones take precedence, and up to 20 zones are allowed.
- **Storage:** a registered camera's ROI is in `cameras.roi_json`; an ad-hoc upload ROI is in `settings` key `roi:<camera_id>`.
- **UI:** a polygon editor on the detection pages and the Cameras page.
- **Current state:** **no ROI is configured.** There are 0 cameras and no settings rows, so detections are accepted from the whole frame. The target pavement has **not** been defined.

### 11.2 Mitigations in place

| Problem | Mitigation | Status |
|---|---|---|
| Shop merchandise, bottles on display | Exclude zones over shelves and fridge; footpoint anchor | Implemented, **not configured** |
| Vehicles, tyres, motorcycles | ROI (pavement only); stationarity; distractor prompts | ROI not configured; distractor suppression inactive (§7.6); no vehicle class exists to block |
| People walking, carried bags | Stationarity (≤ 5 % centre shift) and 3-of-5 persistence | Implemented (`tracker.py`) |
| Duplicates across frames | One alert per track; 900 s dedup by IoU/centre/class group | Implemented |
| Persistent litter across scheduled snapshots | Dedup window ≥ 2 × max interval | Implemented |
| Tiny, noise and huge boxes | Area ≥ 36 px², ≤ 25 % of the frame, aspect ≤ 12 | Implemented |
| Low resolution | ROI-crop inference; tiling for frames > 1280 px | Implemented |
| Glare, shadows, rain, night/IR | None specific; hsv augmentation in training | Not addressed; **untested** (M14) |

### 11.3 Real-world limitations
- At 640×368, a wrapper on the far pavement is only a few pixels, close to the 36 px² filter floor.
- The camera angle and perspective make far objects smaller still. There is no perspective-aware size filter.
- A stationary shoe, a bag set down briefly, or a product placed on the pavement for a minute can be confirmed. Persistence over seconds does not establish that something was discarded.
- Sunlight changes and shadows can create recurrent detections. The static-frame reuse only skips inference; it does not suppress these.

### 11.4 Recommended additional methods *(recommendations)*
1. Draw and save the pavement ROI and the shelf/fridge exclude zones for the real camera view.
2. Collect **hard negatives** (shoes, bags, products, tyres, shadows, clean pavement) and include them in v4 training.
3. Require longer persistence for live footage, e.g. confirmation over 30–60 s instead of 3 sampled frames.
4. Add class metadata for `cup`, `newspaper` and `plastic_piece` so severity rules apply.
5. Feed operator "false_positive" marks back into hard examples. Today they are not linked.
6. Optionally re-enable distractor suppression with a supported model and vocabulary.

---

## 12. Processing Pipeline and Algorithms

### 12.1 Stages in execution order (uploaded video)

| # | Stage | Input → Output | Code | Errors / performance |
|---|---|---|---|---|
| 1 | Upload & validate | multipart file → `storage/uploads/<uuid>.<ext>` | `deps.save_upload` | 415 wrong extension, 413 too large, 400 empty or undecodable |
| 2 | Job creation | file → `jobs` row; single-worker executor | `state.submit_video` | Jobs run one at a time; jobs interrupted by a restart are marked failed |
| 3 | Decode | `cv2.VideoCapture` → frames, fps (fallback 25) | `pipeline.detect_video` | Capped at `max_video_seconds` 3600 (truncation is not shown in the UI: defect D-06/A17b) |
| 4 | Sample | every `round(fps/2)`-th frame | same | — |
| 5 | Static reuse | 96×54 grey thumbnail diff < 2.0 and < 5 s → reuse the last result | `plan_reuse` | Saves CPU on static scenes |
| 6 | ROI crop + inference | frame → boxes (conf ≥ 0.30) | `detect_in_roi` → `YoloEngine.detect` | Global engine lock; ≈ 180–270 ms per frame on CPU |
| 7 | Filtering | boxes → tagged detections | `filters.apply_filters` | — |
| 8 | Tracking & confirmation | detections → confirmed/lost events | `LitterTracker.update` | — |
| 9 | Alerting & evidence | confirmed track → alert, JPEG, crop, JSON | `AlertManager.on_confirmed` | Snapshot `OSError` is logged; the alert is kept |
| 10 | Logging | detections → `detections` table | `db.insert_detections` | Unbounded growth |
| 11 | Annotation | every frame → `annotated.mp4` (avc1/mp4v) | `visualization.annotate_litter` | Writing every frame costs time |
| 12 | Outputs | `detections.json`, `events.json`, `stats.json` | `detect_video` | Kept forever |
| 13 | Cleanup | delete the upload; `cap.release()` | finally blocks | — |

### 12.2 Pseudocode (from the implementation)

```text
detect_video(job):
  cap = open(video); fps = cap.fps or 25
  step = round(fps / sample_fps)               # sample_fps = 2
  tracker = LitterTracker(settings.tracking)
  writer = mp4 writer(annotated.mp4)
  for idx, frame in frames(cap, limit = max_video_seconds * fps):
      if idx % step == 0:
          if static(frame, last_inferred) and age < 5 s: dets = last_dets
          else: dets = engine.detect(roi_crop(frame)) mapped to full frame   # conf >= 0.30
          dets = apply_filters(dets, roi, size/aspect/class rules)
          events = tracker.update(candidates = conf >= 0.45, weak = 0.30..0.45)
          for e in events where e.type == "confirmed":     # >=3 of 5 hits, mean >= 0.60, stationary
              alert_manager.on_confirmed(e)                # dedup 900 s, severity, snapshots, notify
          db.insert_detections(dets)
          last_dets = confirmed boxes
      writer.write(annotate(frame, last_dets))
      every 25 frames: update job progress
  write detections.json, events.json, stats.json; job.done; delete upload
```

### 12.3 Long-running and resource considerations
- Processing is serialised: one video/evaluation job at a time, and one model lock shared by live cameras and uploads.
- There is **no job cancellation API** and no per-job timeout beyond the 3600 s cap.
- A restart marks running jobs as failed; they are not resumed.
- Live workers keep only the latest frame in memory (a queue of size 1).
- The notifier queue is in memory (max 500) and is lost on restart.

---

## 13. Backend, Database and File Storage

### 13.1 API
There are about 70 routes; Appendix F lists them in full. The main groups:
- **Detection:** `/api/detect/image`, `/api/detect/video`, `/api/jobs*`
- **Alerts:** `/api/alerts*` (list, detail, PATCH status/notes, snapshot, timeline)
- **Cameras and CCTV:** `/api/cameras*`, `/api/cctv/*`, `/api/schedule/*`, `/api/captures*`
- **Configuration:** `/api/roi/{camera_id}`, `/api/settings`, `/api/models*`
- **Lab:** `/api/datasets*`, `/api/experiments*`, `/api/evaluations*`, `/api/testlab/*`, `/api/hard-examples*`
- **Observability:** `/api/health`, `/api/system/health`, `/api/stream` (SSE), `/api/search`, `/api/export/*.csv`
- **Auth:** `/api/auth/{login,logout,activity,me}`

**Access control:**
- **Every route** is loopback-only (`LocalOnlyMiddleware` returns 403 to non-local clients).
- **Committed (HEAD):** admin routes need `ADMIN_API_TOKEN`; other routes are open on the PC.
- **Uncommitted Step 4:** adds per-route PUBLIC/VIEWER/OPERATOR/ADMIN permissions.

### 13.2 Detection-event schema (alerts table)
`id, ts, camera_id, class, confidence, track_id, session_id, bbox, location, snapshot_path, crop_path, video_time_sec, severity, status (new|acknowledged|resolved|false_positive), occurrences, last_seen_ts, job_id, model_version, source_type, notified, notes, updated_at`.

The full schema of all 11 tables is in Appendix G.

### 13.3 Database
- **Engine and location:** SQLite (WAL, `synchronous=NORMAL`) at `storage/litter_monitor.db`. Auth is a separate DB at `storage/auth.db` (scrypt hashes, hashed session IDs).
- **Integrity:** there are no foreign-key constraints in the main DB; relationships are logical only.
- **Unmaintained columns:** `alerts.notified`, `confirmed_objects.state` and `confirmed_objects.last_seen_ts` are never updated.
- **Contents at audit:**

| Table | Rows |
|---|---|
| detections | 1,470 |
| alerts | 15 |
| confirmed_objects | 15 |
| jobs | 1 |
| cameras | 0 |
| settings | 0 |
| models | 1 |

### 13.4 File storage (local only)

| Path | Contents | Retention |
|---|---|---|
| `storage/uploads/` | Temporary uploads | Deleted after processing |
| `storage/videos/<job_id>/` | annotated.mp4, detections/events/stats JSON | Forever |
| `storage/alerts/<YYYY-MM-DD>/<camera>/` | alert_NNNNN.jpg, _crop.jpg, .json | Forever |
| `storage/captures/<cam>/<id>/` | original.jpg, annotated.jpg, result.json | Forever |
| `storage/evaluations/`, `storage/exports/`, `storage/monitoring/` | Reports | Forever |
| `storage/hard_examples/` | Created, never written | — |

There is **no retention or deletion policy implemented**. A proposal exists in `docs/LDM_MONITORING.md`. Deleting a camera leaves its alerts and files in place.

### 13.5 Cloud storage
**NOT FOUND.** No AWS S3 bucket, object keys or upload logic exist in the code or configuration.

### 13.6 Logging and errors
- Python `logging` (INFO) goes to stdout and is redirected to `deploy/logs/backend*.log` by the start script. Operational events also go to the `system_events` table.
- Errors are returned as `HTTPException`. Validation errors are reshaped so passwords are not echoed. Camera and scheduler errors are isolated with backoff.

---

## 14. Administrator Dashboard and Alerts

### 14.1 Pages
All pages call the real API; no mock data was found.

| Page | Function | Status |
|---|---|---|
| `/` Dashboard | KPIs and recent litter | Working |
| `/detect/image`, `/detect/video` | Upload, draw ROI, analyse, annotated output, downloads | Working (operator role when login is on) |
| `/live-cctv` | CP PLUS RTSP form, Test, Save/Connect/Stop, MJPEG stream, scheduled screenshots | Code working; **no real NVR connected** |
| `/alerts` | List, filters, detail with snapshot overlay, status/notes, timeline, CSV export | Working (`ExportCsvButton` uncommitted) |
| `/analytics` | Trends and distributions (hours shown in UTC) | Working |
| `/settings` | Detection, alert, appearance and security (admin token) settings | Working. It states "automatic retention cleanup not implemented". |
| Hidden pages, reached via Ctrl+K: `/history`, `/cameras`, `/live`, `/test-lab`, `/model-lab`, `/models`, `/experiments`, `/evaluation`, `/datasets`, `/ground-truth`, `/hard-examples`, `/reports`, `/system` | Research and administration tools | Working code. Duplicates: `/live` vs `/live-cctv`, `/models` vs `/model-lab`, `/upload` vs `/detect/*`. |

### 14.2 Features against the brief

| Feature | Status |
|---|---|
| Recorded-video view with bounding boxes and confidence | Implemented (annotated MP4) |
| Live view | Code exists (MJPEG); unverified with real cameras |
| Event list, search, filters | Implemented |
| Evidence snapshots | Implemented (full frame + crop) |
| Camera selection | Implemented (0 cameras configured) |
| Timestamps | Implemented. Analytics hours are UTC; the site is IST, so check the display timezone. |
| Summaries / CSV export | Implemented |
| Alert configuration | Implemented (`notify_json` per camera; `NOTIFY_MIN_SEVERITY`) |
| Notification delivery | Code for email (with crop attached), webhook and Telegram. **No delivery evidence. No retry or persistence.** |
| Login and roles | Login + roles exist (Step 2–3 committed; Step 4 role enforcement uncommitted). **Off by default.** |
| Real-time UI updates | SSE `/api/stream` polls the DB every 2 s |

---

## 15. Installation and Execution Guide

The full steps are in `LDM_Installation_and_Deployment_Guide.md`. In summary:
1. Install Windows 10/11, Python 3.10+ (3.14.8 in use) and Node 20.9+ (24.21.0 in use).
2. In the repo, run:
   ```bash
   py -m pip install -r requirements.txt
   ```
   ```bash
   npm install
   ```
3. Copy `.env.example` to `.env` and set `ADMIN_API_TOKEN`. Keep `LM_START_CAMERAS=false` until CCTV access is authorised.
4. Verify the model:
   ```bash
   certutil -hashfile models\litter_yolo\v3_store_cctv\best.pt SHA256
   ```
   The result should be `d1de9cb6…862bc6`.
5. Start with `deploy\start-ldm.cmd`, giving API http://127.0.0.1:8000 and UI http://127.0.0.1:3010. Stop with `deploy\stop-ldm.cmd`.
6. For development, run:
   ```bash
   py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   ```bash
   npm run dev
   ```
   `npm run dev` serves the UI on port 3000.
7. Smoke test: upload a sample image on **Detect → Image**, then check `/api/health`, the alert list and `storage/alerts/`.
8. Tests:
   ```bash
   py -m pytest
   ```
   38 tests are skipped until the v1 model and fixtures exist, or until the fixtures are pointed at v3.

**Unresolved values:** NVR address, channel, credentials and export folder path. These must come from the authorised CCTV administrator.

---

## 16. Testing and Validation

The full matrix is in `LDM_Testing_and_Validation_Plan.md`. Key evidence:

| Evidence | Result | Notes |
|---|---|---|
| Latest automated run reported | 188 passed, 0 failed, 38 skipped; 11 frontend tests passed | `docs/security/STEP4_REPORT.md` (uncommitted work). **Not re-run during this audit.** |
| Handover UAT (2026-10-12) | App smoke checks 18/18; extra checks 4/5 (A17b failed: truncation not visible) | `handover/evidence/uat_app/*` |
| Model UAT | 12 PASS / 1 FAIL (M04) / 1 BLOCKED / 2 NOT TESTED | `handover/UAT_REPORT.md` |
| Export ingest | Dry run, run1–3 and restart recovery behaved as designed | `handover/evidence/phase9_export_ingest/*` |
| Skipped tests | 38 model-dependent tests are always skipped because `tests/conftest.py` requires missing v1 weights | So the **v3 model, scheduler and capture-fault paths are not exercised automatically** |
| Earlier counts in older docs | 43/38, 48/38, "38 tests" (README) | Different dates; STEP4 is the latest |

No test is marked passed in this report without evidence.

---

## 17. Security and Privacy

| Area | Finding | Status |
|---|---|---|
| Network exposure | Backend and UI bound to 127.0.0.1; `LocalOnlyMiddleware` rejects non-loopback clients; `-Lan` refused | **VERIFIED IMPLEMENTED** (committed, Step 1) |
| API docs | Off unless `LM_ENABLE_API_DOCS=true` | Implemented |
| Authentication | scrypt (N = 2^15) passwords; hashed session IDs; HttpOnly SameSite=Strict cookie; 30 min idle / 12 h absolute expiry; lockout after 5 failures for 15 min | Implemented (Steps 2–3 committed) but **off by default** (`LM_AUTH_MODE` unset) |
| Authorisation | Per-route roles; Origin checks on cookie writes; redaction for non-admins | **Uncommitted** (Step 4) |
| Admin token | `ADMIN_API_TOKEN` compared in constant time; kept in browser sessionStorage when login is off | Implemented |
| Security headers / CSP | API CSP `default-src 'none'`; UI nonce-based CSP via `proxy.ts` | **Uncommitted**. `app/layout.tsx` (also uncommitted) depends on `proxy.ts`. |
| Upload validation | Extension allowlist, streamed size cap, decode check; random filenames | Implemented; **no MIME or magic-byte check** |
| Path traversal | `resolve()` + containment checks for snapshots and captures; fixed job file map; camera ID regex | Implemented |
| Secrets | `.env` is git-ignored; CCTV passwords stored in `.env` (plaintext on disk) | Acceptable locally; recommend OS-level protection |
| Credential leakage | Camera URLs masked; FFmpeg logs silenced; grabber reports only the exception type | Implemented. Residual risk: the generic camera `source` field can store a credentialed URL in the DB. |
| Sensitive identifier in docs | A device serial-like identifier appears as an example in a tracked doc (`docs/LIVE_CCTV_SETUP.md`) | **Recommend removal** (value not reproduced here) |
| Rate limiting | Only on login | Not implemented (Step 5 not started) |
| HTTPS | None (local HTTP) | Acceptable only while local-only |
| Dependency vulnerabilities | No pins or lock file for Python; very new releases (numpy 2.5, OpenCV 5.0, Python 3.14) | No vulnerability scan evidence. *Recommend* `pip-audit` and `npm audit`. |
| Data retention | None implemented; CCTV evidence kept indefinitely | Risk. Define a policy. |
| Backup | `deploy/backup-ldm.ps1` (DB online backup, alerts, captures, models; SHA256SUMS) | Implemented; **does not back up `storage/auth.db`** |
| Audit trail | `system_events`, alert notes/timeline, `governance/model_change_log.csv` (no approver recorded for v3) | Partial |
| Privacy | CCTV frames of the public pavement and of people are stored as evidence; no face recognition | Recommend signage, an access policy, a retention limit and restricted folder permissions |

---

## 18. Performance and Reliability

| Metric | Measured | Evidence / method |
|---|---|---|
| Inference latency (CPU, still image) | 218–272 ms warm; 2.7 s first call | `model_uat_raw.json` |
| Video processing | 60 s clip in 30.4 s (≈ 2× real time at 2 fps); job mean 177 ms inference, 9.6 fps | phase9 `summary.json`; monitoring report |
| End-to-end live event latency | **Not measured** (no live camera). Estimated: ≥ 1.5 s of footage (3 samples at 2 fps) plus inference, notifier queue and network. | — |
| CPU/GPU utilisation, memory | Not systematically measured. RAM headroom ≈ 0.7 GB during the demo. | `/api/system/health` exposes CPU/memory/disk |
| Storage growth | Not measured; unbounded | `du storage/` periodically *(recommendation)* |
| Reconnection | Backoff 1–30 s implemented; not tested with a real NVR | `manager.py` |
| Long-running stability | Not measured | 24 h soak test recommended |

**Recommended optimisations** *(recommendations)*:
- Keep 2 fps sampling and ROI cropping.
- Analyse the NVR sub-stream for live use and grab a main-stream frame only for evidence.
- Avoid writing every annotated frame when only alerts are needed.
- Use a GPU PC for multi-camera live use.
- Add retention cleanup.
- Measure with `/api/system/health` and the monitoring tool over a 24 h run.

---

## 19. Deployment and Operations
- **Current model:** a single Windows laptop, launched manually with `deploy/start-ldm.cmd`, local-only. There is no Windows service, Docker or Task Scheduler entry. A reboot requires a manual start.
- **Configuration:** `.env` holds secrets and paths; DB `settings` holds runtime tuning; `model_meta.json` holds model metadata; `governance/model_change_log.csv` holds model changes.
- **Model updates:** train → `training/register_model.py` (immutable version folder) → `POST /api/models/activate`. Roll back by activating the previous version. Backups are under `models/backups/`.
- **Monitoring:** `monitoring/ldm_monitor.py` writes a read-only weekly report. There is no live health alerting.
- **Backup and recovery:** `deploy/backup-ldm.ps1`. Add `storage/auth.db`, and store copies off the PC *(recommendation)*.
- **UAT:** completed for a controlled demonstration only.
- **Production readiness: NOT production-ready.** Evidence: no independent accuracy, no live CCTV, no ROI, login off, Step 4 uncommitted, no retention, CPU-only.
- **Handover:** the `handover/` package exists (2026-10-12) but predates security Steps 2–4. Update it alongside the README.

---

## 20. Current Project Status and Blockers

The full table is in `LDM_Project_Status_and_Blockers.md`. Summary:

| Module | Status | Blocker / next action |
|---|---|---|
| Detection pipeline (image/video) | VERIFIED IMPLEMENTED | — |
| Active model v3 | Checkpoint verified; accuracy UNKNOWN | Build an independent labelled test set |
| Dataset v4 | BLOCKED | Annotate 215 frames + collect hard negatives |
| CCTV export ingest | PARTIALLY IMPLEMENTED | Obtain a real KVMS export sample |
| Live RTSP / scheduler | CONFIGURED BUT UNVERIFIED / BLOCKED | Authorised NVR access and details |
| ROI for the target pavement | NOT CONFIGURED | Need footage that shows the pavement; draw the ROI |
| Notifications | CONFIGURED BUT UNVERIFIED | Configure a channel; test delivery |
| Security Step 4 | Uncommitted | Review and commit; decide on enabling login |
| Retention / cleanup | NOT FOUND | Implement the policy |
| Deployment hardening | PARTIAL | Auto-start, backups, auth.db |

---

## 21. Risks and Limitations

| # | Risk | Severity | Impact | Mitigation |
|---|---|---|---|---|
| 1 | Real-world accuracy unknown; validation set comes from the training scene | High | False alerts or missed litter in operation | Independent labelled test set; review alerts; v4 training |
| 2 | False positives on shoes, bags, products (D-07) | High | Loss of trust in alerts | Hard negatives, exclude zones, longer persistence |
| 3 | No authorised live CCTV path | High | System limited to manual exports | Engage the CCTV administrator/vendor (§10.4) |
| 4 | Training data and run artefacts missing; v3 not reproducible | Medium | Cannot audit or rebuild the model | Archive datasets and runs with checksums |
| 5 | CPU-only, 8 GB laptop | Medium | Slow processing; no retraining; memory pressure | GPU PC or cloud training; 16 GB RAM |
| 6 | Security Step 4 uncommitted; login off | Medium | Work could be lost; open access on the PC | Commit after review; enable login for multi-user |
| 7 | No retention; unbounded storage of CCTV evidence | Medium | Disk exhaustion; privacy exposure | Retention job and policy |
| 8 | Notifications unverified, no retry | Medium | Missed alerts | Persistent queue; delivery test |
| 9 | 38 model tests always skipped | Medium | Regressions in v3 / scheduler paths undetected | Point fixtures at v3 or bundle a test model |
| 10 | Unpinned dependencies on very new versions | Medium | Breakage on reinstall | Pin versions / lock file; test on Python 3.11/3.12 |
| 11 | Stale docs (README says v1, no login, 38 tests) | Low | Confusion at handover | Update the docs |
| 12 | Missing class metadata for 3 classes | Low | Severity mis-ranked | Add entries |
| 13 | Scheduler ignores `LM_START_CAMERAS=false` | Low | Unexpected NVR contact | Gate the scheduler |
| 14 | Serial-like identifier in a tracked doc | Low | Device information exposure | Remove from the doc |

---

## 22. Future Scope and Improvement Roadmap

All items below are recommendations.

### Immediate (0–2 weeks)
1. Review and commit security Step 4; update README, handover and STEP3 status.
2. Obtain authorised CCTV details and a real KVMS export; confirm the camera view of the pavement.
3. Define and save the pavement ROI and exclude zones.
4. Annotate the 46-image priority batch, then the remaining 215 images; build a held-out test set from independent sessions.
5. Fix test fixtures to use v3; add class metadata for cup, newspaper and plastic_piece.

### Short term (2–6 weeks)
6. Evaluate v3 on the independent test set (precision, recall, mAP, per class, false-positive rate on clean pavement).
7. Collect hard negatives (shoes, bags, products, tyres, shadows) and night footage.
8. Train v4 on a GPU following `docs/LDM_FINETUNE_PLAN.md`; compare against v3; register with an approver.
9. Implement retention cleanup and back up `auth.db`.
10. Verify one notification channel end to end; add a persistent retry.

### Medium term (1–3 months)
11. Live RTSP or scheduled snapshots on the authorised channel; 24 h soak test.
12. Feed false-positive marks into hard examples; review workflow metrics in monitoring.
13. Auto-start as a Windows service; health alerting.
14. Pin dependencies; add `pip-audit`/`npm audit` to the routine.

### Long term
15. Multi-camera deployment on a GPU-equipped on-premises server.
16. Event-level evaluation (litter appearance → alert latency); perspective-aware size filtering.
17. Optional secure remote access (VPN + HTTPS + login) if multi-user use is required.

---

## 23. Conclusion
LDM is a well-structured, locally deployed litter detection system.
- **Detection logic:** a YOLO11s detector fine-tuned for one store camera, wrapped in a careful pipeline. ROI cropping, multi-stage confidence filtering, temporal and stationarity confirmation, and alert deduplication reduce noise far more than a raw detector would.
- **Dashboard:** comprehensive, with alert review, analytics and model and dataset tooling.
- **Engineering hygiene:** security hardening and model checksums show good practice.

The system's **maturity is a controlled demonstration, not a production deployment**. Its headline metrics are optimistic same-scene validation scores. Real-world accuracy has not been measured, a known false positive (shoe → plastic_piece) is open, and the next training dataset is collected but unlabelled. There is no authorised live CCTV connection or configured pavement ROI, and the security work is partly uncommitted. Hardware is a CPU-only laptop.

The most valuable next steps are, in order:
1. Obtain authorised CCTV access and footage that shows the target pavement.
2. Label an independent test set and measure real performance.
3. Retrain with hard negatives on a GPU.
4. Finalise security, retention and operations.

---

## Appendices

### A. Repository structure

| Path | Purpose |
|---|---|
| `app/` | Next.js routes (thin wrappers), `layout.tsx` |
| `frontend/` | UI: api clients, feature pages, shell, components, stores, lib, tests (untracked) |
| `backend/` | FastAPI: `api/`, `auth/`, `alerts/`, `cameras/`, `core/`, `database/`, `detection/`, `services/`, `tracking/`, `legacy/` (obsolete) |
| `training/` | Dataset tools, training, registration |
| `ingest/` | `export_folder.py` NVR export watcher |
| `monitoring/` | `ldm_monitor.py` read-only report |
| `governance/` | Model change log |
| `models/` | `litter_yolo/v1` (no weights), `v2` (metadata only), `v3_store_cctv` (active), `backups/` |
| `dataset/` | Dataset YAMLs/READMEs; `ldm_v4_workspace` (215 images) |
| `storage/` | Runtime data (git-ignored): DBs, alerts, videos, captures, monitoring |
| `deploy/` | Start/stop/backup scripts, setup and troubleshooting docs |
| `handover/` | 2026-10-12 UAT package and evidence |
| `docs/` | CCTV, dataset, annotation, fine-tune, monitoring guides; `security/` step reports |
| `tests/` | pytest suites (176 test functions) |
| `invoices/` | Leftover samples from the removed invoice feature |
| `public/` | Icons, Yatrikart brand logos |
| Root files | `requirements.txt`, `package.json`, `next.config.mjs`, `proxy.ts` (untracked), `vercel.json` (leftover), notebook prototype |

### B. Hardware inventory
See §5 and `LDM_Hardware_Software_Inventory.md`.

### C. Software and dependency inventory
See §6 and `LDM_Hardware_Software_Inventory.md`.

### D. Model configuration

| Key | v3_store_cctv |
|---|---|
| Weights | `models/litter_yolo/v3_store_cctv/best.pt` (19.16 MB) |
| SHA-256 | `d1de9cb6ca7a8fe4348bd9a8c81bc3fdc5d0699965c263639b494486e2862bc6` |
| Base | v1 best.pt (YOLO11s lineage) |
| Classes (10) | plastic_bag, plastic_packaging, food_wrapper, paper, cardboard, plastic_bottle, cup, newspaper, plastic_piece, other_litter |
| Train imgsz / epochs / batch / device | 640 / 30 / 8 / CPU |
| Optimizer | auto (lr0 0.01 configured) |
| Freeze | 10 layers |
| Trained at | 2026-09-30 09:06 IST |
| Runtime conf tiers | 0.30 / 0.45 / 0.60 |
| Runtime IoU / imgsz | 0.50 / 640 |

### E. Dataset statistics

| Dataset | Count | Source |
|---|---|---|
| ldm_v4_workspace images | 215 (116 real CCTV, 99 synthetic) | counted, manifest.csv |
| ldm_v4_workspace labels | 0 | counted |
| real_priority1 batch | 46 | counted |
| cctv_store_v2 (v3 training) | UNKNOWN (not on disk) | — |
| cctv_litter_dataset_v1 | stated 150 + 60 negatives (conflicts with "120/20") | READMEs |
| v3 validation boxes | 199 (approx., from confusion matrix) | confusion_matrix.png |

### F. API inventory

| Method | Path | Permission (Step 4, uncommitted) |
|---|---|---|
| GET | /api/health | public (tiered detail) |
| GET | /api/classes, /api/summary, /api/events | viewer |
| GET/POST/PUT/DELETE | /api/cameras[/{id}] | viewer (GET) / admin |
| GET | /api/cameras/{id}/frame.jpg, /stream, /live | viewer |
| POST | /api/cameras/{id}/restart | admin |
| GET | /api/cctv/defaults | admin if login |
| POST/PUT | /api/cctv/test, /api/cctv/{id}, /connect, /stop | admin |
| GET/PUT/POST | /api/schedule/{id}[/{action}] | viewer / admin |
| GET | /api/captures, /api/captures/{id}/image | viewer |
| GET/PUT | /api/roi/{camera_id} | viewer / operator (admin for registered cameras) |
| GET | /api/detections | viewer |
| POST | /api/detect/image, /api/detect/video | operator |
| GET | /api/jobs, /api/jobs/{id}, /api/jobs/{id}/files/{kind} | viewer |
| GET/PATCH | /api/alerts, /api/alerts/{id}, /snapshot, /timeline | viewer / operator |
| GET | /api/analytics, /api/search, /api/stream (SSE) | viewer |
| GET | /api/export/{alerts or detections}.csv | admin if login |
| GET/POST | /api/models, /api/models/activate, /api/models/register | viewer / admin |
| GET/PUT | /api/settings | viewer / admin |
| GET | /api/system/health | admin if login |
| GET | /api/auth/check | admin |
| GET/PUT/POST | /api/datasets/* | viewer / admin |
| GET | /api/experiments/* | viewer |
| POST/GET | /api/evaluations[/{id}] | admin if login / viewer |
| POST | /api/testlab/run, /upload, /reviews | operator |
| GET/PATCH | /api/hard-examples[/{id}] | viewer / operator |
| POST/GET | /api/auth/login, /logout, /activity, /me | public (404 when login is off) |

### G. Database schema (`storage/litter_monitor.db`)

| Table | Columns |
|---|---|
| cameras | id PK, name, source, location, enabled, roi_json, settings_json, notify_json, created_at, updated_at, latitude, longitude, rtsp_json |
| detections | id, ts, camera_id, source_type, job_id, frame_idx, video_time_sec, class, confidence, x1, y1, x2, y2, status, reason, track_id, model_version, session_id |
| confirmed_objects | id, camera_id, job_id, session_id, track_id, class, confidence, bbox, first_seen_ts, confirmed_ts, last_seen_ts, video_time_sec, hits, alert_id, state |
| alerts | see §13.2 |
| settings | key PK, value_json, updated_at |
| system_events | id, ts, level, source, camera_id, message, data_json |
| models | version PK, name, path, trained_at, classes_json, metrics_json, active, registered_at, notes |
| hard_examples | id, created_at, kind, source, dataset, split, image, class, confidence, bbox, model_version, review_status, notes |
| reviews | id, created_at, dataset, split, image, model_version, verdict, class, confidence, bbox, notes |
| captures | id PK, camera_id, ts, trigger, task, status, model_version, error, counts_json, detections_json, alert_ids_json, original_path, annotated_path, duration_ms |
| jobs | id PK, kind, status, camera_id, created_at, finished_at, input_name, output_dir, progress, result_json, error |

The auth DB (`storage/auth.db`) holds three tables:
- **users:** username, role, scrypt hash, disabled, timestamps.
- **sessions:** SHA-256 id hash, FK users, expiry.
- **login_failures.**

### H. Installation commands
See `LDM_Installation_and_Deployment_Guide.md`.

### I. Test cases
See `LDM_Testing_and_Validation_Plan.md`.

### J. Glossary

| Term | Meaning |
|---|---|
| YOLO | "You Only Look Once": a single-pass neural network that predicts object boxes and classes |
| Checkpoint (`best.pt`) | Saved model weights; not by itself proof of a validated model |
| Confidence | The model's score for one box (0–1); a threshold is a cut-off, not accuracy |
| Precision / recall | Share of predicted litter that is real / share of real litter found |
| mAP@0.5, mAP@0.5:0.95 | Mean average precision at an IoU of 0.5 / averaged over IoU 0.5–0.95 |
| IoU | Intersection over union: the overlap between two boxes |
| NMS | Non-maximum suppression: removes overlapping duplicate boxes |
| ROI | Region of interest: the pavement polygon where detections count |
| Footpoint | Bottom-centre of a box; used to decide whether an object lies inside the ROI |
| Tiling | Running the model on overlapping crops to find small objects |
| Temporal confirmation | Requiring repeated detections over several frames before alerting |
| RTSP | Real Time Streaming Protocol, used by CCTV recorders to stream video |
| ONVIF | An industry standard for IP-camera discovery and control |
| NVR | Network video recorder |
| KVMS Pro Lite | CP PLUS client software for viewing and exporting NVR recordings |
| Hard negative | An image of something that is not litter but looks like it, used to reduce false positives |
| SSE | Server-sent events: one-way live updates from server to browser |
| CSP | Content Security Policy: a browser rule limiting which scripts or resources a page may load |

### K. Open questions and missing evidence
1. The cameras' make, model, resolution and fps; whether the pavement is actually visible and at what resolution.
2. NVR firmware, RTSP/ONVIF support, channel mapping, network path, and an authorised LDM account.
3. A real KVMS export sample and its file naming.
4. The images and labels of `cctv_store_v2`, the v3 run folder and logs, and the v1 and v2 weights.
5. The exact v3 training command and the optimizer actually used.
6. Agreed business acceptance criteria (accuracy, latency, retention).
7. Whether notifications are configured, and to whom (the `.env` values were not inspected).
8. The intended deployment PC (the current laptop or another machine).
9. Who approves model changes (`governance/model_change_log.csv` has no approver).
10. Whether security Step 4 will be committed, and whether login will be enabled.
11. The raw data behind the "132 ms median" benchmark claim.
12. Whether the `claude/elastic-shtern-f65dfa` worktree (at `95c151b`) contains unmerged work.

### L. File-level evidence index

| Claim area | Primary evidence |
|---|---|
| Git state | `git status`, `git log` (HEAD 85e365c, branch security/step1-local-only) |
| Model selection | `backend/services/state.py`, `backend/services/model_registry.py`, `backend/detection/engine.py` |
| Model metadata / metrics | `models/litter_yolo/v3_store_cctv/{model_meta.json,args.yaml,results.csv,confusion_matrix.png}` |
| Checksum | `models/backups/v3_store_cctv_20261012/SHA256SUMS`, `governance/model_change_log.csv` |
| Thresholds and settings | `backend/core/settings.py` |
| Pipeline | `backend/services/pipeline.py`, `backend/detection/filters.py`, `backend/tracking/tracker.py` |
| Alerts / evidence | `backend/alerts/manager.py`, `backend/alerts/notifier.py` |
| API | `backend/api/routes.py`, `routes_lab.py`, `routes_auth.py`, `authz.py` (untracked) |
| Database | `backend/database/db.py`, `backend/auth/store.py` |
| CCTV | `backend/cameras/{manager,cctv,grabber,scheduler}.py`, `ingest/export_folder.py`, `docs/CCTV_RECORDING_RETRIEVAL.md`, `docs/LIVE_CCTV_SETUP.md` |
| Dataset | `training/*.py`, `dataset/ldm_v4_workspace/{manifest.csv,reports/*}`, `dataset/*/README*` |
| Deployment | `deploy/start-ldm.ps1`, `stop-ldm.ps1`, `backup-ldm.ps1`, `deploy/SETUP.md` |
| Security | `backend/api/local_only.py`, `backend/auth/*`, `docs/security/STEP*_REPORT.md`, `proxy.ts`, `frontend/lib/csp.ts` |
| UAT / handover | `handover/{README,UAT_REPORT,TEST_CASES,DEFECTS_AND_BLOCKERS,MODEL_EVALUATION_SUMMARY,CCTV_INTEGRATION_STATUS,DEPLOYMENT_AND_ROLLBACK}.md`, `handover/evidence/*` |
| Monitoring | `monitoring/ldm_monitor.py`, `storage/monitoring/20261012_232157/report.md`, `docs/LDM_MONITORING.md` |
| Frontend | `app/*`, `frontend/features/*`, `frontend/api/*`, `frontend/components/shell/nav.ts` |
| Tests | `tests/*.py`, `tests/conftest.py`, `frontend/tests/*` (untracked) |
