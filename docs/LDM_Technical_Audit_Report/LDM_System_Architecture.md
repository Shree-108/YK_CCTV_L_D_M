# LDM System Architecture

The diagrams below are Mermaid source; any Mermaid-capable Markdown viewer renders them. Arrow styles mean:
- `==>` working and evidenced
- `-->` code exists, unverified in the real environment
- `-.->` not implemented / planned

The audit evidence behind every component is in `LDM_Complete_Technical_Report.md` (Chapters 4, 7, 10–13). The current deployment is a single Windows laptop, local-only (127.0.0.1).

## 1. High-level architecture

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

**Explanation:**
- **Live path:** footage reaches the PC either through a browser upload or through the export-folder watcher. Both paths are working.
- **Processing:** the FastAPI backend runs every image or sampled frame through one shared YOLO model, the pavement ROI, the filters and a temporal tracker. Confirmed litter becomes an alert with JPEG evidence, stored in SQLite and on local disk.
- **Viewing:** the Next.js dashboard reads everything through the API and receives live updates by server-sent events.
- **Live CCTV:** the direct connection to the recorder exists in code but has never been made.

## 2. Component diagram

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
\* = on disk but **uncommitted** (security Step 4).

| Component | What it is | Why it is needed | Status |
|---|---|---|---|
| `YoloEngine` | Wrapper around Ultralytics YOLO with device selection, tiling and a lock | One shared model for all inputs | Verified |
| `filters.py` | ROI polygons, size, aspect and class filters | Restricts results to the pavement and plausible litter | Verified (no ROI configured) |
| `LitterTracker` | IoU tracker with persistence and stationarity rules | Rejects moving or one-frame detections | Verified (unit tests) |
| `AlertManager` | Dedup, severity, evidence snapshots | One alert per real object | Verified (15 alerts in the DB) |
| `Notifier` | Email/webhook/Telegram worker | Tells the administrator | Unverified |
| `CameraManager` | Live RTSP workers | Real-time monitoring | Unverified |
| `CaptureScheduler` + `grabber` | Random-interval snapshots in a killable subprocess | Low-load periodic checks | Unverified |
| `ModelRegistry` | Version folders, activation | Safe model updates and rollback | Verified (v3 active) |
| Lab services | Datasets, evaluation, experiments, test lab, hard examples | Improving the model | Code present; no evaluation run yet |
| Auth | Users, sessions, roles | Access control | Login off by default; roles uncommitted |

## 3. Data-flow diagram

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

**Data at rest** (all local):
- `storage/litter_monitor.db` holds detections, alerts, cameras, settings, models, jobs and captures.
- `storage/alerts/<date>/<camera>/` holds the evidence images.
- `storage/videos/<job>/` holds annotated video and JSON results.
- `storage/auth.db` holds users and sessions.
- No retention or deletion runs on any of these.

## 4. Deployment diagram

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

- **Start:** `deploy/start-ldm.cmd` checks prerequisites, starts the API, waits for health, builds and starts the UI, and records PIDs in `deploy/run/`.
- **Stop:** `deploy/stop-ldm.cmd`.
- **Not present:** no auto-start, no Windows service, no Docker.

## 5. Sequence: one sampled video frame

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

## 6. Integration status summary

| Link | Status |
|---|---|
| Browser upload → API → pipeline → alerts → UI | VERIFIED IMPLEMENTED |
| KVMS export folder → ingest → API | PARTIALLY IMPLEMENTED (no real KVMS export tested) |
| NVR → RTSP → live worker | CONFIGURED BUT UNVERIFIED / BLOCKED on access |
| Scheduler → grabber subprocess → detect | CONFIGURED BUT UNVERIFIED |
| Notifier → email/webhook/Telegram | CONFIGURED BUT UNVERIFIED |
| ONVIF, vendor SDK, NVR playback search | NOT FOUND |
| Cloud storage (S3) | NOT FOUND |
