# LDM Hardware and Software Inventory

**Audit date:** 2026-10-24.

Status labels:
- **VERIFIED:** observed directly.
- **STATED:** written in project documents but not physically confirmed.
- **NOT VERIFIED / UNKNOWN:** no evidence found.

Identifiers such as serial numbers and IP addresses are omitted.

## 1. Hardware

### 1.1 Verified

| Item | Specification | Role | Evidence |
|---|---|---|---|
| Workstation (current demo/dev host) | Lenovo 82H8 laptop | Runs the whole system | OS query during audit |
| CPU | Intel Core i3-1115G4 @ 3.0 GHz, 2 cores / 4 threads | Inference (CPU) | OS query |
| RAM | 7.8 GB (≈ 0.7 GB free during the 2026-10-12 demo) | — | OS query; `handover/DEPLOYMENT_AND_ROLLBACK.md` |
| GPU | Intel UHD Graphics (integrated); **no NVIDIA/CUDA GPU** | Not used for inference | OS query; `nvidia-smi` absent |
| Storage | 475 GB SSD, 325 GB free (2026-10-24) | Evidence, videos, DB | OS query |
| OS | Windows 11 Home Single Language 10.0.26300, 64-bit | — | OS query |
| Observed camera footage | 640×368 at ≈ 19.97 fps (store camera clips) | Model input | `handover/evidence/phase9_export_ingest/results/*/summary.json` |

### 1.2 Stated, not verified

| Item | Statement | Evidence | Still needed |
|---|---|---|---|
| NVR | CP PLUS CP-UNR-104F1, 4-channel | `docs/CCTV_RECORDING_RETRIEVAL.md` L3 | Firmware, RTSP/ONVIF support, enabled services |
| Client software | KVMS Pro Lite (viewing, manual export) | same | Export file format and naming |
| Cameras | — | NOT FOUND | Make, model, lens, main/sub-stream resolution and fps, whether the pavement is in view |
| Channel mapping | Only synthetic `ch1`/`ch2` test folders | `handover/TEST_CASES.md` A02 | Which channel shows the target pavement |
| Network | NVR may be reachable only via CP PLUS cloud/P2P; port 554 assumed | retrieval doc §1, §4 Q5 | LAN/VLAN/VPN path, firewall |
| v3 training machine | A different PC (D: drive path in `args.yaml`), CPU | `models/litter_yolo/v3_store_cctv/args.yaml` | Specifications |

### 1.3 Requirements
"Demonstrated" means it has worked on this hardware. "Recommended" is this audit's advice.

| Component | Demonstrated | Recommended | Notes |
|---|---|---|---|
| CPU | 2C/4T i3 (≈ 180–270 ms per frame) | 4–8 cores | One shared model lock serialises all inference |
| RAM | 7.8 GB | 16 GB | Python + torch + Next.js in parallel |
| GPU | none | NVIDIA, CUDA, ≥ 4 GB VRAM | For live multi-camera use and for retraining (or use Colab) |
| Disk | SSD | SSD ≥ 256 GB + external backup | No retention cleanup exists |
| Network | not required for upload/ingest | Wired LAN/VPN to the NVR | Only with authorisation |
| UPS | — | Optional | PC and NVR uptime |

## 2. Software

### 2.1 Runtimes

| Software | Version in use | Required / pinned | Evidence |
|---|---|---|---|
| Python | 3.14.8 (global; no repo venv) | Scripts accept 3.10+; not pinned | `py --list`; `deploy/start-ldm.ps1` L101 |
| Node.js | 24.21.0 | 20.9+ (Next.js 16); no `engines` field | `deploy/SETUP.md` L8 |
| TypeScript | 5.7.3 | exact | `package.json` |
| PowerShell | Windows PowerShell 5.1 | — | `deploy/*.ps1` |
| Git | in use | — | repo |

### 2.2 Python packages

`requirements.txt` gives lower bounds only. Installed versions are from the global site-packages and match `deploy/SETUP.md`.

| Package | Spec | Installed | Purpose | Actual usage |
|---|---|---|---|---|
| ultralytics | >=8.4,<9 | 8.4.173 | YOLO train/infer | `backend/detection/engine.py`, `training/train.py` |
| torch | >=2.2 | 2.14.1 (CPU) | NN runtime | via ultralytics |
| torchvision | (unlisted) | 0.29.1 | Ultralytics dependency | — |
| opencv-python | >=4.9 | 5.0.0.93 | Video decode/encode, drawing, RTSP | pipeline, cameras |
| numpy | >=1.26 | 2.5.3 | Arrays | throughout |
| scipy | >=1.11 | 1.18.1 | Hungarian assignment | `tracking/tracker.py` |
| fastapi | >=0.115 | 0.142.2 | REST API | `backend/main.py` |
| starlette | (via fastapi) | 1.7.0 | ASGI | — |
| uvicorn[standard] | >=0.30 | 0.54.0 | Server | start scripts |
| python-multipart | >=0.0.9 | 0.0.32 | Uploads | `routes.py` |
| pydantic | >=2.6,<3 | 2.13.5 | Settings/validation | `backend/core/settings.py` |
| python-dotenv | >=1.0 | 1.2.4 | `.env` | `config.py`, `cctv.py` |
| psutil | >=5.9 | 7.2.2 | System health | `routes_lab.py` |
| pyyaml | >=6.0 | 6.0.3 | Dataset YAML | `services/datasets.py` |
| pandas | >=2.1 | 3.0.6 | Reporting | `monitoring/` |
| matplotlib | >=3.8 | 3.11.2 | Plots | training artefacts |
| httpx | >=0.27 | 0.28.1 | Tests | `tests/` |
| pytest | >=8.0 | 9.1.1 | Tests | `pytest.ini` |
| scikit-learn | >=1.4 | 1.9.1 | Legacy engine only | `backend/legacy/` |
| joblib | >=1.3 | not checked | Legacy engine only | `backend/legacy/` |

### 2.3 Frontend packages

| Package | Spec | Resolved | Notes |
|---|---|---|---|
| next | 16.3.3 | 16.3.3 | App router; `proxy.ts` (untracked) for CSP |
| react / react-dom | ^19 | 19.3.0 (npm lock) / 19.2.4 (pnpm lock) | Lock files disagree; npm is what the docs and `node_modules` use |
| tailwindcss, @tailwindcss/postcss | ^4.3.3 | 4.3.3 | Styling |
| lucide-react | ^1.16.0 | 1.46.0 | Icons |
| @vercel/analytics, shadcn, @base-ui/react | — | — | Apparently unused scaffold leftovers |

### 2.4 Services, tools and external software

| Software | Status | Evidence |
|---|---|---|
| SQLite (WAL) | In use: `storage/litter_monitor.db`, `storage/auth.db` | `backend/database/db.py`, `backend/auth/store.py` |
| Local filesystem storage | In use | `storage/` |
| AWS S3 / cloud storage | **NOT FOUND** | no SDK in code |
| SMTP / webhook / Telegram Bot API | Code present; unverified | `backend/alerts/notifier.py` |
| KVMS Pro Lite | Used manually for export (stated) | `docs/CCTV_RECORDING_RETRIEVAL.md` |
| CVAT / Label Studio / LabelImg | Supported import/export formats; no usage evidence yet | `training/annotation_io.py` |
| Docker / Windows service / Task Scheduler / NSSM | **NOT FOUND** | `deploy/SETUP.md` |
| Vercel (`vercel.json`) | Leftover declaration; conflicts with local-only | repo root |
| Jupyter notebook prototype | Legacy (`CCTV_Litter_Detection_YOLO (1).ipynb`, `generate_notebook.py`) | repo root |

### 2.5 AI model artefacts

| Version | Weights on disk | Tracked | Status |
|---|---|---|---|
| v1_litter_s1_synthetic (YOLO11s, 13 classes) | No | metadata only | Not loadable |
| v2_yoloe_openvocab (YOLOE-11L zero-shot) | No | metadata + vocab only | Not loadable |
| **v3_store_cctv** (YOLO11s fine-tune, 10 classes) | **Yes**, 19,158,106 B, SHA-256 `d1de9cb6…862bc6` | yes | **Active** |
| backups/v3_store_cctv_20261012 | Yes (same hash) | metadata only (`.pt` ignored) | Backup |

### 2.6 Version-control state

| Item | Value |
|---|---|
| Current branch | `security/step1-local-only` |
| HEAD | `85e365c` "API security Step 3: login screen and session cookie (frontend)" |
| Other branches | `main`, `checkpoint/pre-invoice-removal-20261015`, `snapshot/pre-api-security-20261015`, `claude/elastic-shtern-f65dfa` (worktree at `95c151b`) |
| Uncommitted | 30 modified tracked files and 9 untracked paths (security Step 4) |

### 2.7 Reproducibility concerns
- There is no Python lock or constraints file, and no Node `engines` pin.
- The installed packages are very recent major versions (Python 3.14, NumPy 2.5, OpenCV 5.0, pandas 3.0).
- *Recommendation:* add `requirements.lock` (pip freeze) and test on Python 3.11 or 3.12.
