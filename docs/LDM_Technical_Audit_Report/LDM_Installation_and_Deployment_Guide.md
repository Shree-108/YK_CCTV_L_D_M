# LDM Installation and Deployment Guide

This guide is based on the repository as of 2026-10-24: `README.md`, `deploy/SETUP.md`, `deploy/start-ldm.ps1`, `.env.example` and `.claude/launch.json`.

Values marked **UNRESOLVED** must come from the project owner or the authorised CCTV administrator. Never put real secrets into documents or chat.

## 1. Prerequisites

| Item | Requirement | Version in use |
|---|---|---|
| OS | Windows 10/11 64-bit. The deploy scripts and the ingest tool are Windows-only (PowerShell, `msvcrt`). | Windows 11 |
| Python | 3.10+ (start-script check) | 3.14.8 |
| Node.js | 20.9+ (Next.js 16) | 24.21.0 |
| Disk | Several GB for packages + model (19 MB) + evidence growth | — |
| GPU | Optional (CUDA is used automatically if present) | none |
| Model weights | `models/litter_yolo/v3_store_cctv/best.pt` (tracked in git) | — |

## 2. Get the code
Clone the repository, or copy the project folder. The current work is on branch `security/step1-local-only`. **Security Step 4 is uncommitted** on the audited PC, so a fresh clone will not contain `proxy.ts`, `backend/api/authz.py` and the other Step 4 files until they are committed.

## 3. Python environment and dependencies
The project currently uses the global Python. A virtual environment is recommended:

```bash
py -m venv .venv
```
```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`deploy/start-ldm.ps1` automatically prefers `.venv\Scripts\python.exe` when it exists.

**Note:** `requirements.txt` has no upper version pins. Record the working set with `pip freeze > requirements.lock` *(recommendation)*.

## 4. Frontend dependencies
```bash
npm install
```
Use npm, not pnpm: the docs and `node_modules` use npm, even though `package.json` declares `pnpm`.

## 5. Environment configuration
Copy `.env.example` to `.env` (git-ignored) and set at least:

| Key | Purpose | Value |
|---|---|---|
| `ADMIN_API_TOKEN` | Required for admin actions while login is off | Generate a long random string; **UNRESOLVED** per site |
| `CORS_ORIGINS` | Must include the UI origin (`http://localhost:3010` for the demo script; `:3000` for `npm run dev`) | — |
| `LM_START_CAMERAS` | Keep `false` until CCTV access is authorised | false |
| `LM_AUTH_MODE` | `on` to require login (create users first) | off by default |
| `MAX_IMAGE_UPLOAD_MB` / `MAX_VIDEO_UPLOAD_MB` | Upload caps | 25 / 500 |
| `CCTV_HOST`, `CCTV_RTSP_PORT`, `CCTV_CHANNEL`, `CCTV_STREAM_TYPE`, `CCTV_USERNAME`, `CCTV_PASSWORD`, `CCTV_RTSP_PATH` | Live NVR access | **UNRESOLVED**. Obtain from the authorised CCTV administrator. Use a view-only account. |
| `LDM_EXPORT_DIR`, `LDM_API_URL`, `LDM_INGEST_DIR` | Export-folder ingest | `LDM_EXPORT_DIR` **UNRESOLVED** |
| `NOTIFY_MIN_SEVERITY`, `SMTP_*`, `ALERT_EMAIL_*`, `ALERT_WEBHOOK_URL`, `TELEGRAM_*` | Notifications (optional) | **UNRESOLVED** |
| `NEXT_PUBLIC_APP_MODULE` | Sidebar subtitle (`litter`) | litter |

To create users when login is on:

```bash
py -m backend.auth add-user <username> --role admin
```

The tool prompts for the password; it never takes it as an argument.

## 6. Verify the model weights
```bash
certutil -hashfile models\litter_yolo\v3_store_cctv\best.pt SHA256
```
Expected hash: `d1de9cb6ca7a8fe4348bd9a8c81bc3fdc5d0699965c263639b494486e2862bc6`. This matches `models/backups/v3_store_cctv_20261012/SHA256SUMS` and `governance/model_change_log.csv`.

## 7. Start the system

### 7.1 Demo / operations (recommended)
Double-click `deploy\start-ldm.cmd`, or run:

```bash
powershell -ExecutionPolicy Bypass -File deploy\start-ldm.ps1
```

The script:
1. checks the prerequisites,
2. starts the API on **http://127.0.0.1:8000** and waits for `/api/health`,
3. checks CORS,
4. builds the UI into `.next-demo`,
5. serves it on **http://127.0.0.1:3010**.

- `-Lan` is refused (local-only).
- `-EnableCameras` turns on live cameras. Use it only with authorised access.

### 7.2 Development
```bash
py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
```bash
npm run dev
```
`npm run dev` serves the UI on http://localhost:3000. Make sure `CORS_ORIGINS` includes it.

## 8. Run inference on a sample
1. Open the UI → **Detect → Image**, and upload a store image. Optionally draw an ROI.
2. Or open **Detect → Video**, upload an MP4, and wait for the job to finish. The output is in `storage/videos/<job_id>/annotated.mp4`.
3. Ingest exported recordings (the backend must be running):
   ```bash
   py ingest\export_folder.py --export-dir <KVMS export folder> --dry-run
   ```
   Then run it again without `--dry-run`. Add `--watch 60` to keep scanning every 60 s. Other options: `--camera`, `--name-pattern`, `--time-format`, `--sample-fps`, `--max-attempts`, `--reprocess`. The export folder path is **UNRESOLVED**; it can also be set as `LDM_EXPORT_DIR` in `.env`.

## 9. Verify the output
- `GET http://127.0.0.1:8000/api/health` should show the model `v3_store_cctv`.
- The **Alerts** page lists new alerts. Evidence files are in `storage/alerts/<YYYY-MM-DD>/<camera>/alert_NNNNN.jpg` and `_crop.jpg`.
- The **History** page shows every detection with its status and rejection reason.

## 10. Tests
```bash
py -m pytest
```
```bash
npm run test:frontend
```
`npm run test:frontend` exists only in the uncommitted `package.json`.

Expected: about 188 passed and 38 skipped. The skips are caused by `tests/conftest.py` requiring the missing v1 model.

## 11. Troubleshooting
The project's own guide is `deploy/TROUBLESHOOTING.md`.

| Symptom | Likely cause | Fix |
|---|---|---|
| UI says "Backend offline" | API not running / wrong `NEXT_PUBLIC_API_URL` | Start the API; check port 8000 |
| CORS errors in the browser | UI origin not in `CORS_ORIGINS` | Add `http://localhost:3010` (or `:3000`) |
| 403 on every request | Request not from loopback (`LocalOnlyMiddleware`) | Use the browser on the same PC |
| 503 on admin actions | `ADMIN_API_TOKEN` not set | Set it in `.env`; restart |
| Start script: "NO MODEL" | `best.pt` missing or the hash differs | Restore from `models/backups/` |
| Start script misreads health when login is on | Anonymous `/api/health` is minimal with `LM_AUTH_MODE=on` | Known gap; keep login off for the demo script, or update the script |
| Ingest stops with "no model" when login is on | `ingest/export_folder.py` sends no credentials | Known gap; update the tool before enabling login |
| Slow video processing | CPU-only | Expect about 2× real time at 2 fps; use a GPU PC for live multi-camera use |
| Port already in use | A stale process | `deploy\stop-ldm.cmd`, then check `netstat -ano` |

## 12. Shutdown and cleanup
- Stop with `deploy\stop-ldm.cmd`. It kills only the PIDs recorded in `deploy/run/` whose command line still matches uvicorn/next.
- Back up with:
  ```bash
  powershell -ExecutionPolicy Bypass -File deploy\backup-ldm.ps1
  ```
  This takes an online SQLite backup and copies alerts, captures, ingest and models, with SHA256SUMS. **It does not include `storage/auth.db`.** Copy that file manually if login is used.
- No automatic retention exists. Archive or delete old `storage/alerts`, `videos` and `captures` according to the agreed policy *(policy UNRESOLVED)*.

## 13. Deployment to another PC
1. Install the prerequisites (§1).
2. Copy or clone the repo with the committed model.
3. Verify the SHA-256 (§6).
4. Create `.env` (§5) on the new PC. Never copy secrets through chat or email.
5. Optionally restore the DB and evidence from a backup.
6. Start (§7) and verify (§9).
7. For unattended operation, add a Windows scheduled task or service at logon *(recommendation; none exists)*.

## 14. Model update and rollback
1. Train (GPU recommended):
   ```bash
   py training\train.py --data <data.yaml> --model models\litter_yolo\v3_store_cctv\best.pt ...
   ```
2. Register, which creates an immutable version folder:
   ```bash
   py training\register_model.py --run <run_dir> --version v4_...
   ```
3. Evaluate on the independent test set (`/evaluation` page).
4. Activate via `POST /api/models/activate` or the **Model Lab** page.
5. Log the change, with an approver, in `governance/model_change_log.csv`.
6. Roll back by activating the previous version.
   - **Caveat:** activating a model with `recommended_settings` overwrites global settings, and switching back does not revert them. Note the settings before switching.
