# Database-free litter analysis service

One backend process: **image or video + its date -> existing detection -> 11-column CSV -> S3.**
A video contributes one entry per checked moment (about one per second, up to 12), an image one. No database, no files kept on the server.
Code: `backend/service/`.

## Flow

1. The UI (Image Analysis, Video Analysis), `POST /api/images` or `POST /api/v1/analyze` streams the upload into a
   private temporary directory.
2. Time: video - the supplied date/start, else the date in the NVR file name; the time of day comes from the file name
   (`<day>_<start>_<end>_...mp4`) or the supplied start. Image - the supplied capture date (required) and optional
   time; a date alone is stored as 00:00 and the remark says the time of day was not given. Nothing is invented.
3. Store: `config/store_config.json` via `garbage_export.resolve_store` - a configured store id supplied with the
   request, else the store listing the camera, else `default_store` (currently `cart_50`, cart id 50). Only when the
   config resolves nothing at all is the folder `cart_unassigned`. Store names / camera ids are never invented: an
   unknown name stays empty.
4. Analysis (owner brief 2026-12-08, detection on every image and video, night CCTV included): video `media.probe`
   -> `service/moments.py` (about one moment per second, max 12; in each part of the video the clearest of 3 decoded
   frames, damaged / blank frames never used, parts much blurrier or darker than the rest dropped; sequential decode)
   -> JPEG round trip; image `cv2.imdecode` of the upload. Each picture is then improved when it is dark / grey IR /
   low in contrast / blurry (`service/enhance.py`: grey to one channel, gamma brightening, bilateral denoise, CLAHE,
   unsharp mask; a good day picture is left untouched). Detection: 640 px whole frame + 1280 px whole frame, or tiles
   on frames larger than 1280 px (`inference.extra_image_sizes`), merged. Camera text overlays ("Camera 08", the time
   stamp) found on the raw picture are never litter (`service/overlay.py`, reason `camera_overlay`). A low-quality
   picture may accept a box at 0.30 only when the same object is seen in another moment (single picture: 0.55).
   ERROR only when the file cannot be opened or read (no usable picture at all): the request is refused (422). Each picture then goes through the same
   `analysis.detect_picture` -> `pipeline.detect_image` (same model, thresholds, imgsz, filters, shadow /
   physical-object validation, ROI filter, status rules).
5. Monitored pavement ROI (`backend/service/roi.py`, see below): one region per video (voted over at most four of
   its moments) or per image. When the pavement cannot be found, or the found region is unreliable, the bottom 60 %
   of the picture is checked instead (source `fallback`) - the pavement check never blocks detection. The detector sees the unchanged full frame; boxes off the pavement are excluded.
6. S3 (`backend/service/documents.py`), in this order; the job is COMPLETED only after all of it:

       s3://<LDM_S3_BUCKET>/<LDM_S3_PREFIX>{MM-YYYY}/{DD-MM-YYYY}/{cart}/litter-detection/
         {analysis_id}_screenshot_01.jpg ..   annotated pictures (video: one per moment, image: 1)
         YYYY_MM_DD.csv                       ONE CSV of the folder: one row per processed image (video: per screenshot)

   Day CSV columns: `cart_id,camera_id,timestamp,image_name,litter_class,confidence_score,detection_status,remark`
   (timestamp = capture time, India time, `YYYY-MM-DD HH:MM:SS`; image_name = the image file name, a video screenshot
   `<video file>_s<N>.jpg`).

   Flat: no `img/` / `csv/` / per-analysis sub-folders, no CSV per image, no originals or roi.json in S3. Each analysis
   is merged into the day CSV (conditional write); a re-run of a file replaces that file's entries, never adds them
   twice. Files with `selfie` in the name (any case) are never analysed: the scan lists them as skipped,
   `/api/v1/analyze` answers `{"status": "skipped"}`, UI uploads are refused (422). The cumulative
   `YYYY_MM_DD_complete.csv` is built on demand by `GET /api/v1/reports/complete.csv` (not stored). Analyses stored in
   the earlier `img/{analysis_id}/` + `csv/{analysis_id}/` layout, and results stored under the earlier cart-first order `{cart}/{MM-YYYY}/{DD-MM-YYYY}/litter-detection/`, are still read (never written).

   e.g. `s3://ai-training-bot/detection/12-2026/08-12-2026/54/litter-detection/...` (bucket `ai-training-bot`,
   prefix `detection/`; the same cart folder also holds other detection types such as `uniform-detection/`).
   `{cart}` = the cart number of a `cart_<N>` store (`cart_54` -> `54`, like the source folders `training_bot/12-2026/08-12-2026/54/`).
   The day folder = the source folder's day for an `s3_uri` input, else the analysis day (IST).

   Folder day = processing day (IST); the complete CSV merges every per-analysis CSV of the store (latest analysis of
   an input wins).
   `analysis_id` = `<file stem>_<12 hex of the input SHA-256>_<10 hex of the analysis fingerprint>` (entries, store,
   ROI, picture bytes): a retry with the same results reuses its folder (partial uploads are completed, nothing is
   duplicated); a reanalysis with changed results gets a new folder and never touches the earlier outputs. In the
   complete CSV an entry is identified by (sourceFile, imageName): the latest analysis of an input replaces its
   entries, so an input counts once. Objects are created with If-None-Match; nothing is ever overwritten or deleted.
7. The temporary directory is deleted whatever the outcome. Job status is in memory; after a restart a job is
   rebuilt from its S3 folder (by analysis id, or by input id = its latest analysis), so image URLs stay valid.

UI: Image Analysis, Video Analysis and Results (/checks, the latest analysis of every screenshot, and the complete CSV
download). System Health and the other pages are not shown; the health endpoints remain for deployment checks.
Objects of the earlier per-day layout (e.g. `.../cart_unassigned/output_data/cart_unassigned_YYYY_MM_DD*.csv|jpg`)
are left untouched and are not read by this service.
History: `python -m backend.service.migrate [--apply]` copies the latest analysis per video from SQLite (read-only).

## Monitored pavement ROI

* Segmentation: SegFormer-B4 ADE20K (`models/roi_segmenter/segformer-b4-finetuned-ade-512-512`, fetched by
  `deploy/start-ldm.ps1` / `deploy/common.sh`: `python -m backend.services.roi_service fetch segformer-b4-finetuned-ade-512-512`).
  Seeds: road, sidewalk, path, earth, sand, land, dirt track. "floor" (night paving is often labelled so) joins only
  within 5 % of the frame width of seeds and inside a component that is >= 10 % seed - a shop floor never qualifies.
  People / vehicles are "unknown" in a screenshot and do not cut holes. An operator-drawn region of the camera in
  `config/camera_roi.json` (source manual / sam_click, same view) takes precedence; the service never writes that file.
* Detection: unchanged full-frame inference (same pixels, imgsz, tiling, thresholds). A box counts as on the pavement
  when its ground-contact point (bottom centre) is in the region grown by 1 % of the width and >= 25 % of the box is
  inside, or >= 50 % of the box is inside (`roi.boundary_tolerance_frac`, `min_contact_overlap`, `min_mask_overlap`).
  Others become `rejected` / `outside_roi`: drawn grey without a class, listed in the remark, never counted.
* Decisions (owner brief 2026-12-08): confirmed litter -> `litter_detected`; nothing confirmed -> `clean`. No region,
  or an unreliable one (confidence < 0.30 or area outside 3-95 %) -> the bottom-60 % fallback region, remark "pavement
  not found ... bottom 60 % of the picture checked". People / vehicles covering the region no longer make an error.
* Drawing (`service/annotate.py`, Uniform Detection style): a red-orange box per litter item with a solid "Litter N"
  tag (bold white), one corner tag "LITTER FOUND – N ITEMS" or green "NO LITTER FOUND"; no region outline, scores or
  technical text. Tags stay inside the picture and never cover each other.
* `LDM_ROI=off` = the earlier full-frame service (kill switch; tests use it).
* Cost (CPU): ~12 s per video for at most four segmentations.

## API

`POST /api/v1/analyze` - the endpoint for scheduled (cron) callers. JSON or form fields. The file extension selects
the analysis: an image -> the image analysis (one screenshot), a video -> the video analysis (1-12 moments). The
request returns only after the pictures and CSVs are stored in S3 (allow a long client timeout for videos).

| field | required | example |
|---|---|---|
| `s3_uri` | one of the two | `s3://ai-training-bot/training_bot/12-2026/08-12-2026/54/counter_a0ff3a60fd5b02de.jpg` - a file already in S3 (bucket in `LDM_SOURCE_BUCKETS`). From `.../<MM-YYYY>/<DD-MM-YYYY>/<cart>/<file>` (the earlier order `.../<cart>/<MM-YYYY>/<DD-MM-YYYY>/<file>` is still recognised): store `cart_<cart>` (also when not in store_config.json; name left blank), capture day and result day folder |
| `file` | one of the two | multipart upload of an image (.jpg .jpeg .png .webp .bmp) or a video (.mp4 .mov .avi .mkv .m4v .webm); `video` = earlier name |
| `recording_date` | no | `2026-11-19` or `2026-11-19T16:30:13`; else the S3 day folder, the NVR file name's time, or the analysis date (marked) |
| `store_id` | no | `cart_54` or `54` (must match the cart folder of `s3_uri`); default `default_store` |
| `camera_id` | no | `CAM_A` |

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/analyze -H "Content-Type: application/json"   -d '{"s3_uri": "s3://ai-training-bot/training_bot/12-2026/08-12-2026/54/counter_a0ff3a60fd5b02de.jpg"}'
curl -sS -X POST http://127.0.0.1:8000/api/v1/analyze -F "file=@/path/to/20261208_..._163015.mp4" -F "store_id=cart_50"
```

Extra errors for `s3_uri`: 403 bucket not allowed, 404 object missing, 422 path points into the results / store_id
contradicts the cart folder, 503 the object cannot be read. The source object is only read, never changed.

**Overwrite (S3 inputs).** An `s3_uri` input replaces its earlier result: once the new result is stored and verified,
the outputs of earlier analyses of the same file name in the same cart / day output folder are deleted. They're
listed in `s3.replaced`. The folder's day CSV is always written again, so its Last modified time shows the run,
even when the rows are unchanged (`already_stored: false`). An identical re-run deletes nothing. If the delete
fails (for example, no
`s3:DeleteObject`), the new result is kept and `s3.replace_error` says why. Uploads (`file`) never delete anything,
because two uploads with the same name can be different files.

200 response (abridged):

```json
{"status": "success", "kind": "video", "job_id": "…_d263c1f263", "file": "20261208_…_163015.mp4",
 "message": "Video 20261208_…_163015.mp4 analysed (4 screenshot(s), 1 with litter); annotated image(s) and CSV stored in s3://ai-training-bot/detection/12-2026/08-12-2026/50/litter-detection/",
 "store": {"storeKey": "cart_50", "cartId": "50", "storeName": ""},
 "s3": {"bucket": "ai-training-bot",
        "folder": "detection/12-2026/08-12-2026/50/litter-detection/",
        "screenshots": ["…/litter-detection/<analysis_id>_screenshot_01.jpg", "…"],
        "csv": "detection/12-2026/08-12-2026/50/litter-detection/2026_12_08.csv",
        "already_stored": false},
 "entries": [ … ], "screenshots": [{"idx": 1, "outcome": "LITTER_DETECTED", … }], "duration_sec": 41.2}
```

Errors: 422 invalid input / no usable recording time / unreadable video (nothing stored), 413 too large,
409 existing S3 document malformed or foreign (left untouched), 503 S3 unavailable / no permission (nothing reported
as stored).

`POST /api/images` (multipart: `file` .jpg/.jpeg/.png/.webp/.bmp up to `LDM_MAX_IMAGE_MB`, `capture_date`
`YYYY-MM-DD` or `YYYY-MM-DDTHH:MM[:SS]`, optional `store_id`, `camera_id`) -> 201 `{job_id}`; poll
`GET /api/sampled/jobs/{job_id}` (same job as a video, `kind: "image"`, one frame).

`POST /api/images` and `POST /api/sampled/media` also take an optional `captured_date` (`YYYY-MM-DD`, not in the
future): the Analysis page's "Captured date" (today by default). It is the day the result is filed under (S3 day
folder; capturedAt when the file carries no recording time). Without it the analysis day (IST) is used.
`GET /api/sampled/jobs/{id}/frames/{n}/annotated.jpg|original.jpg`: n = 1-12.

`GET /api/v1/reports/complete.csv` -> `YYYY_MM_DD_complete.csv` (export date, India time): the rows of every store's
complete CSV of the day, same 11 columns. `GET /api/v1/health` -> model, ROI (model, loaded, mode), S3 target,
default store, `"database": null`. `GET /api/sampled/jobs/{id}/frames/{n}/original.jpg` -> the original screenshot (memory / S3).

### Folder scan: every file of a day

`POST /api/v1/scan` finds the inputs by itself. It lists the cart folders of the day under the source root
(`s3://ai-training-bot/training_bot/` by default) and takes every image and video in
`<MM-YYYY>/<DD-MM-YYYY>/<cart>/` for the day. By default (`overwrite: true`), every file is analysed and an existing
result of the same file in the output folder is overwritten (see "Overwrite" above). With `"overwrite": false`, files
that already have results are skipped, so only new files are processed. The files are analysed one after the other,
exactly as `/api/v1/analyze` does with an `s3_uri`. By default the call waits and answers 200 with every file's
result and a `status` of `success`, `partial` or `failed`, so give the client a long timeout. With `"wait": false` it
answers 202 at once, and the progress is at `GET /api/v1/scan/{id}`. One scan runs at a time.

| field (JSON, all optional) | default | example |
|---|---|---|
| `s3_prefix` | `LDM_SCAN_ROOT`, else `s3://ai-training-bot/training_bot/` | the source root; bucket in `LDM_SOURCE_BUCKETS` |
| `date` | today (India time) | `2026-12-08` (not in the future) |
| `cart` | every cart folder | `54`, `cart_54` or `["54", "55"]` |
| `overwrite` | `true` | `false` skips files that already have results instead of overwriting them |
| `wait` | `true` | `false`: answer 202 at once, the scan continues in the background |

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/scan -H "Content-Type: application/json" -d '{"date": "2026-12-08"}'
curl -s http://127.0.0.1:8000/api/v1/scan/<scan_id>     # progress: state running / done / failed, per-file results
curl -s http://127.0.0.1:8000/api/v1/scans              # recent scans (kept in memory; a restart forgets them)
```

Each file in the answer has `cart`, `file`, `s3_uri`, `kind` and `state`, which is one of `pending`, `running`,
`done`, `skipped` or `failed`. Done files also have `screenshots`, `litter_screenshots`, `screenshot_keys`, `csv` and
`replaced` (the earlier output keys deleted);
failed files have `error`. `counts` sums the states. Only files directly in a day folder count: sub-folders and other
file types are ignored.

Errors: 403 bucket not allowed, 409 a scan is running, 422 bad `date` / `cart` / `s3_prefix`, 503 listing failed.
IAM: `s3:ListBucket` on the source bucket (root prefix), `s3:GetObject` on the source keys, and `s3:DeleteObject`
on the output prefix for overwriting.

## Environment

| variable | default | purpose |
|---|---|---|
| AWS credentials | standard chain | env (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`), `~/.aws` profile (`AWS_PROFILE`) or IAM role; `.env` is read if present |
| `AWS_REGION` | `ap-south-1` | |
| `LDM_S3_BUCKET` | `yk-litter-detection-data` | `.env`: `ai-training-bot` |
| `LDM_S3_PREFIX` | *(empty)* | root folder for the documents; `.env`: `detection/` |
| `LDM_SOURCE_BUCKETS` | the output bucket | buckets an `s3_uri` may read from (comma separated) |
| `LDM_SCAN_ROOT` | `s3://ai-training-bot/training_bot/` | default source root of `POST /api/v1/scan` |
| `LDM_MODEL_PATH` | `models/litter_yolo/v3_store_cctv/best.pt` | production weights (read only) |
| `LDM_STORE_CONFIG` | `config/store_config.json` | store master data |
| `LDM_MAX_UPLOAD_MB` | `2048` | video upload limit |
| `LDM_MAX_IMAGE_MB` | `25` | image upload limit |
| `LDM_SETTINGS_JSON` | `{}` | detection settings overrides (default = the app's defaults + the service ROI defaults) |
| `LDM_ROI` | `on` | `off` = no pavement ROI (full frame, the earlier behaviour) |
| `LDM_ROI_STORE` | `config/camera_roi.json` | operator-drawn regions (read only) |

No database variable exists for the service.

## Run

    pip install -r requirements-service.txt
    powershell -ExecutionPolicy Bypass -File deploy\start-service.ps1 -Port 8100      # Windows
    deploy/start-service.sh 8100 127.0.0.1                                           # Linux
    curl -F video=@20261119_20261119163013_20261119163458_163015.mp4 -F recording_date=2026-11-19 \
         http://127.0.0.1:8100/api/v1/analyze

IAM: the service needs `s3:GetObject`, `s3:PutObject` on `arn:aws:s3:::<bucket>/<prefix>*` and `s3:ListBucket` on the
bucket (prefix-restricted). For `s3_uri` inputs, it also needs `s3:GetObject` on the source keys (`LDM_SOURCE_BUCKETS`)
and `s3:DeleteObject` on `<bucket>/<prefix>*`. It deletes only earlier outputs of a re-analysed S3 input (see
"Overwrite"), never a source file.

**In the main backend.** `backend/main.py` (the dashboard API, port 8000, `/ldm-api/` behind Nginx) mounts the same
`/api/v1/analyze`, `/api/v1/health` and `/api/v1/reports/complete.csv` (`v1_router` in `backend/service/app.py`). So
on a server that runs the main app, you don't need to start this service separately. Differences:
- The model and S3 client load on the first `/api/v1` request.
- The response's screenshots carry no `*_url` links. The files are named by the S3 keys in `s3`.
- `LDM_S3_API=off` leaves these routes out.

## Transition (existing UI)

The existing app keeps working unchanged for testing. With `LDM_RESULTS_SOURCE=s3` its Results "Export CSV"
(`/api/results/document.csv`) is built from the S3 documents instead of the database.
