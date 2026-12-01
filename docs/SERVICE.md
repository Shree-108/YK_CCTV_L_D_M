# Database-free litter analysis service

One backend process: **image or video + its date -> existing detection -> 11-column CSV -> S3.**
A video contributes four screenshot entries, an image one. No database, no files kept on the server.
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
4. Analysis, unchanged functions: video `media.probe` -> `plan.plan_fixed` 10/35/65/90 % -> `extract.extract` -> JPEG
   round trip; image `cv2.imdecode` of the upload. Each picture then goes through the same
   `analysis.detect_picture` -> `pipeline.detect_image` (same model, thresholds, imgsz, filters, shadow /
   physical-object validation, ROI filter, status rules).
5. Monitored pavement ROI (`backend/service/roi.py`, see below): one region per video (voted over its four
   screenshots) or per image. The detector sees the unchanged full frame; boxes off the pavement are excluded.
6. S3 (`backend/service/documents.py`), in this order; the job is COMPLETED only after all of it:

       {MM-YYYY}/{DD-MM-YYYY}/{storeKey}/output_data/{analysis_id}/screenshot_01.jpg ..   annotated (video 4, image 1)
       {MM-YYYY}/{DD-MM-YYYY}/{storeKey}/output_data/{analysis_id}/original_01.jpg ..     as analysed
       {MM-YYYY}/{DD-MM-YYYY}/{storeKey}/output_data/{analysis_id}/roi.json
       {MM-YYYY}/{DD-MM-YYYY}/{storeKey}/output_data/{analysis_id}/YYYY_MM_DD.csv         individual CSV
       {MM-YYYY}/{DD-MM-YYYY}/{storeKey}/output_data/YYYY_MM_DD_complete.csv              cumulative CSV

   Folder day = processing day (IST); individual CSV name = recording / capture day; complete CSV = processing day,
   one per store, merged with If-Match (a new day's file is rebuilt from the store's per-analysis CSVs).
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
* Decisions (CSV vocabulary unchanged): reliable ROI + confirmed litter -> `litter_detected`; nothing confirmed ->
  `clean`; region > 60 % covered by people / vehicles -> `view_blocked` (needs review); no region, or an unreliable
  one (confidence < 0.30 or area outside 3-95 %) -> `view_blocked` "... needs review" (never clean, no full-frame
  fallback). Detections are then listed "under review".
* Drawing (after inference, on a copy): dark royal-blue outline, 12 % light-blue fill, the excluded area washed grey,
  label "Monitored pavement (ROI)".
* `LDM_ROI=off` = the earlier full-frame service (kill switch; tests use it).
* Cost (CPU): ~12 s per video for the four segmentations.

## API

`POST /api/v1/analyze` (multipart/form-data)

| field | required | example |
|---|---|---|
| `video` | yes | `20261119_20261119163013_20261119163458_163015.mp4` (.mp4 .mov .avi .mkv .m4v .webm) |
| `recording_date` | yes | `2026-11-19` or `2026-11-19T16:30:13` |
| `store_id` | no | `STORE_KEY` from store_config.json |
| `camera_id` | no | `CAM_A` |

200 response (abridged):

```json
{"status": "completed", "video": "20261119_…_163015.mp4", "recording_days": ["2026-11-19"],
 "store": {"storeKey": "", "cartId": "", "storeName": "", "registered": false},
 "s3": [{"bucket": "yk-litter-detection-data", "key": "unassigned/2026_11_19.csv",
         "uri": "s3://yk-litter-detection-data/unassigned/2026_11_19.csv",
         "written": true, "added": 4, "duplicates": 0, "totalEntries": 8}],
 "entries": [{"capturedAt": "2026-11-19T16:30:41+05:30", "cameraId": "", "imageName": "…_s1.jpg",
              "litterClass": "", "confidenceScore": "", "detectionStatus": "clean", "remark": "…",
              "storeName": "", "sourceFile": "…_163015.mp4"}],
 "screenshots": [{"idx": 1, "outcome": "NO_LITTER", "counts": {…}, "detections": [ … ]}],
 "timings_ms": {"probe": …, "extract": …, "detect": …, "total": …, "request_total": …}}
```

Errors: 422 invalid input / no usable recording time / unreadable video (nothing stored), 413 too large,
409 existing S3 document malformed or foreign (left untouched), 503 S3 unavailable / no permission (nothing reported
as stored).

`POST /api/images` (multipart: `file` .jpg/.jpeg/.png/.webp/.bmp up to `LDM_MAX_IMAGE_MB`, `capture_date`
`YYYY-MM-DD` or `YYYY-MM-DDTHH:MM[:SS]`, optional `store_id`, `camera_id`) -> 201 `{job_id}`; poll
`GET /api/sampled/jobs/{job_id}` (same job as a video, `kind: "image"`, one frame).

`GET /api/v1/reports/complete.csv` -> `YYYY_MM_DD_complete.csv` (export date, India time): the rows of every store's
complete CSV of the day, same 11 columns. `GET /api/v1/health` -> model, ROI (model, loaded, mode), S3 target,
default store, `"database": null`. `GET /api/sampled/jobs/{id}/frames/{n}/original.jpg` -> the original screenshot (memory / S3).

## Environment

| variable | default | purpose |
|---|---|---|
| AWS credentials | standard chain | env (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`), `~/.aws` profile (`AWS_PROFILE`) or IAM role; `.env` is read if present |
| `AWS_REGION` | `ap-south-1` | |
| `LDM_S3_BUCKET` | `yk-litter-detection-data` | |
| `LDM_S3_PREFIX` | *(empty)* | root folder for the documents (tests used `_service_test/`) |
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
bucket (prefix-restricted). It never deletes.

## Transition (existing UI)

The existing app keeps working unchanged for testing. With `LDM_RESULTS_SOURCE=s3` its Results "Export CSV"
(`/api/results/document.csv`) is built from the S3 documents instead of the database.
