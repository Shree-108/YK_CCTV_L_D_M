# Voice Analytics module (POC)

Finds customer product requests in CCTV audio, decides whether each request was fulfilled, and turns that into
inventory-demand alerts and weekly analytics. It is a separate module: litter detection code, models, settings and
database are not touched, and the litter pages work the same whether or not the voice service is running.

> **Status: proof of concept.** No accuracy has been measured on real store audio. Every threshold is a
> placeholder to be tuned on labelled recordings. Demo recordings are synthetic (text-to-speech) and are labelled
> "demo" everywhere in the UI; they are never presented as real analysis.

## Architecture

```text
Browser ── /ldm/voice/* pages (Next.js) ── /ldm-api/api/voice/* ──> LDM API (backend/api/routes_voice.py)
                                                                       │  adds X-API-Key (server side only)
                                                                       ▼
                                          VIMS service (yatrikart-vims, 127.0.0.1:8765, own SQLite DB + job worker)
 extract (FFmpeg) → standardize → quality → VAD → denoise → normalize → overlap → diarize → ASR → retry
   → roles → conversations → extraction → catalog match → verification + fulfilment → notifications
```

* **LDM side** (this repo): `backend/voice/client.py` (HTTP client), `backend/api/routes_voice.py` (`/api/voice/*`),
  `frontend/features/voice/*` + `app/voice/*` (5 pages, sidebar group "Voice Analytics"), `frontend/api/voice*.ts`,
  `frontend/lib/voice.ts`. No LDM database tables were added or changed.
* **VIMS side** (`../YK_CCTV_Audio_Transcribe_Project/yatrikart-vims`): the pipeline, its database (Alembic
  migrations, additive), configuration (`config/settings.yaml`) and its own tests.

## Pages

| Page | What it shows |
|---|---|
| Audio/Video Analysis | Upload (audio or video, FFmpeg extracts the audio), per-stage progress and errors, retry / cancel |
| Conversations | Timestamped transcript (original script), per-speaker view (S1, S2 … per recording), roles (customer / shopkeeper / unknown), product conversations with extracted product, brand, variant, quantity, intent, fulfilment and evidence clips |
| Product Requests | One row per customer request: FULFILLED / NOT_FULFILLED / UNKNOWN with confidence, reason and evidence time; filters; CSV export |
| Notifications | "Request not fulfilled" (one per recording + product), "High weekly unfulfilled demand" (one per product + ISO week, count refreshed), stock-check alerts |
| Weekly Analytics | Totals, fulfilled / not fulfilled / unknown, per-day or per-week series, product × period frequency, products at or above the weekly threshold, estimated customers |

## Fulfilment rules (VIMS `src/vims/inventory/fulfillment.py`)

* **NOT_FULFILLED**: the shopkeeper confidently said "not available" (or "comes later"). An offered alternative does
  not fulfil the *requested* item.
* **FULFILLED**: "available" **and** purchase evidence afterwards: payment talk ("kitna hua", "paise", "UPI"),
  customer acceptance ("theek hai de do", "pack kar do"), or a price stated after a "give me" request.
* **UNKNOWN**: everything else, including "available" with no purchase heard, a customer declining, ambiguous replies
  (two customers at once), low speech / role confidence, contradictions.

Customer counts are estimates: speaker ids are per recording only (no voiceprints are stored), so the same person in
two recordings counts twice.

## Running it

1. Start VIMS (see its README): `VIMS_API_KEY=<long random string>`, then
   `.venv\Scripts\python -m uvicorn vims.api.main:create_app --factory --host 127.0.0.1 --port 8765`
   with `VIMS_API__EMBEDDED_WORKER=true` (or run `scripts/run_worker.py` separately).
2. In this repo's `.env`: `VOICE_API_URL=http://127.0.0.1:8765` and `VOICE_API_KEY=<the same key>`.
3. Start LDM as usual (`deploy\start-ldm.cmd`). The pages are under **Voice Analytics** in the sidebar.

If VIMS is not running or the key is not set, the voice pages show "Voice analytics service unavailable" and the
rest of the app is unaffected. `GET /api/voice/status` reports the state (always HTTP 200).

## Access control and retention

* Same model as the rest of LDM after the login removal: no sign-in; network-level restriction (Nginx), plus the
  cross-site write check (`backend/api/origin_check.py`) on uploads, retries and notification updates.
* The VIMS API key lives only in `.env` on the server; the browser never receives it. VIMS listens on loopback.
* Uploads are streamed to `storage/voice_uploads/` (type and size checked), forwarded, then deleted; VIMS keeps the
  only copy. VIMS deletes audio older than `retention.retention_days` (30) when its worker runs with `--retention`
  (manual by design); transcripts and results are kept. Transcripts are redacted in logs.

## Configuration

| Variable (LDM `.env`) | Default | Meaning |
|---|---|---|
| `VOICE_API_URL` | `http://127.0.0.1:8765` | VIMS address |
| `VOICE_API_KEY` | empty (module off) | must equal VIMS `VIMS_API_KEY` |
| `VOICE_API_TIMEOUT_S` | 30 | per request (uploads: 10 min) |
| `VOICE_DEFAULT_STORE` | `store_demo_001` | store pre-selected in the pages |

Thresholds (VIMS `config/settings.yaml`, override with `VIMS_<SECTION>__<KEY>`): `fulfillment.*` (min confidence,
purchase window, weekly alert threshold, high-demand threshold), `thresholds.*`, `chunking.*` (window 600 s,
overlap 30 s for long recordings), and the ASR / diarization / extraction providers (`asr.backend`,
`diarization.backend`, `extraction.backend`).

## Tests

* LDM: `python -m pytest tests/test_voice_routes.py` (fake VIMS; forwarding, key handling, id validation, uploads,
  error mapping) and `npm run test:frontend` (`frontend/tests/voice.test.mjs`).
* VIMS: `python -m pytest` in `yatrikart-vims` (Hindi / Hinglish / Devanagari handling, speaker attribution,
  product extraction and keys, fulfilment rules, chunking with overlap, weekly aggregation, duplicate prevention).
