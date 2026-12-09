# LDM Testing and Validation Plan

**Audit date:** 2026-10-24.

**Rule:** a test is marked **PASS** only where recorded evidence exists. No tests were executed during this audit.

Evidence sources:
- `handover/UAT_REPORT.md`, `handover/TEST_CASES.md` (61 cases, 2026-10-12)
- `handover/evidence/*`
- `docs/security/STEP4_REPORT.md` (latest automated run, covering uncommitted work)

## 1. Current automated test evidence

| Suite | Latest reported result | Source | Caveat |
|---|---|---|---|
| Backend pytest (`tests/`, 176 test functions; more with parametrisation) | 188 passed, 0 failed, 38 skipped | `docs/security/STEP4_REPORT.md` | Includes uncommitted Step 4 code. Not re-run in this audit. |
| Frontend unit tests (`frontend/tests/*.test.mjs`) | 11 passed | same | Untracked files |
| Always-skipped tests | 38 | `tests/conftest.py` L13 needs the missing v1 `best.pt` and test images | **The integration, scheduler, lab API, capture-fault and ROI-upload paths are not exercised against the active v3 model** |
| App smoke checks | 18/18 | `handover/evidence/uat_app/app_smoke_18_checks.txt` | 2026-10-12 |
| App extra checks | 4/5 (A17b FAIL: video truncation not visible to the user) | `app_extra_checks.txt` | Open defect D-06 |
| Older counts | 43/38, 48/38, "38 tests" | phase8 evidence, UAT report, README | Superseded |

**Priority fix:** point the model-dependent fixtures at `models/litter_yolo/v3_store_cctv/best.pt`, or ship a small test model, so that those 38 tests run.

## 2. Test matrix

Status key:
- **PASS:** evidence exists that it passed.
- **FAIL:** evidence exists that it failed.
- **BLOCKED:** cannot be run yet.
- **NOT TESTED:** no evidence either way.
- **UNIT-COVERED:** an automated unit test exists but the real-world condition was not tested.

| # | Test | Objective | Procedure | Expected result | Actual / evidence | Status |
|---|---|---|---|---|---|---|
| T01 | Valid video input | End-to-end video job | Upload a store MP4 via `/detect/video` | Job done; annotated.mp4 + JSON; alerts for litter | Smoke checks ("video done in 3 s"); phase9 ingest results | PASS |
| T02 | Invalid / corrupted video | Graceful rejection | Upload a truncated or renamed non-video file | 400/415, no crash | Smoke checks 415/400 cases; ingest dry run flagged 1 corrupt file | PASS |
| T03 | Empty / blank frames | Skip unusable frames | Feed blank/green frames to the scheduler grabber | Frame rejected, no inference | `tests/test_capture_faults.py` (unusable frames) | UNIT-COVERED (tests skipped without a model) |
| T04 | Low-light footage | Detection at dusk/night | Real dusk/night clips with labelled litter | Recall within the agreed target | M08 used a *synthetically darkened* image (0.79 conf); real night/IR (M14) not tested | NOT TESTED (real) |
| T05 | Different camera angles | Generalisation | Footage from a second camera/angle | Comparable precision/recall | Only one store camera available | BLOCKED |
| T06 | Small litter objects | Small-object recall | Labelled far-pavement litter at native resolution | Detected or UNCERTAIN, not silently missed | No labelled set; tiling unit-tested | NOT TESTED |
| T07 | Multiple litter items | Separate tracks and alerts | Clip with ≥ 3 items | One alert per item | Phase9 60 s clip: 6 confirmed objects (not human-verified) | NOT TESTED (unverified) |
| T08 | Non-litter objects (shoes, bags, people) | False-positive control | People/motorbike scenes | No confirmed alert | **M04: shoe sole confirmed as plastic_piece 0.63** | FAIL (defect D-07) |
| T09 | Shop products / display bottles | Exclusion | Scene with fridge products; exclude zones drawn | No alerts from the shelf area | M01/M02 fridge scenes alerted on genuine litter only; exclude zones never configured | PARTIAL / NOT TESTED with zones |
| T10 | Vehicles, tyres | Exclusion | Scenes with cars/tyres in the ROI | No alerts | M03: candidate plastic_piece 0.56 (not confirmed); distractor suppression inactive | NOT TESTED (systematic) |
| T11 | Clean pavement | False-alarm rate | 1 h of clean pavement | 0 alerts | M13 not tested | NOT TESTED |
| T12 | Network disconnection (ingest) | Resilience | Stop the API during ingest | Clip stays pending; processed on the next run | phase9 run3 + ingest.log | PASS |
| T13 | Camera stream failure | Reconnect | Kill the RTSP source | Backoff 1→30 s, recovery, no API hang | `test_capture_faults.py`, `test_integration.py` (reconnect/isolation) | UNIT-COVERED (no real NVR) |
| T14 | Model file missing | Clear failure | Remove/rename best.pt | Start script fails with a message; API health reports no model | `start-ldm.ps1` check; smoke checks 503 case | PASS (scripted) |
| T15 | Storage failure | Alert still recorded | Make the alerts dir read-only | OSError logged; alert kept | Code path only (`alerts/manager.py`) | NOT TESTED |
| T16 | Backend failure | UI behaviour | Stop the API with the UI open | "Backend offline" state; reconnect | Not recorded | NOT TESTED |
| T17 | Long-duration video | Stability, cap | 60–90 min recording | Processed; truncation at 3600 s visible to the user | A17b FAIL (truncation silent) | FAIL (D-06) |
| T18 | Duplicate detections | One alert per object | Static litter for 5 min | 1 alert, occurrences > 1 | `test_units.py`, `test_integration.py` (dedup) | UNIT-COVERED |
| T19 | Unauthorised access (remote) | Local-only | Request from another host | 403 | `tests/test_local_only.py` (8 tests) | PASS (automated) |
| T20 | Unauthorised access (roles) | Role enforcement | Viewer calls an operator/admin route with login on | 401/403 | `tests/test_authz.py` (44 tests, **uncommitted**) | PASS (automated, uncommitted code) |
| T21 | Admin token missing | Safe default | Call an admin route with no token configured | 503 | Smoke checks | PASS |
| T22 | Upload size limits | DoS guard | Upload > 25 MB image / > 500 MB video | 413 | `deps.py`; smoke checks | PASS |
| T23 | Path traversal | File safety | Request a snapshot with `../` | 404/400 | Containment checks in `routes.py` | NOT TESTED (explicitly) |
| T24 | Notification delivery | Alert reaches the admin | Configure SMTP/Telegram; trigger HIGH alert | Message received with crop | `test_capture_faults.py` "notifier records delivery only on success" (mocked) | NOT TESTED (real) |
| T25 | Live RTSP to CP PLUS NVR | Live integration | Authorised credentials and channel | Stream online; detections | — | BLOCKED (C12) |
| T26 | Real KVMS export ingest | Export compatibility | Ingest a genuine KVMS export | Parsed camera/time; processed | — | BLOCKED |
| T27 | Independent accuracy | Real precision/recall/mAP | Evaluate v3 on a labelled independent test set via `/api/evaluations` | Meets agreed targets | No test set (M15, R2, R3) | BLOCKED |
| T28 | Restart recovery | Interrupted jobs | Kill the API mid-job | Job marked failed; scheduler recovers | `test_scheduler.py` (restart recovery) | UNIT-COVERED |
| T29 | Backup and restore | Recoverability | Run `backup-ldm.ps1`, restore to a clean folder | App starts with data | Backup script exists; restore not recorded; `auth.db` not included | NOT TESTED |

## 3. Model validation protocol *(recommendation)*
1. **Data:** label at least 8 independent sessions (different days, times and weather; ideally ≥ 2 camera views). Keep them out of training with `split_lock`. Include clean-pavement and hard-negative footage.
2. **Metrics:**
   - per-class precision, recall and mAP@0.5 / 0.5:0.95
   - confirmed-alert precision (event level)
   - false alerts per hour on clean pavement
   - latency per frame and per event
3. **Tools:**
   - `POST /api/evaluations` (threshold sweep, size buckets, hard examples)
   - `monitoring/ldm_monitor.py` for operational precision, once ≥ 20 alerts are reviewed
4. **Acceptance:** to be agreed with the business owner. A suggested starting point: event precision ≥ 0.80, recall ≥ 0.70, 0 false alerts in 1 h of clean pavement.
5. **Never** report training/validation metrics as test performance.

## 4. Acceptance criteria for a pilot *(recommendations)*
- T25/T26 pass with authorised access.
- T27 meets the agreed accuracy.
- T08/T11 show an acceptable false-alarm rate.
- T17 truncation is visible to the user.
- T24 delivery is proven.
- T29 restore is proven.
- The 38 skipped tests are enabled and passing.
- Security Step 4 is committed, with login enabled for multi-user use.
