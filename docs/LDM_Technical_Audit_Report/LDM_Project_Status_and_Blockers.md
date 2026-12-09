# LDM Project Status and Blockers

**Audit date:** 2026-10-24. **Repository state:** branch `security/step1-local-only`, HEAD `85e365c`, with security Step 4 uncommitted (30 modified files and 9 untracked paths).

**Overall:** **Ready for a controlled demonstration; not ready for a pilot or production.** The handover verdict (`handover/README.md`, 2026-10-12) is still accurate. Security work since then has not changed the model, data or CCTV position.

## 1. Module status

| Module | Current status | Evidence | Completed | Pending | Blocker | Dependency | Next action | Acceptance criteria |
|---|---|---|---|---|---|---|---|---|
| Image detection | VERIFIED IMPLEMENTED | `POST /api/detect/image`; smoke 18/18 | Upload, ROI crop, filters, confirmation, alerts | — | — | — | Keep | — |
| Video detection | VERIFIED IMPLEMENTED (one defect) | `pipeline.detect_video`; phase9 results | Sampling, reuse, tracking, annotated MP4, JSON | Show truncation over 3600 s (D-06) | — | Dev | Surface truncation in the UI | A17b passes |
| Active model v3 | Checkpoint VERIFIED; accuracy UNKNOWN | `v3_store_cctv/best.pt` SHA verified; val metrics only | Trained, registered, backed up | Independent evaluation; fix FP D-07 | No labelled test set | Data team | Label an independent test set; run `/api/evaluations` | Agreed precision/recall; 0 FPs on clean pavement |
| Dataset v4 | BLOCKED | 215 images, 0 labels (`gap_report.md`) | Extraction, import, dedup, split and validation tools | Annotation; hard negatives; night footage | No annotation effort assigned | Annotators | Annotate `real_priority1` (46), then the rest | Gap report targets met |
| v4 training | PLANNED / BLOCKED | `docs/LDM_FINETUNE_PLAN.md` (NOT RUN) | Plan | Training on GPU | Dataset; no GPU | GPU access | Colab/GPU PC after labelling | Beats v3 on the test set |
| Reproducibility of v3 | NOT FOUND | `cctv_store_v2` images and run folder absent | Weights + args + results | Archive the data and run | Data on another PC | Owner of the training PC | Recover and archive with checksums | Rebuild possible |
| Real CCTV footage | PARTIAL | Store clips 640×368; 1 camera, daytime | Some clips | Pavement view, night, other days | Camera view and access | Site / CCTV admin | Confirm a camera covering the pavement | ≥ 8 independent sessions |
| Pavement ROI | NOT CONFIGURED | 0 cameras, 0 settings rows | ROI editor and include/exclude logic | Draw the ROI and exclude zones | Footage of the target view | Operator | Save the ROI per camera | ROI saved; no detections from shelves |
| KVMS export ingest | PARTIALLY IMPLEMENTED | `ingest/export_folder.py`; phase9 evidence | Watcher, dedup, retry, summaries | Real KVMS export test | No sample export | CCTV admin | Obtain an export | Real export processed |
| Live RTSP | CONFIGURED BUT UNVERIFIED / BLOCKED | `backend/cameras/*`; C12 BLOCKED | Config, test, workers, reconnect | Connection to the NVR | Authorised access, network path, RTSP details | CCTV admin / CP PLUS | Answer the §10.4 questions in the full report | Stream online 24 h with reconnects |
| Scheduled screenshots | CONFIGURED BUT UNVERIFIED | `scheduler.py`; tests skipped | Random interval, isolation, recovery | Real NVR test; gate on `LM_START_CAMERAS` | Same as live | Dev / CCTV admin | Gate the scheduler; test after access | Captures succeed for 48 h |
| Notifications | CONFIGURED BUT UNVERIFIED | `notifier.py` | Email/webhook/Telegram code | Delivery test; retry/persistence; `notified` flag | Channel not chosen | Owner | Choose a channel; test | Alert received ≤ 1 min |
| Dashboard | VERIFIED IMPLEMENTED | `frontend/features/*`, no mocks | 20 pages | Remove duplicates; UTC display | — | Dev | Tidy navigation | — |
| Authentication / roles | PARTIAL | Steps 1–3 committed; Step 4 uncommitted | Local-only, login, sessions, roles, CSP | Commit Step 4; enable login; fix the start/ingest scripts under login | Review/approval | Owner | Review and commit | Clean clone has Step 4; tests pass |
| Evidence storage | VERIFIED IMPLEMENTED (no retention) | `storage/alerts/...` | Snapshot, crop, JSON | Retention; clip evidence (none) | Policy not agreed | Owner | Agree the retention period | Cleanup job running |
| Backups | PARTIAL | `deploy/backup-ldm.ps1` | DB, alerts, captures, models | `auth.db`; off-PC copy; restore test | — | Ops | Extend the script | Restore drill passes |
| Monitoring | PARTIAL | `monitoring/ldm_monitor.py` | Weekly read-only report | Live health alerting | — | Ops | Schedule a weekly run | Report generated weekly |
| Tests | PARTIAL | 188 passed / 38 skipped | Unit, security, ingest | Enable the 38 model tests on v3 | Fixture points at missing v1 | Dev | Fix `tests/conftest.py` | 0 skipped |
| PC / hardware | PARTIAL | i3 2C/4T, 7.8 GB, no GPU | Demo runs | GPU for training/live | Budget/decision | Owner | Decide the deployment PC | Meets latency targets |
| Documentation | PARTIAL (stale items) | README, handover, STEP3 status | Extensive docs | Update for v3, login, test counts | — | Dev | Refresh the docs | Docs match the code |

## 2. Blockers (ranked)

| # | Blocker | Impact | Owner (assumed) | Unblocking action |
|---|---|---|---|---|
| B1 | No independent labelled test set | Accuracy unknown; cannot approve a pilot | Data/annotation | Label ≥ 8 independent sessions |
| B2 | 0 of 215 v4 frames annotated | No retraining; FPs unaddressed | Annotation | Start with the 46-image batch |
| B3 | No authorised CCTV access or details | No live/scheduled operation; KVMS format unknown | Authorised CCTV/IT representative, CP PLUS | Provide model/firmware, RTSP, channel, network, view-only account, sample export |
| B4 | Pavement not confirmed in view; ROI unset | Detections not limited to the target area | Site + operator | Confirm the camera coverage; draw the ROI |
| B5 | No GPU | Retraining impractical; slow live processing | Owner | Colab or a GPU PC |
| B6 | Security Step 4 uncommitted | Work at risk; inconsistent clones | Developer/owner | Review and commit |
| B7 | No retention policy | Unbounded storage of CCTV evidence | Owner | Agree the policy; implement cleanup |

## 3. Known defects (from `handover/DEFECTS_AND_BLOCKERS.md` and this audit)

| ID | Defect | Severity | Status |
|---|---|---|---|
| D-06 | Videos longer than 3600 s are truncated silently | Medium | Open |
| D-07 | Shoe sole confirmed as `plastic_piece` (0.63) | Medium | Open (model) |
| D-08 | Read endpoints have no login (default) | Medium | Partly addressed by uncommitted Step 4; login still off by default |
| AUD-1 | `cup`, `newspaper`, `plastic_piece` missing from `class_metadata.json` | Low | New (audit) |
| AUD-2 | Scheduler runs even when `LM_START_CAMERAS=false` | Low | New (audit) |
| AUD-3 | `start-ldm.ps1` and `ingest/export_folder.py` break when login is on | Medium | New (audit, inferred from code) |
| AUD-4 | `alerts.notified`, `confirmed_objects.state` and `last_seen_ts` are never updated | Low | New (audit) |
| AUD-5 | Operator "false_positive" marks are not fed into hard examples | Low | New (audit) |
| AUD-6 | A serial-like device identifier appears in `docs/LIVE_CCTV_SETUP.md` | Low | New (audit); remove it |
| AUD-7 | The README overstates subprocess isolation and is stale on model/login/tests | Low | New (audit) |
| AUD-8 | `backup-ldm.ps1` omits `storage/auth.db` | Low | New (audit) |

## 4. Next actions (two-week plan, recommended)
1. Review and commit security Step 4, and update the README, handover docs and STEP3 status line.
2. Send the CCTV information request (full report §10.4) to the authorised CCTV/IT representative.
3. Start annotating `annotation_batches/real_priority1`, and decide on the independent test sessions.
4. Fix the test fixtures to use v3, add the missing class metadata, and gate the scheduler on `LM_START_CAMERAS`.
5. Choose a notification channel and test delivery.
6. Agree a retention period and a backup routine (including `auth.db`).
