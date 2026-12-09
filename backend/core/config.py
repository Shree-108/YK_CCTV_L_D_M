"""Process-level configuration from environment variables (.env supported).

Secrets (admin token, SMTP, Telegram, webhook, RTSP credentials) are ONLY read
from the environment - never from source code or the database.
Runtime-tunable detection settings live in the database instead (see
``backend.core.settings``) so they can be edited from the admin panel.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_path(name: str, default: Path) -> Path:
    v = os.getenv(name)
    p = Path(v) if v else default
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer") from exc


@dataclass
class AppConfig:
    storage_dir: Path = field(default_factory=lambda: _env_path("LM_STORAGE_DIR", PROJECT_ROOT / "storage"))
    models_dir: Path = field(default_factory=lambda: _env_path("LM_MODELS_DIR", PROJECT_ROOT / "models"))
    dataset_dir: Path = field(default_factory=lambda: _env_path("LM_DATASET_DIR", PROJECT_ROOT / "dataset"))
    db_path: Path = field(default_factory=lambda: _env_path("LM_DB_PATH", PROJECT_ROOT / "storage" / "litter_monitor.db"))
    class_metadata_path: Path = field(
        default_factory=lambda: _env_path("LM_CLASS_METADATA", PROJECT_ROOT / "backend" / "core" / "class_metadata.json"))
    max_image_mb: int = field(default_factory=lambda: _env_int("MAX_IMAGE_UPLOAD_MB", 25))
    max_video_mb: int = field(default_factory=lambda: _env_int("MAX_VIDEO_UPLOAD_MB", 500))
    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
        if o.strip()])
    # Live RTSP cameras are opened at start-up only when explicitly enabled (a cloud server cannot reach the store NVR)
    start_cameras: bool = field(default_factory=lambda: os.getenv("LM_START_CAMERAS", "false").lower() == "true")
    # /docs, /redoc and /openapi.json are off unless explicitly enabled (keep them off on a public server)
    enable_api_docs: bool = field(default_factory=lambda: os.getenv("LM_ENABLE_API_DOCS", "false").lower() == "true")
    # /api/v1/* of the S3 service (backend/service/app.py) inside this app: analyse an s3_uri or an upload into S3.
    # ON by default; its model and S3 client load on the first /api/v1 request. LDM_S3_API=off leaves it out.
    s3_api: bool = field(default_factory=lambda: os.getenv("LDM_S3_API", "on").strip().lower() not in ("0", "off", "false"))
    # ai_garbage_detection import CSV (backend/services/garbage_export.py). OFF by default: when on, every finished
    # four-screenshot job / video analysis is also exported (a failed export never fails the analysis).
    garbage_export_mode: str = field(default_factory=lambda: os.getenv("LDM_GARBAGE_EXPORT", "off").strip().lower())
    store_config_path: Path = field(
        default_factory=lambda: _env_path("LDM_STORE_CONFIG", PROJECT_ROOT / "config" / "store_config.json"))
    garbage_export_dir: Path = field(default_factory=lambda: _env_path(
        "LDM_GARBAGE_EXPORT_DIR", PROJECT_ROOT / "storage" / "exports" / "ai_garbage_detection"))
    garbage_export_ledger: Path = field(default_factory=lambda: _env_path(
        "LDM_GARBAGE_EXPORT_LEDGER", PROJECT_ROOT / "storage" / "exports" / "ai_garbage_detection_ledger.db"))
    # MP4 container creation time as recording start. Off: the exports seen so far carry an encode time there.
    trust_container_time: bool = field(
        default_factory=lambda: os.getenv("LDM_TRUST_CONTAINER_TIME", "off").strip().lower() in ("on", "true"))
    # Automatic monitored region (backend/services/roi_service.py). "off" is a process-wide kill switch (tests use it);
    # the per-camera/global switch is settings.roi.enabled.
    roi_mode: str = field(default_factory=lambda: os.getenv("LDM_ROI", "on").strip().lower())
    roi_store_path: Path = field(
        default_factory=lambda: _env_path("LDM_ROI_STORE", PROJECT_ROOT / "config" / "camera_roi.json"))
    # S3 upload of finished four-screenshot jobs (backend/services/s3_sync.py). OFF by default; credentials and bucket
    # come from .env (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION, LDM_S3_BUCKET).
    s3_upload_mode: str = field(default_factory=lambda: os.getenv("LDM_S3_UPLOAD", "off").strip().lower())
    # Voice Analytics module (backend/voice/): a separate VIMS service (yatrikart-vims) on loopback. The browser never
    # talks to it; /api/voice/* forwards server-side and adds the key. VOICE_API_KEY is a secret: environment only.
    voice_api_url: str = field(default_factory=lambda: os.getenv("VOICE_API_URL", "http://127.0.0.1:8765").rstrip("/"))
    voice_api_key: str = field(default_factory=lambda: os.getenv("VOICE_API_KEY", ""), repr=False)
    voice_timeout_s: int = field(default_factory=lambda: _env_int("VOICE_API_TIMEOUT_S", 30))
    voice_default_store: str = field(default_factory=lambda: os.getenv("VOICE_DEFAULT_STORE", "store_demo_001"))

    @property
    def voice_uploads_dir(self) -> Path:
        """Temporary copies of voice uploads while they are forwarded to VIMS (deleted right after)."""
        return self.storage_dir / "voice_uploads"

    @property
    def garbage_export_enabled(self) -> bool:
        return self.garbage_export_mode == "on"

    @property
    def s3_upload_enabled(self) -> bool:
        return self.s3_upload_mode == "on"

    def __post_init__(self) -> None:
        if self.s3_upload_mode not in ("off", "on"):
            raise ValueError(f"LDM_S3_UPLOAD must be 'off' or 'on' (got {self.s3_upload_mode!r})")
        if self.garbage_export_mode not in ("off", "on"):
            raise ValueError(f"LDM_GARBAGE_EXPORT must be 'off' or 'on' (got {self.garbage_export_mode!r})")
        if self.roi_mode not in ("off", "on"):
            raise ValueError(f"LDM_ROI must be 'off' or 'on' (got {self.roi_mode!r})")

    @property
    def alerts_dir(self) -> Path:
        return self.storage_dir / "alerts"

    @property
    def videos_dir(self) -> Path:
        return self.storage_dir / "videos"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def hard_examples_dir(self) -> Path:
        return self.storage_dir / "hard_examples"

    @property
    def media_dir(self) -> Path:
        """Uploaded videos kept for the four-screenshot analysis (unlike uploads/, which is temporary)."""
        return self.storage_dir / "media"

    @property
    def sampled_dir(self) -> Path:
        """Per-job outputs of the four-screenshot analysis: frames/, annotated/, reports/."""
        return self.storage_dir / "sampled"

    @property
    def yolo_models_dir(self) -> Path:
        return self.models_dir / "litter_yolo"

    def ensure_dirs(self) -> None:
        for d in (self.storage_dir, self.alerts_dir, self.videos_dir, self.uploads_dir, self.media_dir, self.sampled_dir,
                  self.hard_examples_dir, self.yolo_models_dir, self.db_path.parent):
            d.mkdir(parents=True, exist_ok=True)
