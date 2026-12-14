"""Invalid pictures (owner request 2026-12-10): covered lens, too blurred, too dark, too bright -> INVALID, never clean."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.service import picture_check as pc

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _check_on(monkeypatch):
    monkeypatch.setenv("LDM_PICTURE_CHECK", "on")


def scene(seed: int = 0) -> np.ndarray:
    """A synthetic street view: pavement tiles, a kerb, a door and some objects (real structure)."""
    rng = np.random.default_rng(seed)
    img = np.full((720, 1280, 3), (150, 155, 160), np.uint8)
    for x in range(0, 1280, 80):
        cv2.line(img, (x, 360), (x - 200, 720), (110, 110, 115), 3)
    for y in range(400, 720, 60):
        cv2.line(img, (0, y), (1280, y), (110, 110, 115), 3)
    cv2.rectangle(img, (0, 0), (1280, 340), (90, 120, 160), -1)
    cv2.rectangle(img, (500, 60), (700, 340), (40, 60, 90), -1)
    cv2.line(img, (0, 350), (1280, 350), (230, 230, 230), 8)
    for _ in range(12):
        x, y = int(rng.integers(50, 1200)), int(rng.integers(420, 680))
        cv2.rectangle(img, (x, y), (x + 30, y + 18), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def covered_lens(seed: int = 0) -> np.ndarray:
    """A finger over the lens: a smooth reddish glow plus sensor noise and JPEG blocks (as in the reported upload)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:720, 0:1280].astype(np.float32)
    glow = 1 - 0.25 * (((xx - 640) / 640) ** 2 + ((yy - 360) / 360) ** 2)
    img = np.stack([95 * glow, 100 * glow, 175 * glow], -1) + rng.normal(0, 14, (720, 1280, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_COLOR)


def test_covered_lens_is_blocked():
    bad = pc.check(covered_lens())
    assert bad is not None and bad.code == "BLOCKED"
    assert bad.error.startswith("invalid image - ") and "covered" in bad.error


@pytest.mark.parametrize("make,code", [
    (lambda s: cv2.GaussianBlur(s, (0, 0), 25), "BLURRY"),
    (lambda s: (s * 0.08).astype(np.uint8), "TOO_DARK"),
    (lambda s: cv2.convertScaleAbs(s, alpha=0.08, beta=238), "TOO_BRIGHT"),
])
def test_unusable_pictures_are_invalid(make, code):
    bad = pc.check(make(scene()))
    assert bad is not None and bad.code == code


def test_clear_scene_is_valid():
    assert pc.check(scene()) is None


@pytest.mark.parametrize("p", sorted((ROOT / "test_images").glob("*.jpg")) + sorted((ROOT / "test_images").glob("*.png")))
def test_real_store_pictures_are_valid(p):
    img = cv2.imread(str(p))
    assert img is not None and pc.check(img) is None, pc.measure(img)


def test_hand_drawn_flat_scene_is_not_a_real_view():
    """Why conftest switches the check off for older tests: their drawings have almost no visible structure."""
    from tests.test_night_detection import night, street
    assert pc.check(night(street())) is not None


def test_switch_off(monkeypatch):
    monkeypatch.setenv("LDM_PICTURE_CHECK", "off")
    assert pc.check(covered_lens()) is None


def test_valid_image_still_judged(tmp_path):
    from tests.test_service_roi import run_image
    a, eng = run_image(tmp_path, [(100, 500, 150, 540, 0.9)], frame=scene())
    assert eng.seen and a.screenshots[0]["outcome"] in ("LITTER_DETECTED", "NO_LITTER_DETECTED")


def test_invalid_image_is_never_clean_and_not_detected(tmp_path):
    """Image analysis: an INVALID picture -> ERROR screenshot (invalid_image), view_blocked entry, detector not run."""
    from tests.test_service_roi import run_image
    a, eng = run_image(tmp_path, [(100, 250, 150, 300, 0.9)], frame=covered_lens())
    assert a.entries and a.screenshots
    assert not eng.seen                                    # never sent to the detector
    (shot,) = a.screenshots
    assert shot["outcome"] == "ERROR" and shot["error_type"] == "invalid_image" and shot["invalid_reason"] == "BLOCKED"
    (e,) = a.entries
    assert e["detectionStatus"] == "view_blocked" and "invalid image - " in e["remark"]
    assert a.images[1] and a.originals[1]                  # the tagged picture and the original are kept


def test_covered_video_moments_are_invalid_never_clean(make_video, tmp_path):
    """Video analysis: moments of a covered camera are ERROR (invalid_image) / view_blocked, never clean."""
    from tests.test_service_roi import run
    frame = cv2.resize(covered_lens(), (640, 360))
    a, eng = run(make_video, tmp_path, [(100, 250, 150, 300, 0.9)], frame=frame)
    assert a.screenshots and not eng.seen
    assert {s["outcome"] for s in a.screenshots} == {"ERROR"}
    assert {s.get("error_type") for s in a.screenshots} <= {"invalid_image", "unreadable_frame"}
    assert all(e["detectionStatus"] == "view_blocked" for e in a.entries)
