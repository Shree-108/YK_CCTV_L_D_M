"""Owner brief 2026-12-08: detection works on every image and video (night CCTV included).

enhance.py (poor pictures improved, good ones untouched), moments.py (about one moment per second, up to 12, damaged
frames never used), overlay.py (camera text is never litter), validation.py (low-quality persistence threshold).
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.detection.types import CONFIRMED, Detection
from backend.service import enhance, moments, overlay
from backend.service import validation as val


def street(seed: int = 0, w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (90, 110, 130), np.uint8)
    for x in range(0, w, 40):                                  # paving joints: real texture and edges
        cv2.line(img, (x, h // 3), (x, h), (60, 70, 80), 2)
    for y in range(h // 3, h, 30):
        cv2.line(img, (0, y), (w, y), (60, 70, 80), 2)
    cv2.rectangle(img, (0, 0), (w, h // 3), (40, 80, 160), -1)
    return np.clip(img + rng.normal(0, 7, img.shape), 0, 255).astype(np.uint8)


def night(img: np.ndarray) -> np.ndarray:
    g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) * 0.35).astype(np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(g, (0, 0), 2.0), cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------- enhance
def test_good_picture_is_left_untouched():
    img = street()
    img[:] = np.clip(img.astype(np.int16) * 1.3, 0, 255).astype(np.uint8)
    out, q = enhance.enhance(img)
    if not q.low:
        assert out is img


def test_dark_grey_picture_is_brightened_and_flagged():
    img = night(street())
    out, q = enhance.enhance(img)
    assert q.low and {"dark", "grey"} <= set(q.reasons)
    assert out is not img and out.shape == img.shape
    assert float(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()) > float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) + 25
    assert np.array_equal(out[..., 0], out[..., 1])           # grey stays grey (no false colour)


# ---------------------------------------------------------------- moments
@pytest.mark.parametrize("frames,fps,want", [(5, 10.0, 1), (40, 5.0, 8), (900, 15.0, 12), (1, 25.0, 1)])
def test_about_one_moment_per_second_up_to_twelve(frames, fps, want):
    assert moments.moment_count(frames, fps) == want
    parts = moments.plan(frames, fps)
    assert len(parts) == want and parts[0][0] == 0 and parts[-1][1] == frames - 1
    assert all(lo <= c <= hi for lo, hi, cs in parts for c in cs)


def test_damaged_frames_are_never_used(make_video, tmp_path):
    good = street()
    grey = np.full_like(good, 128)                             # decoder grey fill
    v = make_video([grey, good, grey, good], repeat=5, fps=5.0, name="mix.mp4")
    out = moments.extract_moments(v, 5.0, 20, tmp_path / "f", "mix")
    assert out and all((5 <= e.frame < 10) or (15 <= e.frame < 20) for e in out)
    assert [e.sample.idx for e in out] == list(range(1, len(out) + 1))


def test_a_video_without_any_usable_frame_is_unreadable(make_video, tmp_path):
    v = make_video([np.full((360, 640, 3), 128, np.uint8)] * 2, repeat=5, fps=5.0, name="grey.mp4")
    with pytest.raises(moments.Unreadable):
        moments.extract_moments(v, 5.0, 10, tmp_path / "f", "grey")


# ---------------------------------------------------------------- overlay
def test_camera_text_is_found_and_litter_is_not():
    img = night(street())
    h, w = img.shape[:2]
    cv2.putText(img, "Camera 08", (w - 200, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "2026-12-08 21:14:05", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(img, (320, 250), 9, (230, 230, 230), -1)       # a bright piece of litter on the pavement
    rows = overlay.find(img)
    assert any(r[1] > h * 0.8 and r[0] > w * 0.5 for r in rows)          # "Camera 08" bottom right
    assert any(r[3] < h * 0.2 for r in rows)                              # time stamp top left
    assert overlay.inside([w - 180, h - 40, w - 100, h - 15], rows)
    assert not overlay.inside([310, 240, 330, 260], rows)


# ---------------------------------------------------------------- validation
def _det(bbox, conf):
    return Detection(list(map(float, bbox)), 0, "food_wrapper", conf)


def test_low_quality_needs_a_second_moment_for_a_low_score():
    rules = val.Rules(people_check=False)
    img = street()
    a = val.Picture(1, img, [_det([300, 250, 320, 266], 0.33)], low_quality=True)
    b = val.Picture(2, img, [_det([301, 250, 321, 266], 0.30)], low_quality=True)
    val.validate([a, b], rules)
    assert a.dets[0].status == CONFIRMED and b.dets[0].status == CONFIRMED
    alone = val.Picture(1, img, [_det([300, 250, 320, 266], 0.33)], low_quality=True)
    val.validate([alone], rules)                                # one picture alone: 0.33 is not enough
    assert alone.dets[0].status != CONFIRMED
    day = [val.Picture(i, img, [_det([300, 250, 320, 266], 0.33)]) for i in (1, 2)]
    val.validate(day, rules)                                    # a good picture keeps the 0.40 rule
    assert all(p.dets[0].status != CONFIRMED for p in day)


def test_box_on_camera_text_is_rejected():
    img = street()
    p = val.Picture(1, img, [_det([500, 320, 600, 345], 0.9)], overlays=[(480, 310, 630, 350)])
    val.validate([p], val.Rules(people_check=False))
    assert p.dets[0].reason == val.OVERLAY and p.validated == []
