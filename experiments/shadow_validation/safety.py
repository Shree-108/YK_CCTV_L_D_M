"""Genuine-litter safety check of the object validation (no detector involved).

Every verified litter box of dataset/exp_aug100 (1,864 boxes, mostly tiny wrappers on pavement; generated scenes,
not real CCTV) is assessed as if the detector had found it - in the original image and with synthetic shadows cast
over it (hard and soft edges, full and partial cover, bluish daylight-shadow tint and neutral artificial shadow).
A box the validation rejects here would be a genuine litter object lost.

    python -m experiments.shadow_validation.safety [--limit N]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from backend.core.settings import merged_settings
from backend.detection.object_validation import assess

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "dataset" / "exp_aug100"


def boxes(img_path: Path, shape: tuple[int, int]) -> list[list[float]]:
    H, W = shape
    lab = DS / "labels" / "train" / (img_path.stem + ".txt")
    out = []
    for line in lab.read_text().split("\n"):
        if line.strip():
            _, x, y, w, h = map(float, line.split())
            out.append([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
    return out


def cast_shadow(img: np.ndarray, box: list[float], mode: str, rng: np.random.Generator) -> np.ndarray:
    """A shadow polygon with a random straight edge through/near the box; darkening 0.35-0.6; tinted or neutral."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ang = rng.uniform(0, np.pi)
    nx, ny = np.cos(ang), np.sin(ang)
    off = {"full": -max(x2 - x1, y2 - y1) * 2, "partial": 0.0, "edge_near": max(x2 - x1, y2 - y1) * 1.2}[mode]
    # only the window the validation can see is shaded (context radius <= 4 x 40 px patch, scaled boxes)
    r = int(6 * max(x2 - x1, y2 - y1, 14) + 24)
    wx1, wy1, wx2, wy2 = max(0, int(cx) - r), max(0, int(cy) - r), min(W, int(cx) + r), min(H, int(cy) + r)
    yy, xx = np.mgrid[wy1:wy2, wx1:wx2].astype(np.float32)
    dist = (xx - cx) * nx + (yy - cy) * ny + off
    soft = rng.choice([0.6, 4.0, 12.0])
    alpha = 1.0 / (1.0 + np.exp(np.clip(dist / soft, -50, 50)))          # 1 = in shadow
    k = rng.uniform(0.35, 0.6)
    tint = np.array([1.12, 1.0, 0.9]) if rng.random() < 0.5 else np.array([1.0, 1.0, 1.0])   # BGR: bluish sky light
    gain = 1 - alpha[..., None] * (1 - k * tint[None, None, :])
    out = img.copy()
    out[wy1:wy2, wx1:wx2] = np.clip(img[wy1:wy2, wx1:wx2].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out


def main(limit: int) -> None:
    v = merged_settings({"validation": {"enabled": True}}).validation
    rng = np.random.default_rng(7)
    res: dict[str, Counter] = {k: Counter() for k in ("original", "full", "partial", "edge_near")}
    small = Counter()
    rejected = []
    scores: list[list[float]] = []
    imgs = sorted((DS / "images" / "train").glob("*.jpg"))[:limit or None]
    for p in imgs:
        img = cv2.imread(str(p))
        for b in boxes(p, img.shape[:2]):
            vr = assess(img, b, v)
            scores.append([vr.repeats, vr.best_match, vr.colour_frac])
            res["original"][vr.verdict] += 1
            if (b[2] - b[0]) * (b[3] - b[1]) < 32 * 32:
                small[vr.verdict] += 1
            if vr.verdict == "reject":
                rejected.append({"image": p.name, "box": [round(x) for x in b], **vr.to_dict()})
            for mode in ("full", "partial", "edge_near"):
                sh = cast_shadow(img, b, mode, rng)
                res[mode][assess(sh, b, v).verdict] += 1
    report = {k: dict(c) | {"n": sum(c.values()),
                            "reject_rate": round(c["reject"] / max(1, sum(c.values())), 4),
                            "uncertain_rate": round(c["uncertain"] / max(1, sum(c.values())), 4)} for k, c in res.items()}
    report["small_lt_32x32"] = dict(small) | {"n": sum(small.values()),
                                               "reject_rate": round(small["reject"] / max(1, sum(small.values())), 4)}
    out = ROOT / "storage" / "shadow_eval" / "safety.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"report": report, "rejected": rejected, "scores": scores}, indent=1))
    print(json.dumps(report, indent=1))
    print(f"rejected genuine boxes listed in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args().limit)
