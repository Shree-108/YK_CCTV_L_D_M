"""Parameter sweep on DEVELOPMENT data only: the problem run's boxes (job sv_20261201_111145_f76137) and a subset of
the exp_aug100 safety set (genuine litter, with synthetic shadows). The held-out test videos are never used here.

    python -m experiments.shadow_validation.tune '{"ncc_threshold": 0.75}' '{"chroma_floor": 4}'
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from backend.core.settings import merged_settings
from backend.detection.object_validation import assess
from experiments.shadow_validation.safety import DS, boxes, cast_shadow

ROOT = Path(__file__).resolve().parents[2]


def dev_boxes() -> list[tuple[str, np.ndarray, list[float], str]]:
    c = sqlite3.connect(ROOT / "storage" / "litter_monitor.db")
    out = []
    for idx, path, rj in c.execute("SELECT idx, original_path, result_json FROM sampled_frames "
                                   "WHERE job_id='sv_20261201_111145_f76137' ORDER BY idx"):
        img = cv2.imread(path)
        for k, d in enumerate(json.loads(rj)["detections"]):
            if d["status"] in ("confirmed", "candidate"):
                out.append((f"s{idx}.{k}", img, d["bbox"], d["status"]))
    return out


def run(override: dict, dev, safety_imgs) -> dict:
    v = merged_settings({"validation": {"enabled": True, **override}}).validation
    dv = Counter()
    conf_kept = []
    for name, img, b, st in dev:
        r = assess(img, b, v)
        dv[r.verdict] += 1
        if st == "confirmed" and r.verdict == "object":
            conf_kept.append(name)
    rng = np.random.default_rng(7)
    sf = {k: Counter() for k in ("original", "full", "partial", "edge_near")}
    for p, img in safety_imgs:
        for b in boxes(p, img.shape[:2]):
            sf["original"][assess(img, b, v).verdict] += 1
            for mode in ("full", "partial", "edge_near"):
                sf[mode][assess(cast_shadow(img, b, mode, rng), b, v).verdict] += 1
    return {"override": override, "dev": dict(dv), "dev_confirmed_still_confirmed": conf_kept,
            "litter_reject_rate": {k: round(c["reject"] / max(1, sum(c.values())), 4) for k, c in sf.items()},
            "litter_uncertain_rate": {k: round(c["uncertain"] / max(1, sum(c.values())), 4) for k, c in sf.items()},
            "litter_n": sum(sf["original"].values())}


if __name__ == "__main__":
    dev = dev_boxes()
    imgs = [(p, cv2.imread(str(p))) for p in sorted((DS / "images" / "train").glob("*.jpg"))[:20]]
    for arg in sys.argv[1:] or ["{}"]:
        print(json.dumps(run(json.loads(arg), dev, imgs)), flush=True)
