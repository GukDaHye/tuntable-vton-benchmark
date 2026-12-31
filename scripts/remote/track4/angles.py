#!/usr/bin/env python3
"""Body-angle measurement from DWPose shoulders (same method as Track 1), plus turn direction and trial summary (CPU).

Usage: angles.py clip.npy [clip.npy ...]   # each clip in its own process, prints one JSON line per clip
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

WEIGHTS = "/home/higgs/turntable-vton-bench/cache/fashn_vton/dwpose"


def pin(slot, slots):
    """Give each process its own cores; onnxruntime otherwise starts one spinning thread per core in every process."""
    cores = sorted(os.sched_getaffinity(0))
    n = max(1, len(cores) // slots)
    os.sched_setaffinity(0, cores[slot * n:(slot + 1) * n])


def pose(frames):
    """Per frame: x(left shoulder) - x(right shoulder), and x(nose) - x(neck)."""
    from fashn_vton.dwpose.wholebody import Wholebody
    wb = Wholebody(WEIGHTS, device="cpu")
    s, nose = [], []
    for f in frames:
        k, c = wb(f[..., ::-1])
        i = int(np.argmax(c[:, :18].mean(1)))
        s.append(float(k[i, 5, 0] - k[i, 2, 0]))
        nose.append(float(k[i, 0, 0] - k[i, 1, 0]))
    return np.array(s), np.array(nose)


def angle_curve(s):
    """Frame -> degree, Track 1's formula: cos(theta) = s / s_front (facing) or s / |s_back| (from behind)."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    n = len(s)
    g = gaussian_filter1d(median_filter(np.asarray(s, float), 5, mode="nearest"), 1.0, mode="nearest")
    neg = np.where(g < 0)[0]
    assert len(neg) and neg[0] > 3 and neg[-1] < n - 4, "no complete back view: rotation incomplete"
    a, b = neg[0], neg[-1]
    assert (g[a:b + 1] < 0).all(), "shoulders cross zero more than twice: reversal or more than one turn"
    z90 = a - 1 + g[a - 1] / (g[a - 1] - g[a])
    z270 = b + g[b] / (g[b] - g[b + 1])
    back = np.arange(a, b + 1)
    z180 = float(back[g[back] < 0.95 * g.min()].mean())
    front = (g[0] + g[-1]) / 2
    c = np.where(g >= 0, g / front, g / -g.min()).clip(-1, 1)
    acute = np.degrees(np.arccos(c))
    i = np.arange(n)
    ang = np.where(i <= z180, acute, 360 - acute)
    ang[0], ang[-1] = 0, 360
    ang = (np.maximum.accumulate(ang) + np.minimum.accumulate(ang[::-1])[::-1]) / 2
    ang = gaussian_filter1d(ang, 1.5, mode="nearest") * (1 - 1e-3) + 0.36 * i / (n - 1)  # strictly increasing, stays inside 0-360
    ang[0], ang[-1] = 0, 360
    return ang, [0.0, round(float(z90), 2), round(z180, 2), round(float(z270), 2), n - 1.0]


def direction(nose, knots):
    """Side the nose points to at 90 and 270 degrees (sign of nose - neck). Track 1 is the reference for clockwise."""
    at = lambda k: round(float(np.median(nose[max(0, int(k) - 2):int(k) + 3])), 1)
    return {"nose_minus_neck_px_at_90": at(knots[1]), "nose_minus_neck_px_at_270": at(knots[3])}


def measure(job):
    """Trials use every 3rd frame; knots are reported in source frames."""
    path, slot, slots = job
    pin(slot, slots)
    fr = np.load(path)[::3]
    s, nose = pose(fr)
    r = {"clip": os.path.basename(path), "measured_frames": len(fr), "loop_mae": round(float(np.abs(fr[0].astype(int) - fr[-1]).mean()), 2),
         "shoulder": [round(x) for x in s[:: max(1, len(s) // 24)].tolist()], "shoulder_last": round(float(s[-1]))}
    try:
        ang, knots = angle_curve(s)
        r.update(knots=[3 * k for k in knots], **direction(nose, knots), max_deg_per_frame=round(float(np.diff(ang).max()) / 3, 1))
    except AssertionError as e:
        r["error"] = str(e)
    return r, s, nose


if __name__ == "__main__":
    n = len(sys.argv) - 1  # at most ~6 clips per call
    with ProcessPoolExecutor(n) as ex:
        for r, _, _ in ex.map(measure, [(p, i, n) for i, p in enumerate(sys.argv[1:])]):
            print(json.dumps(r), flush=True)
