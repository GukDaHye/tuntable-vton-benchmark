#!/usr/bin/env python3
"""Angle-calibrated 36-frame extraction, MP4s, strips and sheets from the raw 81-frame clips (CPU)."""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import vton_stage as vs  # noqa: E402
import sheet_utils  # noqa: E402
from sheet_utils import build_4scenario_front_back_sheet, build_6angle_strip  # noqa: E402
from wan_stage import save_mp4  # noqa: E402

_header = sheet_utils._draw_header
# PIL's built-in font has no em dash and draws an empty box
sheet_utils._draw_header = _draw_header = lambda img, text, h=36: _header(img, text.replace("\u2014", "-"), h)
OUT = f"{vs.REPO}/outputs/track_1"
LABEL = {"scenario_a_original": "A Original", "scenario_b_stripe": "B Stripe Longsleeve",
         "scenario_c_sweatshirt": "C Charcoal Sweatshirt", "scenario_d_cardigan": "D Burgundy Cardigan"}


def signed_shoulders(frames):
    """x(left shoulder) - x(right shoulder): + facing camera, 0 in profile, - from behind (DWPose, Apache-2.0)."""
    from fashn_vton.dwpose.wholebody import Wholebody
    wb = Wholebody(f"{vs.WEIGHTS}/dwpose", device="cpu")
    s = []
    for f in frames:
        k, c = wb(f[..., ::-1])
        i = int(np.argmax(c[:, :18].mean(1)))
        s.append(float(k[i, 5, 0] - k[i, 2, 0]))
    return np.array(s)


def angle_curve(s):
    """Frame -> degree from the shoulder ratio: cos(theta) = s / s_front (facing) or s / |s_back| (from behind).

    Wan eases in and out, so equal time steps are not equal angles. Quadrants come from the two zero
    crossings and the back-view minimum; the result is forced monotone and lightly smoothed.
    """
    from scipy.ndimage import gaussian_filter1d, median_filter
    n = len(s)
    g = gaussian_filter1d(median_filter(np.asarray(s, float), 5, mode="nearest"), 1.0, mode="nearest")
    neg = np.where(g < 0)[0]
    assert len(neg) and neg[0] > 3 and neg[-1] < n - 4, "no back view found: rotation incomplete"
    a, b = neg[0], neg[-1]
    z90 = a - 1 + g[a - 1] / (g[a - 1] - g[a])
    z270 = b + g[b] / (g[b] - g[b + 1])
    back = np.arange(a, b + 1)
    w = back[g[back] < 0.95 * g.min()]
    z180 = float(w.mean())
    front = (g[0] + g[-1]) / 2
    c = np.where(g >= 0, g / front, g / -g.min()).clip(-1, 1)
    acute = np.degrees(np.arccos(c))
    i = np.arange(n)
    ang = np.where(i <= z180, acute, 360 - acute)
    ang[0], ang[-1] = 0, 360
    up, down = np.maximum.accumulate(ang), np.minimum.accumulate(ang[::-1])[::-1]
    ang = (up + down) / 2
    ang = gaussian_filter1d(ang, 1.5, mode="nearest") + i * 1e-3
    ang[0], ang[-1] = 0, 360
    return ang, [0.0, round(float(z90), 2), round(z180, 2), round(float(z270), 2), n - 1.0], g


def pick(ang):
    """Nearest source frame for 0, 10 .. 350 degrees, strictly increasing so no frame repeats."""
    ids = []
    for d in range(0, 360, 10):
        i = int(np.argmin(np.abs(ang - d)))
        ids.append(max(i, ids[-1] + 1) if ids else i)
    return ids


def main():
    import shutil
    rep = {}
    paths = {}
    for sc in LABEL:
        fr = np.load(f"{OUT}/raw_frames/{sc}.npy")
        s = signed_shoulders(fr)
        ang, knots, g = angle_curve(s)
        ids = pick(ang)
        d = f"{OUT}/frames/{sc}"
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        paths[sc] = []
        for k, i in enumerate(ids):
            p = f"{d}/frame_{k:03d}.png"
            Image.fromarray(fr[i]).save(p)
            paths[sc].append(p)
        save_mp4(fr[:-1], f"{OUT}/videos/{sc}.mp4", fps=24, crf=16)  # last frame == first, dropped for a clean loop
        shutil.copy(f"{OUT}/videos/{sc}.mp4", f"{OUT}/{sc}.mp4")
        build_6angle_strip(paths[sc], f"{OUT}/strips/{sc}_6angles.png", f"Track 1 - {LABEL[sc]} - FASHN VTON v1.5 + Wan2.2 I2V-A14B")
        rep[sc] = {"source_frame_ids": ids, "unique_source_frames": len(set(ids)),
                   "knot_frames_0_90_180_270_360": knots, "frame_angles_deg": [round(float(ang[i]), 1) for i in ids], "max_abs_angle_error_deg": round(float(max(abs(ang[i] - 10 * k) for k, i in enumerate(ids))), 2),
                   "angle_monotonic": bool((np.diff(ang) > 0).all()), "shoulder_signed_px": [round(float(x), 1) for x in s],
                   "loop_closure_mae_0_255": round(float(np.abs(fr[0].astype(int) - fr[-1]).mean()), 2)}
        print(sc, {k: v for k, v in rep[sc].items() if k != "shoulder_signed_px"}, flush=True)
    build_4scenario_front_back_sheet([(LABEL[s], paths[s][0], paths[s][18]) for s in LABEL], f"{OUT}/sheets/track_1_4scenario_front_back.png",
                                     "Track 1 - 4 scenario front / back consistency")
    tiles = []
    for sc, g in vs.SCENARIOS.items():
        im = Image.open(f"{OUT}/vton_2d/{sc}_720x1280.png").resize((450, 800), Image.LANCZOS)
        if g:
            gi = Image.open(vs.garment_path(g)).convert("RGB").resize((450, 563), Image.LANCZOS)
            ref = Image.new("RGB", (450, 800), (230, 230, 230))
            ref.paste(gi, (0, 118))
            tiles.append(_draw_header(ref, f"{LABEL[sc]} - garment input"))
        tiles.append(_draw_header(im, f"{LABEL[sc]} - {'2D VTON' if g else 'input'}"))
    sheet = Image.new("RGB", (450 * len(tiles), tiles[0].height))
    for i, t in enumerate(tiles):
        sheet.paste(t, (450 * i, 0))
    sheet.save(f"{OUT}/sheets/track_1_vton_2d_check.png")
    json.dump(rep, open(f"{OUT}/angle_calibration.json", "w"), indent=1)


if __name__ == "__main__":
    main()
