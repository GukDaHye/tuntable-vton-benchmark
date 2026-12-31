#!/usr/bin/env python3
"""Angle-calibrated 36-frame extraction, 24 fps MP4s, strips and front/back sheet from the raw clips (CPU, one process per scenario)."""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import angles  # noqa: E402
import sheet_utils  # noqa: E402
import wan5b_stage as w5  # noqa: E402

_header = sheet_utils._draw_header
# PIL's built-in font has no em dash and draws an empty box
sheet_utils._draw_header = lambda img, text, h=36: _header(img, text.replace("\u2014", "-"), h)
OUT = f"{w5.REPO}/outputs/track_4"
LABEL = dict(zip(w5.SCENARIOS, ("A Original", "B Stripe Longsleeve", "C Charcoal Sweatshirt", "D Burgundy Cardigan")))
# sheet_utils tiles are 360x640 (9:16); 352x640 keeps 704x1280 undistorted
TILE = {"tile_w": 352, "tile_h": 640}


def pick(ang):
    """Nearest source frame for 0, 10 .. 350 degrees, strictly increasing so no frame repeats."""
    ids = []
    for d in range(0, 360, 10):
        i = int(np.argmin(np.abs(ang - d)))
        ids.append(max(i, ids[-1] + 1) if ids else i)
    return ids


def one(args):
    sc, loop, reverse, slot = args
    angles.pin(slot, 4)
    raw = np.load(f"{OUT}/raw_frames/{sc}.npy")
    # drop the clamped last latent (4 held frames) and the free latent before it (4 frames that flash about 12 levels brighter);
    # the body is already back at the front by then
    last = len(raw) - 9 if loop else len(raw) - 1
    order = list(range(last + 1))
    if reverse:
        # the 5B model turns counterclockwise; the closed loop played backwards is a clockwise turn, pixels untouched
        order = [0] + order[:0:-1][1:] + [0]
    fr = raw[order]
    s, nose = angles.pose(fr)
    ang, knots = angles.angle_curve(s)
    ids = pick(ang)
    d = f"{OUT}/frames/{sc}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for k, i in enumerate(ids):
        Image.fromarray(fr[i]).save(f"{d}/frame_{k:03d}.png")
    clip = fr[:-1] if loop else fr  # last kept frame is 360 = 0 degrees
    w5.save_mp4(clip, f"{OUT}/videos/{sc}.mp4")
    sheet_utils.build_6angle_strip([f"{d}/frame_{k:03d}.png" for k in range(36)], f"{OUT}/strips/{sc}_6angles.png",
                                   f"Track 4 - {LABEL[sc]} - shared FASHN VTON v1.5 + Wan2.2-TI2V-5B", **TILE)
    step = np.diff(ang)
    return sc, {"time_reversed": reverse, "source_frame_ids": [order[i] for i in ids], "unique_source_frames": len(set(ids)), "knot_frames_0_90_180_270_360": knots,
                "frame_angles_deg": [round(float(ang[i]), 1) for i in ids],
                "max_abs_angle_error_deg": round(float(max(abs(ang[i] - 10 * k) for k, i in enumerate(ids))), 2),
                "shoulder_zero_crossings": 2, "angle_monotonic_after_smoothing": bool((step > 0).all()), "max_deg_per_frame": round(float(step.max()), 1),
                **angles.direction(nose, knots), "seam_mae_0_255": round(float(np.abs(raw[0].astype(int) - raw[last]).mean()), 2),
                "max_adjacent_frame_mae_0_255": round(max(float(np.abs(fr[i].astype(int) - fr[i + 1]).mean()) for i in range(len(fr) - 1)), 2),
                "backdrop_level_range_0_255": [round(float(f(fr[:, 40:200, 40:200].mean((1, 2, 3)))), 1) for f in (np.min, np.max)],
                "input_vs_frame0_mae_0_255": round(float(np.abs(np.array(w5.shared_input(sc)[0]).astype(int) - fr[0]).mean()), 2),
                "mp4_frames": len(clip), "shoulder_signed_px": [round(float(x), 1) for x in s]}


def main():
    loop, reverse = json.load(open(f"{OUT}/run_final.json"))["loop"], "--reverse" in sys.argv
    with ProcessPoolExecutor(4) as ex:
        rep = dict(ex.map(one, [(sc, loop, reverse, i) for i, sc in enumerate(w5.SCENARIOS)]))
    json.dump(rep, open(f"{OUT}/angle_calibration.json", "w"), indent=1)
    fp = lambda sc, k: f"{OUT}/frames/{sc}/frame_{k:03d}.png"
    sheet_utils.build_4scenario_front_back_sheet([(LABEL[s], fp(s, 0), fp(s, 18)) for s in w5.SCENARIOS],
                                                 f"{OUT}/sheets/track_4_4scenario_front_back.png", "Track 4 - 4 scenario front / back consistency", **TILE)
    for sc, r in rep.items():
        print(sc, json.dumps({k: v for k, v in r.items() if k not in ("shoulder_signed_px", "source_frame_ids", "frame_angles_deg")}), flush=True)


if __name__ == "__main__":
    main()
