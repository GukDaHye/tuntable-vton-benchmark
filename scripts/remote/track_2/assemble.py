#!/usr/bin/env python3
"""Track 2 stage 3: strips, front/back sheet, objective output checks and metrics.json (CPU only).

Reports measurements only. It does not score visual quality.
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from sheet_utils import build_4scenario_front_back_sheet, build_6angle_strip
from license_data import LICENSE_AUDIT

SC = [("scenario_a_original", "A Original"), ("scenario_b_stripe", "B Stripe"),
      ("scenario_c_sweatshirt", "C Sweatshirt"), ("scenario_d_cardigan", "D Cardigan")]
BG = np.array([0xD8, 0xD6, 0xD0])


def video_info(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,duration", "-of", "json", str(p)],
                       capture_output=True, text=True, check=True)
    return {**json.loads(r.stdout)["streams"][0], "bytes": p.stat().st_size}


def frame_checks(paths):
    fr = [np.asarray(Image.open(p).convert("RGB")).astype(int) for p in paths]
    hts, tops, bots, wid = [], [], [], []
    for f in fr:
        m = np.abs(f - BG).max(-1) > 12
        ys, xs = np.where(m.sum(1) > 3)[0], np.where(m.sum(0) > 3)[0]
        tops.append(int(ys[0])); bots.append(int(ys[-1])); wid.append(int(xs[-1] - xs[0] + 1))
        hts.append((ys[-1] - ys[0] + 1) / f.shape[0])
    step = [float(np.abs(fr[i] - fr[(i + 1) % len(fr)]).mean()) for i in range(len(fr))]
    return {"count": len(fr), "size_wh": [fr[0].shape[1], fr[0].shape[0]],
            "subject_height_frac_min_max": [round(min(hts), 4), round(max(hts), 4)],
            "top_px_min_max": [min(tops), max(tops)], "bottom_px_min_max": [min(bots), max(bots)],
            "silhouette_width_px_front_side_back": [wid[0], wid[9], wid[18]],
            "corner_rgb": fr[0][2, 2].tolist(),
            "step_mean_abs_diff_min_max": [round(min(step), 3), round(max(step), 3)],
            "loop_closure_diff_350_to_0": round(step[-1], 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--notes", type=Path)
    a = ap.parse_args()
    o = a.out
    pairs, checks, videos = [], {}, {}
    for sid, lab in SC:
        ps = [str(o / "frames" / sid / f"frame_{i:03d}.png") for i in range(36)]
        build_6angle_strip(ps, str(o / "strips" / f"{sid}_6angles.png"), f"Track 2 - LHM 3DGS - {lab}")
        pairs.append((lab, ps[0], ps[18]))
        checks[sid] = frame_checks(ps)
        videos[sid] = video_info(o / "videos" / f"{sid}.mp4")
    build_4scenario_front_back_sheet(pairs, str(o / "sheets" / "track_2_4scenario_front_back.png"),
                                     "Track 2 - FASHN VTON v1.5 + LHM-1B 3DGS - front / back")
    vt, lh = (json.loads((o / p).read_text()) for p in ("vton_2d/vton_report.json", "lhm_report.json"))
    vv, vl = (json.loads((o / p).read_text()) for p in ("vram_vton.json", "vram_lhm.json"))
    A = lh["scenarios"]["scenario_a_original"]
    init = lh["model_load_sec"] + lh["body_estimation_sec"] + A["total_sec"]
    warm = {s: round(vt["swaps"][s]["vton_sec"] + lh["scenarios"][s]["total_sec"], 3) for s, _ in SC[1:]}
    avg = sum(warm.values()) / 3
    keys = ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "foreign_peak_mib",
            "wall_time_sec", "exit_code", "gpu_lock_held")
    m = {
        "track": "track_2", "pipeline": "FASHN VTON v1.5 -> LHM-1B 3DGS -> gsplat orbit", "attempt": a.attempt,
        "timing": {
            "initial_avatar_sec": round(init, 3),
            "initial_breakdown": {"lhm_model_load_sec": lh["model_load_sec"], "body_estimation_sec": lh["body_estimation_sec"],
                                  "scenario_a": A},
            "vton_model_load_sec": vt["model_load_sec"],
            "initial_avatar_sec_including_vton_load": round(init + vt["model_load_sec"], 3),
            "warm_swap_sec": warm, "warm_swap_sec_avg": round(avg, 3),
            "warm_breakdown": {s: {"vton_sec": vt["swaps"][s]["vton_sec"], **lh["scenarios"][s]} for s in warm},
            "actual_total_a_to_d_sec": round(init + vt["model_load_sec"] + sum(warm.values()), 3),
            "projected_3_garment_sec": round(init + 3 * avg, 3), "projected_10_garment_sec": round(init + 10 * avg, 3),
            "note": "VTON and LHM ran as two processes in separate envs, one after the other; warm = VTON swap + LHM "
                    "reconstruction + 144-view render + MP4/PNG/PLY writing."},
        "vram": {"peak_vram_own_gb": max(vv["peak_vram_own_gb"], vl["peak_vram_own_gb"]),
                 "peak_vram_gpu_gb": max(vv["peak_vram_gpu_gb"], vl["peak_vram_gpu_gb"]),
                 "residual_vram_own_mib": max(vv["residual_vram_own_mib"], vl["residual_vram_own_mib"]),
                 "foreign_active": vv["foreign_active"] or vl["foreign_active"],
                 "stages": {"vton": {k: vv[k] for k in keys}, "lhm": {k: vl[k] for k in keys}}},
        "gaussians": {s: {"count": v["gaussians"], "ply_bytes": v["ply_bytes"]} for s, v in lh["scenarios"].items()},
        "settings": {"vton": {k: vt[k] for k in ("steps", "guidance_scale", "seed", "segmentation_free", "category",
                                                 "garment_photo_type")},
                     "lhm": {"pose_mode": lh["pose_mode"], "views": lh["views"], "camera": lh["camera"], "betas": lh["betas"]}},
        "output_checks": {"videos": videos, "frames": checks},
        "license_audit": LICENSE_AUDIT,
        "runtime_files_opened": {"vton": vt["files_loaded"], "lhm": lh["files_loaded"]},
        "observed_defects": json.loads(a.notes.read_text()) if a.notes else [],
        "visual_grade": None, "visual_grade_note": "Not self-graded; independent grading by Neon."}
    (o / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
    print(json.dumps({"timing": m["timing"]["warm_swap_sec"], "init": init, "vram": m["vram"]["peak_vram_own_gb"], "frames": checks,
                      "videos": videos}, indent=1))


if __name__ == "__main__":
    main()
