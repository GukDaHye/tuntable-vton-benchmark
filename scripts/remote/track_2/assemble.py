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
    lh, vl = (json.loads((o / p).read_text()) for p in ("lhm_report.json", "vram_lhm.json"))
    man, sc = lh["shared_vton_manifest"], lh["scenarios"]
    for s, _ in SC:
        assert lh["input_sha256"][s] == man["files"][f"{s}_720x1280.png"]["sha256"], s
    # Headline timings follow Track 1: model loads counted in the initial avatar, file writing excluded.
    writes = {s: sc[s]["encode_and_png_sec"] + sc[s]["ply_save_sec"] for s in sc}
    gen = {s: sc[s]["total_sec"] - writes[s] for s in sc}
    A, vload = "scenario_a_original", man["vton_model_load_sec"]
    loads = lh["model_load_sec"] + lh["body_estimation_sec"]
    init = vload + loads + gen[A]
    G = [s for s, _ in SC[1:]]
    vsec = man["vton_warm_sec"]
    warm = {s: round(vsec[s] + gen[s], 3) for s in G}
    warm_w = {s: round(vsec[s] + sc[s]["total_sec"], 3) for s in G}
    repeat = {s: round(vsec[s] + lh["repeat_pass"][s]["total_sec"], 3) for s in G}
    mean = lambda d: sum(d.values()) / len(d)
    avg = mean(warm)
    keys = ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "foreign_peak_mib",
            "wall_time_sec", "exit_code", "gpu_lock_held")
    m = {
        "track": "track_2", "pipeline": "Shared Phase 0 FASHN VTON v1.5 images -> LHM-1B 3DGS -> gsplat orbit",
        "attempt": a.attempt,
        "input_dir": lh["input_dir"], "input_sha256": lh["input_sha256"], "input_sha256_matches_manifest": True,
        "timing": {
            "initial_avatar_sec": round(init, 3),
            "initial_breakdown": {"shared_vton_model_load_sec": vload, "lhm_model_load_sec": lh["model_load_sec"],
                                  "body_estimation_sec": lh["body_estimation_sec"], "scenario_a": sc[A]},
            "initial_avatar_sec_excluding_vton_load": round(init - vload, 3),
            "initial_avatar_sec_including_file_writing": round(init + writes[A], 3),
            "warm_swap_sec": warm, "warm_swap_sec_avg": round(avg, 3),
            "warm_swap_sec_including_file_writing": warm_w,
            "warm_swap_sec_avg_including_file_writing": round(mean(warm_w), 3),
            "warm_swap_sec_repeat_pass": repeat, "warm_swap_sec_avg_repeat_pass": round(mean(repeat), 3),
            "warm_breakdown": {s: {"shared_vton_sec": vsec[s], "lhm_sec_excluding_writing": round(gen[s], 3), **sc[s]} for s in G},
            "repeat_pass_breakdown": lh["repeat_pass"],
            "actual_total_a_to_d_sec": round(init + sum(warm.values()), 3),
            "projected_3_garment_sec": round(init + 3 * avg, 3), "projected_10_garment_sec": round(init + 10 * avg, 3),
            "note": "VTON times come from the shared Phase 0 manifest and were not measured in this run. Headline values use "
                    "Track 1's definition: VTON and LHM loads count in the initial avatar and file writing is excluded; the "
                    "*_including_file_writing values add MP4/PNG/PLY output. warm = shared VTON swap + LHM reconstruction + "
                    "144-view render, first pass. repeat_pass times the same work a second time in the same process."},
        "vram": {"peak_vram_own_gb": max(man["vton_peak_vram_own_gb"], vl["peak_vram_own_gb"]),
                 "peak_vram_gpu_gb": vl["peak_vram_gpu_gb"], "residual_vram_own_mib": vl["residual_vram_own_mib"],
                 "foreign_active": vl["foreign_active"],
                 "stages": {"shared_vton": {"peak_vram_own_gb": man["vton_peak_vram_own_gb"], "source": "shared manifest.json"},
                            "lhm": {k: vl[k] for k in keys}}},
        "gaussians": {s: {"count": v["gaussians"], "ply_bytes": v["ply_bytes"]} for s, v in lh["scenarios"].items()},
        "settings": {"shared_vton": {"source": man["source"], "seeds": man["seeds"]},
                     "lhm": {"pose_mode": lh["pose_mode"], "views": lh["views"], "camera": lh["camera"], "betas": lh["betas"]}},
        "output_checks": {"videos": videos, "frames": checks},
        "license_audit": LICENSE_AUDIT,
        "runtime_files_opened": {"lhm": lh["files_loaded"], "note": "FASHN VTON was not run here; its licence rows come from the "
                                 "file audit of the earlier Track 2 run (commit b27f51a)."},
        "superseded_files": {"files": ["vton_2d/", "vram_vton.json", "debug/pose_probe.png", "debug/user_fullbody_clean_*.png"],
                             "note": "Left over from the first run, which used its own VTON images; not used here."},
        "observed_defects": json.loads(a.notes.read_text()) if a.notes else [],
        "visual_grade": None, "visual_grade_note": "Not self-graded; independent grading by Neon."}
    (o / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
    print(json.dumps({"timing": m["timing"]["warm_swap_sec"], "init": init, "vram": m["vram"]["peak_vram_own_gb"], "frames": checks,
                      "videos": videos}, indent=1))


if __name__ == "__main__":
    main()
