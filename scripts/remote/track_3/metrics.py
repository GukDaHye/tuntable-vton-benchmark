#!/usr/bin/env python3
"""Front/back sheet and metrics.json from the stage logs. Facts only: no scores, no verdict. envs/preprocess python."""
import glob
import json
import os
import subprocess
import sys

T = "/home/higgs/turntable-vton-bench/worktrees/track_3"
O = f"{T}/outputs/track_3"
sys.path.insert(0, f"{T}/scripts/remote")
import sheet_utils as su  # noqa: E402
from PIL import Image  # noqa: E402

S = {"tee": ("scenario_a_original", "A Original"), "stripe": ("scenario_b_stripe", "B Striped longsleeve"),
     "sweatshirt": ("scenario_c_sweatshirt", "C Charcoal sweatshirt"), "cardigan": ("scenario_d_cardigan", "D Burgundy cardigan")}
J = lambda p: json.load(open(p))
os.makedirs(f"{O}/sheets", exist_ok=True)
su.build_4scenario_front_back_sheet([(l, f"{O}/frames/{s}/frame_000.png", f"{O}/frames/{s}/frame_018.png") for s, l in S.values()],
                                    f"{O}/sheets/track_3_4scenario_front_back.png", "Track 3 - GNM + Warp XPBD + Cycles: front and back of four scenarios")
av, vav = J(f"{O}/logs/time_avatar.json"), J(f"{O}/logs/vram_avatar.json")
sc, vr = {}, {"avatar": vav}
for k, (s, l) in S.items():
    t, v, g, r = J(f"{O}/logs/time_{k}.json"), J(f"{O}/logs/vram_{k}.json"), J(f"{O}/garments/{k}/garment.json"), J(f"{O}/frames/{s}/render_info.json")
    vr[k] = v
    mp4 = f"{O}/videos/{s}.mp4"
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                                   "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,duration", "-of", "json", mp4], capture_output=True, text=True, check=True).stdout)["streams"][0]
    fr = sorted(glob.glob(f"{O}/frames/{s}/frame_*.png"))
    assert len(fr) == 36 and all(Image.open(f).size == (720, 1280) for f in fr), s
    st = t["steps"]
    sc[s] = {"garment": k, "mode": g["mode"], "wall_sec": t["total_sec"], "garment_build_sec": g["garment_build_sec"], "warp_xpbd_sec": g["warp_xpbd_sec"],
             "cycles_render_sec": r["total_sec"], "encode_strip_sec": st["encode_strip"], "process_start_and_io_sec": round(t["total_sec"] - g["garment_build_sec"] - g["warp_xpbd_sec"] - r["total_sec"] - st["encode_strip"], 2),
             "median_frame_sec": sorted(r["frame_sec"])[18], "samples_per_pixel_max": r["samples"], "vertices": g["vertices"],
             "clipping_pct_body": g["clipping_pct_body"], "clipping_pct_skirt": g["clipping_pct_skirt_hull"], "clipping_samples": g["samples"],
             "clearance_mm_p5_p50_p95": g["clearance_mm_p5_p50_p95"], "side_seam_delta_e2000": g["texture"]["side_seam_delta_e2000"], "strain_pct": g["strain_pct"], "buttons_geometry": g["buttons"],
             "fabric": g["fabric"], "material": g["material"],
             "peak_vram_own_gb": v["peak_vram_own_gb"], "peak_vram_gpu_gb": v["peak_vram_gpu_gb"], "residual_vram_own_mib": v["residual_vram_own_mib"], "foreign_active": v["foreign_active"],
             "video": {"path": f"videos/{s}.mp4", "codec": p["codec_name"], "width": p["width"], "height": p["height"], "pix_fmt": p["pix_fmt"], "fps": p["r_frame_rate"], "frames": int(p["nb_read_frames"]), "duration_sec": float(p["duration"]), "bytes": os.path.getsize(mp4)},
             "frames": {"count": len(fr), "bytes_total": sum(os.path.getsize(f) for f in fr)}}
A = sc["scenario_a_original"]
sw = {s: sc[s]["wall_sec"] for s in list(sc)[1:]}
avg = sum(sw.values()) / 3
base = A["wall_sec"] - A["cycles_render_sec"] - A["encode_strip_sec"]
init = av["total_sec"] + base
m = {
    "track": "track_3", "name": "GNM Head + Body -> Warp XPBD -> Cycles 360", "graded_by_builder": False,
    "initial_avatar_sec": round(init, 2),
    "initial_avatar_breakdown": {**av["steps"], "avatar_total": av["total_sec"], "base_tee_build_and_drape": round(base, 2), "note": "Scenario A turntable render is listed separately (scenario_a_render_sec)"},
    "scenario_a_render_sec": round(A["cycles_render_sec"] + A["encode_strip_sec"], 2),
    "warm_swap_sec": sw, "warm_swap_sec_avg": round(avg, 2),
    "warm_swap_breakdown_avg": {k: round(sum(sc[s][k] for s in sw) / 3, 2) for k in ("garment_build_sec", "warp_xpbd_sec", "cycles_render_sec", "encode_strip_sec", "process_start_and_io_sec")},
    "cumulative": {"three_garments_sec": round(init + 3 * avg, 2), "ten_garments_sec": round(init + 10 * avg, 2), "measured_total_a_to_d_sec": round(av["total_sec"] + sum(x["wall_sec"] for x in sc.values()), 2)},
    "timing_note": "Wall-clock while other projects used the same GPU (foreign_active); waiting for the GPU lock is excluded.",
    "peak_vram_own_gb": max(v["peak_vram_own_gb"] for v in vr.values()), "peak_vram_gpu_gb": max(v["peak_vram_gpu_gb"] for v in vr.values()),
    "residual_vram_own_mib": max(v["residual_vram_own_mib"] for v in vr.values()), "foreign_active": any(v["foreign_active"] for v in vr.values()),
    "vram_by_stage": {k: {q: v[q] for q in ("wall_time_sec", "peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "foreign_peak_mib", "exit_code")} for k, v in vr.items()},
    "output_spec": {"width": 720, "height": 1280, "frames_per_scenario": 36, "angle_step_deg": 10, "fps": 24, "view_transform": J(f"{O}/frames/scenario_a_original/render_info.json")["view_transform"], "cycles_device": "CUDA"},
    "avatar": {"head_fit": {k: v for k, v in J(f"{O}/build/gnm_head_params.json").items() if k in ("landmark_rmse_px", "landmark_weighted_rmse_px", "landmark_median_error_px", "landmark_p95_error_px", "landmark_count")} | {"px_unit": "pixels of the 5x enlarged face crop; divide by 5 for photo pixels"}, "body": {k: v for k, v in J(f"{O}/build/body.json").items() if k != "fit"},
               "priors_not_observed": ["body shape under the clothes and all body depths", "back and sides of the hair", "back of the skirt and shoes", "back of the white tee", "metric scale (stature clamped to the plausible range 1.55-1.68 m)"]},
    "attempts": {"scenario_a_original": 1, "scenario_b_stripe": 1, "scenario_c_sweatshirt": 2, "scenario_d_cardigan": 1,
                 "note": "Full 36-frame GPU renders. Attempt 2 of the sweatshirt fixed smeared shoulder texture, a cuff caught on the thumb and hem nicks; B and D were rendered again with the same final code. Avatar and A come from the first run."},
    "observed_defects": [
        "Scenario A: first frame took %.1f s (other scenarios 6-10 s); most likely one-time Cycles CUDA kernel preparation, included in scenario_a_render_sec" % J(f"{O}/frames/scenario_a_original/render_info.json")["frame_sec"][0],
        "Hem and sleeve edges of the white tee stand out a little wider than in the photo (about 181 px against 165 px from the centre line at the sleeve hem)",
        "Collars stand slightly away from the neck; a small dark gap is visible around 60 deg on the cardigan",
        "Stripes form a V along the shoulder seam and meet the sleeve at an angle, as on a cut-and-sewn top; one sleeve panel had a tracking slip, contradicting pixels were filled with the yarn colour",
        "Local cloth strain peaks of 176-417 % remain at single edges near armpit and neck (p95 is 8.6-15.4 %)",
        "Sneaker collar edge is slightly wavy at the heel; shoes are plainer than in the photo",
        "Hair is straighter than in the photo: fewer outward flicks at the ends",
        "Skirt pleats are regular; the photo shows a wider flat front with pleats toward the sides",
        "36 frames at 24 fps give a 1.5 s turn",
        "sheet labels show a box instead of the long dash (font used by the shared sheet_utils.py)"],
    "scenarios": sc,
    "license_audit": {
        "components": [
            {"name": "GNM Head/Body code (google/gnm)", "use": "head fit, body model", "code_license": "Apache-2.0", "weights_license": None, "commercial_ok": True},
            {"name": "gnm-v4, glr-v4, gmr-v4 weights (Hugging Face google)", "use": "body prior, landmark and mesh regressors", "code_license": None, "weights_license": "Apache-2.0", "commercial_ok": True},
            {"name": "NVIDIA Warp 1.20.1", "use": "XPBD cloth, clipping test", "code_license": "Apache-2.0", "weights_license": None, "commercial_ok": True},
            {"name": "SAM 2.1 (Phase 0 masks)", "use": "garment masks", "code_license": "Apache-2.0", "weights_license": "Apache-2.0", "commercial_ok": True},
            {"name": "Blender bpy 5.2.6 / Cycles", "use": "separate render process", "code_license": "GPL-3.0-or-later (runtime tool; images are not covered)", "weights_license": None, "commercial_ok": True, "note": "scene.py imports bpy: distributing that script or bundling Blender follows the GPL"},
            {"name": "FFmpeg 9.1 with libx264", "use": "separate encoder process", "code_license": "GPL-2.0-or-later build (runtime tool)", "weights_license": None, "commercial_ok": True, "note": "H.264 patent licensing is separate from the code license"},
            {"name": "JAX 0.12.2", "use": "fit optimiser", "code_license": "Apache-2.0", "weights_license": None, "commercial_ok": True},
            {"name": "NVIDIA CUDA 12 runtime wheels", "use": "GPU runtime of JAX", "code_license": "NVIDIA proprietary EULA", "weights_license": None, "commercial_ok": True, "note": "not open source; redistribution under the CUDA EULA"},
            {"name": "NumPy, SciPy, scikit-image, OpenCV, Pillow", "use": "geometry and image processing", "code_license": "BSD-3-Clause / Apache-2.0 / MIT-CMU", "weights_license": None, "commercial_ok": True},
            {"name": "Hair, skirt, socks, shoes, sewing patterns", "use": "procedural geometry of this repo", "code_license": "project code", "weights_license": None, "commercial_ok": True}],
        "non_commercial_components": [], "smpl_family_used": False, "gpl_linked_libraries": "none in the avatar, garment and cloth processes; bpy only in the render process"},
}
json.dump(m, open(f"{O}/metrics.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: m[k] for k in ("initial_avatar_sec", "warm_swap_sec", "warm_swap_sec_avg", "cumulative", "peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active")}, indent=1))
