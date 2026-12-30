#!/usr/bin/env python3
"""Timed stages; run each one under gpu_lock_turntable.sh + vram_monitor_turntable.py. Lock waiting is outside the timers.

stage.py avatar                     one-time: head fit, body, skin, hair, skirt, socks, shoes, backdrop plate
stage.py swap --id stripe           garment.py (pattern + Mode 2 textures + Warp drape), Cycles turntable, mp4, strip
"""
import argparse
import json
import os
import subprocess
import time

ROOT = "/home/higgs/turntable-vton-bench"
T = f"{ROOT}/worktrees/track_3"
HERE, OUT = f"{T}/scripts/remote/track_3", f"{T}/outputs/track_3"
B, A = f"{OUT}/build", f"{T}/assets"
PRE, GNM, SIM = (f"{ROOT}/envs/{e}/bin/python" for e in ("preprocess", "track3", "track3_sim"))
REN = f"{ROOT}/tools/bin/render-python"
SCEN = {"tee": "scenario_a_original", "stripe": "scenario_b_stripe", "sweatshirt": "scenario_c_sweatshirt", "cardigan": "scenario_d_cardigan"}
TITLE = {"tee": "A Original tee", "stripe": "B Striped longsleeve", "sweatshirt": "C Charcoal sweatshirt", "cardigan": "D Burgundy cardigan"}


def run(name, cmd, env=None, bg=False):
    log = open(f"{OUT}/logs/{name}.log", "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}, cwd=ROOT)
    p.name, p.t0 = name, time.time()
    return p if bg else done(p)


def done(p):
    if p.wait():
        raise SystemExit(f"{p.name} failed ({p.returncode}): {OUT}/logs/{p.name}.log")
    return round(time.time() - p.t0, 2)


def avatar():
    t, photo = {}, f"{A}/preprocessed/user_fullbody_clean.png"
    t0 = time.time()
    os.makedirs(B, exist_ok=True)
    crop = ("import cv2;im=cv2.imread(%r)[30:330,300:540];cv2.imwrite(%r,cv2.resize(im,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC))" % (photo, f"{B}/face_crop.png"))
    t["crop"] = run("crop", [PRE, "-c", crop])
    plate = run("plate", [PRE, f"{HERE}/plate.py", f"{A}/preprocessed/user_fullbody_clean_720x1280.png", f"{B}/plate.png"], bg=True)
    t["gnm_head_fit"] = run("fit_head", [GNM, f"{HERE}/fit_head.py", "--image", f"{B}/face_crop.png", "--out-dir", B, "--fov", "7", "10", "14"], {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    t["gnm_body_fit_pose_mount"] = run("fit_body", [PRE, f"{HERE}/fit_body.py", "--head", f"{B}/gnm_head_params.npz", "--out", B])
    ps = [run("skin", [PRE, f"{HERE}/skin.py", "--dir", B, "--photo", photo], bg=True), run("outfit", [PRE, f"{HERE}/outfit.py", "--dir", B], bg=True),
          run("hair", [PRE, f"{HERE}/hair.py", "--dir", B, "--photo", photo], bg=True), plate]
    t1 = time.time()
    for p in ps:
        done(p)
    t["skin_hair_skirt_shoes_parallel"] = round(time.time() - t1, 2)
    subprocess.run(["cp", f"{HERE}/calibrate.json", f"{B}/calibrate.json"], check=True)
    json.dump({"stage": "avatar", "total_sec": round(time.time() - t0, 2), "steps": t}, open(f"{OUT}/logs/time_avatar.json", "w"), indent=1)


def swap(i, samples):
    s, g = SCEN[i], f"{OUT}/garments/{i}"
    fr, t0, t = f"{OUT}/frames/{s}", time.time(), {}
    t["garment_py"] = run(f"garment_{i}", [SIM, f"{HERE}/garment.py", "--id", i, "--build", B, "--assets", A, "--out", g])
    t["cycles_py"] = run(f"render_{i}", [REN, f"{HERE}/scene.py", "--dir", B, "--garment", g, "--out", fr, "--plate", f"{B}/plate.png", "--samples", str(samples), "--device", "GPU"])
    t1 = time.time()
    code = ("import sys;sys.path.insert(0,%r);import sheet_utils as u;f=[%r+'/frame_%%03d.png'%%k for k in range(36)];"
            "u.encode_mp4_from_frames(%r,%r);u.build_6angle_strip(f,%r,%r)" % (f"{T}/scripts/remote", fr, fr, f"{OUT}/videos/{s}.mp4", f"{OUT}/strips/{s}_6angles.png", f"Track 3 - {TITLE[i]}"))
    os.makedirs(f"{OUT}/videos", exist_ok=True), os.makedirs(f"{OUT}/strips", exist_ok=True)
    run(f"encode_{i}", [PRE, "-c", code])
    t["encode_strip"] = round(time.time() - t1, 2)
    json.dump({"stage": i, "total_sec": round(time.time() - t0, 2), "steps": t}, open(f"{OUT}/logs/time_{i}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["avatar", "swap"])
    ap.add_argument("--id", choices=list(SCEN))
    ap.add_argument("--samples", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    avatar() if a.stage == "avatar" else swap(a.id, a.samples)
