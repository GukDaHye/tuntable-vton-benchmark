#!/usr/bin/env python3
"""Final Track 1 run in one process: load FASHN + Wan once, then scenarios A -> B -> C -> D.

Official Wan2.2-I2V-A14B settings (40 steps, CFG 3.5/3.5, shift 5, UniPC, 720x1280, 81 frames), no LoRA.
The scenario's own 0-degree image is passed as first AND last frame so the revolution closes at 360 degrees.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vton_stage as vs  # noqa: E402
import wan_stage as ws  # noqa: E402

VTON_SEED = {"scenario_b_stripe": 5, "scenario_c_sweatshirt": 42, "scenario_d_cardigan": 42}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{vs.REPO}/outputs/track_1")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="+", default=list(vs.SCENARIOS))
    ap.add_argument("--tag", default="final")
    a = ap.parse_args()
    raw_dir, v2d = f"{a.out}/raw_frames", f"{a.out}/vton_2d"
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(v2d, exist_ok=True)
    fashn, fashn_load = vs.load_fashn()
    pipe, wan_load = ws.load_wan()
    rep = {"fashn_load_sec": round(fashn_load, 2), "wan_load_sec": round(wan_load, 2), "steps": a.steps, "wan_seed": a.seed,
           "vton_seed": VTON_SEED, "vton_steps": 50, "guidance": [3.5, 3.5], "flow_shift": 5.0, "scenarios": {}}
    print(json.dumps(rep), flush=True)
    person = np.array(Image.open(f"{vs.REPO}/assets/preprocessed/user_fullbody_clean.png").convert("RGB"))
    for sc in a.only:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        if vs.SCENARIOS[sc] is None:
            img, t_vton = Image.open(f"{vs.REPO}/assets/preprocessed/user_fullbody_clean_720x1280.png").convert("RGB"), 0.0
        else:
            raw = vs.swap(fashn, person, vs.garment_path(vs.SCENARIOS[sc]), 50, VTON_SEED[sc])
            comp, _ = vs.composite(person, raw)
            img = Image.fromarray(vs.make_720x1280_canvas(comp))
            t_vton = time.time() - t0
        t1 = time.time()
        pos, neg = ws.prompts(sc)
        fr = ws.generate(pipe, img, pos, neg, last=img, seed=a.seed, steps=a.steps)
        t2 = time.time()
        img.save(f"{v2d}/{sc}_720x1280.png")
        np.save(f"{raw_dir}/{sc}.npy", fr)
        ws.save_mp4(fr, f"{raw_dir}/{sc}_81f.mp4")
        ws.contact(fr, f"{raw_dir}/{sc}_contact.png")
        rep["scenarios"][sc] = {"vton_sec": round(t_vton, 2), "wan_sec": round(t2 - t1, 2), "total_sec": round(t2 - t0, 2),
                                "write_sec": round(time.time() - t2, 2), "prompt": pos, "negative_prompt": neg,
                                "torch_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        print(sc, json.dumps({k: v for k, v in rep["scenarios"][sc].items() if "prompt" not in k}), flush=True)
        json.dump(rep, open(f"{a.out}/run_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
