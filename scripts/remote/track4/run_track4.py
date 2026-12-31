#!/usr/bin/env python3
"""Final Track 4 run in one process: load Wan2.2-TI2V-5B once, then scenarios A -> B -> C -> D."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wan5b_stage as w5  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{w5.REPO}/outputs/track_4")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--frames", type=int, default=121)
    ap.add_argument("--seeds", type=int, nargs=4, default=[0, 0, 0, 0], help="one per scenario A B C D")
    ap.add_argument("--loop", action="store_true", help="condition the last latent on the 0-degree image too")
    ap.add_argument("--prompts", default=f"{w5.HERE}/prompts_track1.json")
    a = ap.parse_args()
    raw = f"{a.out}/raw_frames"
    os.makedirs(raw, exist_ok=True)
    prompts = json.load(open(a.prompts))
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    pipe, load = w5.load()
    rep = {"free_vram_before_gb": round(free, 2), "total_vram_gb": round(total, 2), "wan_load_sec": round(load, 2), "steps": a.steps,
           "guidance": a.guidance, "flow_shift": pipe.scheduler.config.get("flow_shift"), "scheduler": type(pipe.scheduler).__name__,
           "frames": a.frames, "seeds": dict(zip(w5.SCENARIOS, a.seeds)), "loop": a.loop, "prompts_file": os.path.basename(a.prompts), "scenarios": {}}
    print(json.dumps(rep), flush=True)
    for sc in w5.SCENARIOS:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        img, sha = w5.shared_input(sc)
        p = prompts[sc]
        fr = w5.generate(pipe, img, p["positive"], p["negative"], loop=a.loop, seed=rep["seeds"][sc], steps=a.steps, guidance=a.guidance, frames=a.frames)
        dt = time.time() - t0
        np.save(f"{raw}/{sc}.npy", fr)
        w5.contact(fr, f"{raw}/{sc}_contact.png")
        rep["scenarios"][sc] = {"wan_sec": round(dt, 2), "input_sha256": sha, "torch_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                "prompt": p["positive"], "negative_prompt": p["negative"]}
        print(sc, f"{dt:.1f}s", flush=True)
        json.dump(rep, open(f"{a.out}/run_final.json", "w"), indent=1)


if __name__ == "__main__":
    main()
