#!/usr/bin/env python3
"""Run a JSON list of full-quality trial jobs in one model load.

job: {name, scenario, seed, frames, loop, steps, guidance, prompt?, negative?}
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wan5b_stage as w5  # noqa: E402


def main():
    jobs, out = json.load(open(sys.argv[1])), sys.argv[2]
    os.makedirs(out, exist_ok=True)
    pipe, load = w5.load()
    print(f"load {load:.1f}s flow_shift={pipe.scheduler.config.get('flow_shift')} {type(pipe.scheduler).__name__}", flush=True)
    for j in jobs:
        img, _ = w5.shared_input(j["scenario"])
        p = w5.PROMPTS[j["scenario"]]
        t0 = time.time()
        fr = w5.generate(pipe, img, j.get("prompt", p["positive"]), j.get("negative", p["negative"]), loop=j.get("loop", False),
                         seed=j.get("seed", 0), steps=j.get("steps", 50), guidance=j.get("guidance", 5.0), frames=j.get("frames", 121))
        dt = time.time() - t0
        np.save(f"{out}/{j['name']}.npy", fr)
        w5.save_mp4(fr, f"{out}/{j['name']}.mp4")
        w5.contact(fr, f"{out}/{j['name']}.png")
        print(j["name"], f"{dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
