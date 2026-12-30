#!/usr/bin/env python3
"""Run a JSON list of quick Wan jobs in one model load (prompt / seed / mechanism search).

job: {name, image, last?, scenario, template: TURN|HALF_OUT|HALF_IN, seed, steps, g_hi, g_lo, w, h, frames}
"""
import json
import os
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wan_stage as ws  # noqa: E402


def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    pipe, load = ws.load_wan(distill=spec.get("distill", False), shift=spec.get("shift", 5.0))
    print(f"load {load:.1f}s", flush=True)
    for j in spec["jobs"]:
        pos, neg = ws.prompts(j["scenario"], getattr(ws, j.get("template", "TURN")))
        t0 = time.time()
        fr = ws.generate(pipe, Image.open(j["image"]), j.get("prompt", pos), neg,
                         last=Image.open(j["last"]) if j.get("last") else None, seed=j.get("seed", 0), steps=j.get("steps", 8),
                         g_hi=j.get("g_hi", 1.0), g_lo=j.get("g_lo", 1.0), w=j.get("w", 480), h=j.get("h", 832), frames=j.get("frames", 81))
        ws.save_mp4(fr, f"{out}/{j['name']}.mp4", crf=12)
        ws.contact(fr, f"{out}/{j['name']}.png")
        print(j["name"], f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
