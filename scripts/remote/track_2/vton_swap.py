#!/usr/bin/env python3
"""Track 2 stage 1: FASHN VTON v1.5 upper-garment swaps (envs/track2_vton).

One process loads the model once and swaps every garment, so load time and warm
per-garment latency are logged separately. Weights/files opened at runtime are
recorded for the license audit.
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_utils import FileAudit

audit = FileAudit().install()

import cv2
import numpy as np
import torch
from PIL import Image

GARMENTS = {
    "scenario_b_stripe": "stripe_longsleeve_front_clean.png",
    "scenario_c_sweatshirt": "sweatshirt_charcoal_front_clean.png",
    "scenario_d_cardigan": "cardigan_burgundy_front_clean.png",
}


def composite(person, vton):
    """Original pixels above and below the garment rows, VTON pixels for every garment row.

    FASHN renders at 576x864, so its full frame would soften the face and shoes. A per-pixel change mask is
    not safe: the white sleeve on a light backdrop falls under any threshold and leaves a sliver of the old
    tee. Taking whole rows from VTON makes such a leftover impossible.
    """
    o = np.asarray(person).astype(np.float32)
    v = np.asarray(vton.resize(person.size, Image.Resampling.LANCZOS)).astype(np.float32)
    d = np.abs(cv2.GaussianBlur(o, (0, 0), 2.5) - cv2.GaussianBlur(v, (0, 0), 2.5)).max(-1)
    m = cv2.morphologyEx((d > 14).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    _, lab, st, _ = cv2.connectedComponentsWithStats(m)
    rows = np.where((lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).any(1))[0]
    top, bot = max(int(rows[0]) - 8, 0), min(int(rows[-1]) + 8, o.shape[0] - 1)
    w = np.zeros((o.shape[0], 1), np.float32)
    w[top:bot + 1] = 1
    w = np.convolve(w[:, 0], np.ones(9, np.float32) / 9, "same").reshape(-1, 1, 1)  # 9-row feather
    out = Image.fromarray((o * (1 - w) + v * w).round().clip(0, 255).astype(np.uint8))
    return out, {"vton_rows": [top, bot]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True, type=Path)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seg-free", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    from fashn_vton import TryOnPipeline
    pipe = TryOnPipeline(weights_dir=a.weights)
    torch.cuda.synchronize()
    load = time.perf_counter() - t0

    person = Image.open(a.assets / "user_fullbody_clean.png").convert("RGB")
    rep = {"model_load_sec": round(load, 3), "steps": a.steps, "guidance_scale": a.guidance, "seed": a.seed,
           "segmentation_free": bool(a.seg_free), "category": "tops", "garment_photo_type": "flat-lay",
           "person_size": person.size, "swaps": {}}
    for sid, fn in GARMENTS.items():
        t = time.perf_counter()
        g = Image.open(a.assets / "garments" / fn).convert("RGB")
        im = pipe(person_image=person, garment_image=g, category="tops", garment_photo_type="flat-lay",
                  num_timesteps=a.steps, guidance_scale=a.guidance, seed=a.seed,
                  segmentation_free=bool(a.seg_free)).images[0]
        im.save(a.out / f"{sid}_raw576x864.png")
        full, info = composite(person, im)
        p = a.out / f"{sid}.png"
        full.save(p)
        torch.cuda.synchronize()
        rep["swaps"][sid] = {"vton_sec": round(time.perf_counter() - t, 3), "garment": fn, "native_size": im.size,
                             "size": full.size, "path": p.name, **info}
        print(sid, rep["swaps"][sid], flush=True)
    rep["torch_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    # safetensors and onnxruntime read natively, which the Python audit hook cannot see
    for f in ("model.safetensors", "dwpose/yolox_l.onnx", "dwpose/dw-ll_ucoco_384.onnx"):
        audit.add(Path(a.weights) / f)
    hub = Path(os.environ.get("HF_HOME", "")) / "hub" / "models--fashn-ai--fashn-human-parser" / "snapshots"
    for f in hub.glob("*/model.safetensors"):
        audit.add(f)
    rep["files_loaded"] = audit.report()
    (a.out / "vton_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
