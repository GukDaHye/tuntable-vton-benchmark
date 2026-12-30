#!/usr/bin/env python3
"""Stage 1: FASHN VTON v1.5 upper-garment swap, native-resolution composite and 720x1280 framing."""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "remote"))
from phase0_preprocess import make_720x1280_canvas  # noqa: E402

TB = "/home/higgs/turntable-vton-bench"
WEIGHTS = f"{TB}/cache/fashn_vton"
SCENARIOS = {
    "scenario_a_original": None,
    "scenario_b_stripe": "stripe_longsleeve",
    "scenario_c_sweatshirt": "sweatshirt_charcoal",
    "scenario_d_cardigan": "cardigan_burgundy",
}


def garment_path(name, side="front"):
    return f"{REPO}/assets/preprocessed/garments/{name}_{side}_clean.png"


class _NoParser:
    """Stands in for FashnHumanParser (NVIDIA SegFormer non-commercial weights).

    With segmentation_free=True and garment_photo_type="flat-lay" both masking steps return the
    image untouched, so the parser output is never used. The weights are not loaded at all.
    """

    def __init__(self, *a, **k):
        pass

    def predict(self, img):
        return np.zeros(img.shape[:2], np.uint8)


def load_fashn():
    import fashn_vton.pipeline as fp
    fp.FashnHumanParser = _NoParser
    t0 = time.time()
    pipe = fp.TryOnPipeline(weights_dir=WEIGHTS)
    return pipe, time.time() - t0


def clean_backdrop(person, up, m):
    """Refill backdrop pixels uncovered by the swap from a per-side fit of the untouched studio backdrop.

    FASHN keeps the old sleeve area a few levels too bright; Wan amplifies that into a visible ghost tee.
    """
    h, w = m.shape
    ys, xs = np.where(m)
    y0, y1, cx = max(0, ys.min() - 40), min(h, ys.max() + 40), int(np.median(xs))
    keep = cv2.dilate(m, np.ones((25, 25), np.uint8)) == 0
    yy, xx = np.mgrid[y0:y1, 0:w]
    basis = lambda y, x: np.stack([np.ones_like(x, float), x / w, y / h, (x / w) ** 2, x * y / w / h, (y / h) ** 2], -1)
    fit = up.astype(np.float32)
    for side in (xx < cx, xx >= cx):
        ref = side & keep[y0:y1] & (np.abs(xx - cx) > 190)
        near = np.abs(xx - cx) < 330
        r = ref & near
        A = basis(yy[r], xx[r])
        for c in range(3):
            v = person[y0:y1, :, c].astype(np.float32)
            k = np.linalg.lstsq(A, v[r], rcond=None)[0]
            f = basis(yy, xx) @ k
            # carry over the real backdrop's own mottling from 130 px further out
            tex = np.roll(v - f, 130 if side[0, 0] else -130, axis=1)
            fit[y0:y1, :, c][side] = (f + np.clip(tex, -6, 6))[side]
    dist = np.abs(cv2.GaussianBlur(up, (0, 0), 1.0).astype(np.float32) - cv2.GaussianBlur(fit, (0, 0), 3.0)).max(2)
    bg = ((dist < 13) & (m > 0)).astype(np.uint8)
    # only regions open to the outside of the mask, so shaded cream fabric inside the garment is untouched
    n, cc = cv2.connectedComponents(((dist < 13) | (m == 0)).astype(np.uint8), connectivity=4)
    outer = np.unique(cc[(m == 0) & (dist < 13)])
    bg = (bg > 0) & np.isin(cc, outer[outer > 0])
    bg = cv2.morphologyEx(bg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(np.float32)
    a = cv2.GaussianBlur(bg, (0, 0), 1.0)[..., None]
    return np.clip(fit * a + up * (1 - a), 0, 255).round().astype(np.uint8)


def composite(person, swapped):
    """Paste only the changed garment region over the full-resolution person.

    Returns (rgb, mask). Pixels outside the feathered mask are the original photo's own pixels.
    """
    h, w = person.shape[:2]
    sh, sw = swapped.shape[:2]
    up = cv2.resize(swapped, (w, h), interpolation=cv2.INTER_LANCZOS4)
    base = cv2.resize(cv2.resize(person, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LANCZOS4)
    d = np.abs(cv2.GaussianBlur(up, (0, 0), 1.5).astype(np.int16) - cv2.GaussianBlur(base, (0, 0), 1.5)).max(2)
    # Hysteresis: the white tee's sleeve edge differs from the backdrop by only a few levels, so a single
    # high threshold leaves a white streak beside the new sleeve.
    weak = cv2.morphologyEx((d > 5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, cc = cv2.connectedComponents(weak)
    m = np.isin(cc, np.setdiff1d(np.unique(cc[d > 24]), [0])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m)
    m = (cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cs, -1, 1, cv2.FILLED)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    up = clean_backdrop(person, up, m)
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)[..., None]
    return np.clip(up * a + person * (1 - a), 0, 255).round().astype(np.uint8), m


def swap(pipe, person, garment_file, steps=50, seed=42, guidance=1.5):
    g = Image.open(garment_file).convert("RGB")
    out = pipe(person_image=Image.fromarray(person), garment_image=g, category="tops", garment_photo_type="flat-lay",
               num_timesteps=steps, guidance_scale=guidance, seed=seed).images[0]
    return np.array(out.convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--only", nargs="+", default=list(SCENARIOS))
    a = ap.parse_args()
    import torch
    os.makedirs(a.out, exist_ok=True)
    person = np.array(Image.open(f"{REPO}/assets/preprocessed/user_fullbody_clean.png").convert("RGB"))
    pipe, load = load_fashn()
    rep = {"load_sec": round(load, 2), "runs": {}}
    for sc, g in SCENARIOS.items():
        if g is None or sc not in a.only:
            continue
        for seed in a.seeds:
            t0 = time.time()
            raw = swap(pipe, person, garment_path(g), a.steps, seed)
            comp, mask = composite(person, raw)
            canvas = make_720x1280_canvas(comp)
            torch.cuda.synchronize()
            rep["runs"][f"{sc}_s{seed}"] = {"sec": round(time.time() - t0, 2), "raw_shape": raw.shape[:2]}
            for tag, im in (("raw", raw), ("full", comp), ("mask", mask * 255), ("720x1280", canvas)):
                Image.fromarray(im).save(f"{a.out}/{sc}_s{seed}_{tag}.png")
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(f"{a.out}/vton_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
