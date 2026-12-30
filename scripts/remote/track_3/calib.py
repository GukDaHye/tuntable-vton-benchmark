#!/usr/bin/env python3
"""Colour gains of the avatar parts: medians of a 0 deg render against the same parts of the photo, damped log update in linear light.

calib.py --render frame_000.png --photo user_fullbody_clean.png --json calibrate.json [--write]
"""
import argparse
import json

import cv2
import numpy as np

from common import lin_to_lab, srgb_to_lin

# part: (box in the 720x1280 render, box in the 832x1248 photo), x0 x1 y0 y1
BOX = {"tee": ((325, 395, 470, 600), (375, 455, 500, 640)), "head": ((368, 386, 200, 222), (426, 444, 236, 256)), "arm": ((224, 246, 520, 590), (286, 300, 540, 640)),
       "body": ((288, 330, 900, 985), (352, 388, 930, 1010)), "skirt": ((330, 392, 740, 850), (385, 425, 740, 850)), "socks": ((300, 330, 1035, 1070), (362, 388, 1045, 1080)),
       "shoe": ((288, 322, 1135, 1160), (358, 385, 1145, 1165)), "hair": ((296, 316, 150, 215), (362, 376, 185, 245))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("render", "photo", "json"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    I, J = (srgb_to_lin(cv2.imread(p)[..., ::-1].astype(np.float32) / 255) for p in (a.render, a.photo))
    c = json.load(open(a.json))
    med = lambda im, b: np.median(im[b[2]:b[3], b[0]:b[1]].reshape(-1, 3), 0)
    lab = lambda v: lin_to_lab(np.float32(v)[None, None])[0, 0].round(1).tolist()
    for k, (r, p) in BOX.items():
        x, y = med(I, r), med(J, p)
        g = (y / x) ** 0.85
        print(f"{k:6s} render {lab(x)} photo {lab(y)} ratio {np.round(y / x, 2).tolist()}")
        if k == "tee":
            c["look"]["exposure"] = round(c["look"].get("exposure", 0) + float(np.clip(np.log2(g.mean()), -0.6, 0.6)), 3)
            e = g.mean()
        elif k != "arm":
            c["gain"][k] = np.clip(np.array(c["gain"].get(k, [1, 1, 1])) * g / e, 0.3, 1.9).round(3).tolist()
    print(json.dumps(c))
    if a.write:
        json.dump(c, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
