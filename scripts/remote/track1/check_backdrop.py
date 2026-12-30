#!/usr/bin/env python3
"""Recomposite saved raw swaps (CPU) and show the swap-minus-original backdrop residual at 12x contrast."""
import sys

import cv2
import numpy as np
from PIL import Image

from vton_stage import REPO, composite, make_720x1280_canvas

d = sys.argv[1]
person = np.array(Image.open(f"{REPO}/assets/preprocessed/user_fullbody_clean.png").convert("RGB"))
tiles = []
for n in sys.argv[2:]:
    comp, m = composite(person, np.array(Image.open(f"{d}/{n}_raw.png").convert("RGB")))
    Image.fromarray(comp).save(f"{d}/{n}_full.png")
    Image.fromarray(make_720x1280_canvas(comp)).save(f"{d}/{n}_720x1280.png")
    base = cv2.medianBlur(comp[:, :, :], 5).astype(np.float32)
    hp = np.clip(128 + 12 * (base - np.median(base[300:700, 60:180], axis=(0, 1))), 0, 255).astype(np.uint8)
    tiles.append(np.vstack([comp[250:850, 180:660], hp[250:850, 180:660]]))
Image.fromarray(np.hstack(tiles)).save(f"{d}/backdrop_check.png")
