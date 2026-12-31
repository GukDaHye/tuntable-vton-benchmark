#!/usr/bin/env python3
"""Inspection sheets (dev only): head and garment crops at 10 angles, legs at all 36 angles."""
import os
import sys
import numpy as np
from PIL import Image
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../outputs/track_4"))
IDS = (0, 3, 6, 9, 14, 18, 22, 27, 30, 33)
for name, box, size in (("head", (232, 180, 472, 390), (240, 210)), ("body", (190, 340, 514, 880), (240, 400))):
    rows = [np.concatenate([np.array(Image.open(f"{OUT}/frames/{s}/frame_{i:03d}.png").crop(box).resize(size, Image.LANCZOS)) for i in IDS], 1)
            for s in sorted(os.listdir(f"{OUT}/frames"))]
    if name == "head":
        Image.fromarray(np.concatenate(rows)).save(f"{OUT}/dev/zoom_head.png")
    else:
        for k in (0, 2):
            Image.fromarray(np.concatenate(rows[k:k + 2])).save(f"{OUT}/dev/zoom_body_{k}.png")
Image.fromarray(np.concatenate([np.concatenate([np.array(Image.open(f"{OUT}/frames/{s}/frame_{i:03d}.png").crop((192, 830, 496, 1150)).resize((130, 137), Image.LANCZOS))
                                                for i in r], 1) for s in sorted(os.listdir(f"{OUT}/frames")) for r in (range(18), range(18, 36))])).save(f"{OUT}/dev/zoom_legs.png")
