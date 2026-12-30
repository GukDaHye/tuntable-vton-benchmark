#!/usr/bin/env python3
"""Studio plate: the photo's own backdrop without the person. Each row's luminance is a parabola fitted beside the figure, one backdrop hue. CPU."""
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

im = cv2.imread(sys.argv[1]).astype(np.float32)
H, W = im.shape[:2]
m = np.ones((H, W), bool)
m[100:1135, 185:535] = False
m[840:1160, 200:690] = False                              # feet and their shadow
L = im @ np.array([0.114, 0.587, 0.299], np.float32)
hue = np.median(im[m] / L[m][:, None], 0)
x = np.linspace(-1, 1, W)
A = np.stack([np.ones(W), x, x * x], 1)
C = np.zeros((H, 3))
for y in range(H):
    a = A[m[y]]
    C[y] = np.linalg.solve(a.T @ a + np.diag([0, 0.5, 12.0]), a.T @ L[y][m[y]] - a.T @ np.full(m[y].sum(), 0.0))
C = gaussian_filter1d(C, 26, axis=0, mode="nearest")
out = (C @ A.T)[..., None] * hue
out += np.random.default_rng(0).normal(0, 0.8, (H, W, 1))
cv2.imwrite(sys.argv[2], np.clip(out + 0.5, 0, 255).astype(np.uint8))
print("plate mean rgb", out.mean((0, 1))[::-1].round(1), "fit residual (levels)", round(float(np.abs((C @ A.T) - L)[m].mean()), 2))
