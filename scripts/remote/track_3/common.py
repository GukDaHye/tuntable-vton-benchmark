"""Shared CPU helpers for the Phase 1 texture stages (numpy / scipy / cv2)."""
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi

RES = 4096
HF = os.environ.get("HF_HOME", "/home/higgs/turntable-vton-bench/cache/hf")


def gnm_topology():
    z = np.load(sorted(glob.glob(f"{HF}/hub/models--google--gnm-v4/snapshots/*/v4_0/gnm_head.npz"))[-1])
    groups = {n: z["vertex_groups"][i] for i, n in enumerate(z["vertex_group_names"])}
    return z["quads"], z["quad_uvs"], groups, z["mirror_indices"]


def smooth_normals(v, quads):
    n = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    out = np.zeros_like(v)
    for k in range(4):
        np.add.at(out, quads[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def raster(tri2d, w, h, depth=None):
    """Rasterise (T,3,2) pixel-space triangles. Returns triangle index (-1 empty), barycentrics, z-buffer."""
    idx = np.full((h, w), -1, np.int32)
    bary = np.zeros((h, w, 3), np.float32)
    zb = np.full((h, w), np.inf, np.float32)
    lo = np.maximum(np.floor(tri2d.min(1) - 0.5).astype(int), 0)
    hi = np.minimum(np.ceil(tri2d.max(1) + 0.5).astype(int), [w - 1, h - 1])
    a, b, c = tri2d[:, 0], tri2d[:, 1], tri2d[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    for i in np.where((np.abs(den) > 1e-12) & (hi >= lo).all(1))[0]:
        x = np.arange(lo[i, 0], hi[i, 0] + 1) + 0.5 - c[i, 0]
        y = (np.arange(lo[i, 1], hi[i, 1] + 1) + 0.5 - c[i, 1])[:, None]
        l0 = ((b[i, 1] - c[i, 1]) * x + (c[i, 0] - b[i, 0]) * y) / den[i]
        l1 = ((c[i, 1] - a[i, 1]) * x + (a[i, 0] - c[i, 0]) * y) / den[i]
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-5) & (l1 >= -1e-5) & (l2 >= -1e-5)
        if not m.any():
            continue
        s = (slice(lo[i, 1], hi[i, 1] + 1), slice(lo[i, 0], hi[i, 0] + 1))
        if depth is not None:  # perspective-correct depth
            q = l0 / depth[i, 0] + l1 / depth[i, 1] + l2 / depth[i, 2]
            z = 1 / np.maximum(q, 1e-9)
            m &= z < zb[s]
            zb[s][m] = z[m]
        idx[s][m] = i
        bary[s][m] = np.stack([l0, l1, l2], -1)[m]
    return idx, bary, zb


def interp(attr, tris, idx, bary):
    """Per-pixel interpolation of a per-vertex attribute; zeros where empty."""
    a = attr[tris]  # T,3[,C]
    m = idx >= 0
    v = np.einsum("nk,nk...->n...", bary[m], a[idx[m]].astype(np.float32))
    out = np.zeros(idx.shape + v.shape[1:], np.float32)
    out[m] = v
    return out


def blur(x, sigma):
    """Gaussian blur; large sigmas run on a reduced copy."""
    if sigma < 0.3:
        return x.copy()
    f = max(1, int(sigma // 6))
    if f == 1:
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    h, w = x.shape[:2]
    s = cv2.resize(x, (w // f, h // f), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), sigma / f, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC)


def masked_blur(x, w, sigma):
    """Normalised convolution: blur of x using only pixels with weight w."""
    d = blur(w.astype(np.float32), sigma)
    n = blur(x * (w[..., None] if x.ndim == 3 else w), sigma)
    return n / np.maximum(d[..., None] if x.ndim == 3 else d, 1e-4), d


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def pad(img, covered):
    """Extend values into empty texels so that filtering at UV borders stays clean."""
    ind = ndi.distance_transform_edt(~covered, return_distances=False, return_indices=True)
    return img[ind[0], ind[1]]


def noise3(points_mm, scale_mm, seed):
    """Smooth zero-mean unit-variance noise as a function of 3D position (no UV seams)."""
    lat = np.random.default_rng(seed).standard_normal((96, 96, 96)).astype(np.float32)
    p = points_mm / scale_mm + 17.3 * (seed % 5)
    chunks = np.array_split(np.arange(len(p)), 16)
    f = lambda c: ndi.map_coordinates(lat, p[c].T, order=3, mode="grid-wrap", prefilter=False)
    with ThreadPoolExecutor(16) as ex:
        v = np.concatenate(list(ex.map(f, chunks)))
    return ((v - v.mean()) / v.std()).astype(np.float32)


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055).astype(np.float32)


def lin_to_lab(x):
    return cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_LRGB2Lab)


def lab_to_lin(x):
    return np.clip(cv2.cvtColor(x.astype(np.float32), cv2.COLOR_Lab2LRGB), 0, 1)


def save_rgb(path, lin):
    """Linear RGB -> 8-bit sRGB PNG, with half-LSB dither against banding."""
    s = lin_to_srgb(lin) * 255
    s += np.random.default_rng(0).uniform(-0.5, 0.5, s.shape[:2])[..., None]
    cv2.imwrite(path, np.clip(np.round(s), 0, 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])


def save_gray(path, x, bits=8):
    m = 255 if bits == 8 else 65535
    cv2.imwrite(path, np.round(np.clip(x, 0, 1) * m).astype(np.uint8 if bits == 8 else np.uint16),
                [cv2.IMWRITE_PNG_COMPRESSION, 2])
