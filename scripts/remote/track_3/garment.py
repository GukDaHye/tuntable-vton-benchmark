#!/usr/bin/env python3
"""One upper garment from its Front + Back photos: pattern, Mode 2 texture projection, Warp XPBD drape. Warm-swap step.

garment.py --id stripe --build <avatar build dir> --out <dir>      (run under gpu_lock_turntable.sh)
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from scipy import ndimage as ndi

import pattern as pt
from common import lin_to_lab, lin_to_srgb, srgb_to_lin

ATLAS = 4096
R = {"front": (0, 0, 2048, 2560), "back": (2048, 0, 4096, 2560), "slf": (0, 2560, 1024, 4000), "slb": (1024, 2560, 2048, 4000),
     "srf": (2048, 2560, 3072, 4000), "srb": (3072, 2560, 4096, 4000), "rib": (0, 4008, 4096, 4096)}
# Sizes in metres; lengths and band heights follow the photos, widths and sleeves are graded to this body.
# Landmarks in photo pixels (1790x2240), viewer-left side; mirrored about cx unless a right-hand list is given.
G = {
    "tee": dict(size=dict(length=0.662, chest=0.530, armpit_y=-0.232, shoulder_x=0.202, shoulder_y=-0.052, neck_w=0.084, neck_drop_front=0.088, neck_drop_back=0.020,
                          bicep=0.375, cuff=0.350, sleeve_under=0.132, rib=0.019, rib_ratio=(0.98, 0.90)),
                grid=dict(nl=16), fabric=dict(density=0.18, bend=2.2e-6, stretch=5000.0, friction=0.16, drag=2.0), stiffer=1.0, folds=0.004,
                mat=dict(roughness=0.86, sheen=0.12, bump_m=0.00035, thickness_m=0.0009)),
    "stripe": dict(file="stripe_longsleeve", size=dict(length=0.600, chest=0.480, armpit_y=-0.215, shoulder_x=0.196, shoulder_y=-0.050, neck_w=0.104, neck_drop_front=0.082, neck_drop_back=0.022,
                             bicep=0.335, cuff=0.225, sleeve_under=0.375, rib=0.010, rib_ratio=(0.99, 0.96)),
                   grid=dict(nl=46), fabric=dict(density=0.21, bend=3.5e-6, stretch=5000.0, friction=0.16, drag=2.0), stiffer=1.0, folds=0.0035,
                   mat=dict(roughness=0.84, sheen=0.12, bump_m=0.00035, thickness_m=0.0010),
                   cx=895, top=488, hem=1744, body=[(508, 720), (510, 900), (500, 1000), (487, 1200), (478, 1390), (470, 1560), (464, 1752)], shoulder=(470, 598),
                   outer=[(462, 606), (330, 1050), (238, 1370), (158, 1742)], inner=[(506, 890), (497, 1040), (480, 1300), (462, 1430), (368, 1768)], period=46.6),
    "sweatshirt": dict(file="sweatshirt_charcoal", size=dict(length=0.605, chest=0.560, armpit_y=-0.272, shoulder_x=0.232, shoulder_y=-0.066, neck_w=0.084, neck_drop_front=0.092, neck_drop_back=0.022,
                                 bicep=0.400, cuff=0.310, sleeve_under=0.348, rib=0.024, rib_ratio=(0.98, 0.88), hem_band=0.060, hem_gather=0.80, cuff_band=0.058, cuff_gather=0.60, band_stiff=3),
                       grid=dict(nl=48), fabric=dict(density=0.34, bend=2.6e-5, stretch=6000.0, friction=0.20, drag=2.5), stiffer=1.0, folds=0.004,
                       gain=[0.56, 0.56, 0.56], seam=(355, 900), mat=dict(roughness=0.88, sheen=0.07, bump_m=0.0006, thickness_m=0.0022),
                       cx=895, top=490, hem=1735, body=[(500, 800), (490, 1000), (456, 1150), (446, 1300), (441, 1400), (449, 1500), (471, 1640), (496, 1735)], shoulder=(415, 720),
                       outer=[(415, 735), (322, 1000), (242, 1250), (188, 1450), (175, 1600), (180, 1735)], inner=[(496, 830), (488, 1000), (453, 1150), (441, 1400), (438, 1515), (352, 1680), (322, 1758)]),
    "cardigan": dict(file="cardigan_burgundy", size=dict(length=0.575, chest=0.495, armpit_y=-0.210, shoulder_x=0.182, shoulder_y=-0.046, neck_w=0.080, neck_drop_front=0.106, neck_drop_back=0.022,
                               bicep=0.335, cuff=0.255, sleeve_under=0.392, rib=0.021, rib_ratio=(0.98, 0.89), hem_band=0.058, hem_gather=0.88, cuff_band=0.055, cuff_gather=0.72, band_stiff=3, placket=0.016),
                     grid=dict(nl=48), fabric=dict(density=0.27, bend=6.0e-6, stretch=4000.0, friction=0.20, drag=2.2), stiffer=1.0, folds=0.004,
                     gain=[0.60, 0.50, 0.57], seam=(330, 830), mat=dict(roughness=0.86, sheen=0.07, bump_m=0.0006, thickness_m=0.0016),
                     cx=893, top=468, hem=1682, body=[(535, 760), (512, 900), (482, 1000), (467, 1200), (464, 1450), (477, 1550), (494, 1682)], shoulder=(490, 570),
                     outer=[(490, 585), (392, 750), (312, 1000), (238, 1300), (203, 1500), (195, 1660), (200, 1790)], inner=[(528, 890), (482, 1000), (467, 1200), (464, 1475), (402, 1650), (362, 1806)],
                     buttons=(893, [661, 812, 962, 1110, 1259, 1407, 1557, 1634])),
}
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def polyline(P, t):
    P = np.asarray(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return np.stack([np.interp(t * s[-1], s, P[:, k]) for k in range(2)], -1), s[-1]


def grid_map(nodes, w, h):
    """Bilinear blow-up of a node grid (rows, cols, c) to pixels (h, w, c)."""
    r, c = nodes.shape[:2]
    y, x = np.meshgrid(np.linspace(0, r - 1, h), np.linspace(0, c - 1, w), indexing="ij")
    return np.stack([cv2.remap(nodes[..., k].astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR) for k in range(nodes.shape[2])], -1)


class Photo:
    def __init__(self, base, view):
        rgb = srgb_to_lin(cv2.imread(f"{base}_{view}_clean.png")[..., ::-1].astype(np.float32) / 255)
        m = cv2.imread(f"{base}_{view}_mask.png", 0) > 127
        m = cv2.erode(m.astype(np.uint8), np.ones((9, 9))) > 0
        self.m = cv2.GaussianBlur(cv2.erode(m.astype(np.float32), np.ones((9, 9))), (0, 0), 4)
        ij = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
        self.rgb = rgb[ij[0], ij[1]]                          # the cloth colour continues past the silhouette, no backdrop can enter

        self.patch = None

    def sample(self, xy):
        return cv2.remap(self.rgb, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_CUBIC)

    def sample_filled(self, xy, cx, cy, half=(150, 110), seam=None):
        """Like sample, but where the pattern reaches past the photographed cloth it gets real cloth from a clean patch (mirrored tiling)."""
        x, y = xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32)
        tri = lambda v, c, h: c + np.abs((v - c + h) % (4 * h) - 2 * h) - h
        a = self.sample(xy)
        b = cv2.remap(self.rgb, tri(x, cx, half[0]).astype(np.float32), tri(y, cy, half[1]).astype(np.float32), cv2.INTER_CUBIC)
        k = np.clip(cv2.remap(self.m, x, y, cv2.INTER_LINEAR), 0, 1)[..., None]
        if seam:                                              # the photographed armhole seam is not part of the body panel
            c0, w, yb = seam
            t = lambda v: np.clip(v, 0, 1)[..., None]
            k = k * (1 - t((np.abs(x - c0) - w) / 25) * t((yb - y) / 40))
        return a * k + b * (1 - k)


def panel_nodes(P, name, g, mirror_x):
    """Photo position of every node of the front/back panel."""
    F, s, k = P["flat"][name], P["size"], (g["hem"] - g["top"]) / P["size"]["length"]
    L = [g["shoulder"]] + g["body"]
    yb = np.array([p[1] for p in L], float)
    hw = np.array([g["cx"] - p[0] for p in L], float) - 10
    y = g["top"] - F[..., 1] * k
    lim = g["hem"] - 14
    y = np.where(y > lim, 2 * lim - y, y)                     # mirrored, not clamped: no streaks
    half = np.interp(y, yb, hw)
    width = np.abs(F[:, -1:, 0])                              # half width of each pattern row
    f = F[..., 0] / width
    up = y < g["shoulder"][1]
    half = np.where(up, np.interp(g["shoulder"][1], yb, hw) * np.ones_like(y), half)
    x = g["cx"] + (f * half if not up.all() else F[..., 0] * k)
    return np.stack([x * mirror_x + (1 - mirror_x) * 0, y], -1), k


def sleeve_nodes(P, name, g, view):
    """Front half (columns 0..na) and back half (na..2na) of a sleeve in their photos. Scale is kept from the cuff upward."""
    F, na = P["flat"][name], P["grid"]["na"]
    nl = P["grid"]["nl"]
    (_, lo), (_, li) = polyline(g["outer"], np.zeros(1)), polyline(g["inner"], np.zeros(1))
    k = (g["hem"] - g["top"]) / P["size"]["length"]
    cols = np.arange(na + 1) if view == "front" else np.arange(na, 2 * na + 1)
    a = cols / na if view == "front" else 2 - cols / na       # 0 underarm, 1 top fold
    out = np.zeros((nl + 1, na + 1, 2))
    below = F[..., 1] - (-P["size"]["sleeve_under"])          # distance to the cuff edge, m
    for j, c in enumerate(cols):
        d = below[:, c] * k
        d = np.where(d < 14, 28 - d, d)                                   # photo pixels up from the cuff
        po, _ = polyline(g["outer"], np.clip(1 - d / lo, 0.0, 1))
        pi, _ = polyline(g["inner"], np.clip(1 - d / li, 0.0, 1))
        e = 0.05 + 0.87 * a[j]
        out[:, j] = pi * (1 - e) + po * e
    # viewer-left sleeve in the front photo is the wearer's right one; in the back photo it is the left one
    right = name == "sleeve_right"
    if (view == "front") != right:
        out[..., 0] = 2 * g["cx"] - out[..., 0]
    return out


def flatten_light(c, sigma, share, mask=None):
    """Divide out slow shading of the flat-lay photo; its folds must not be baked into cloth that gets its own folds."""
    L = np.log(np.maximum(c @ LUM, 1e-4))
    w = np.ones_like(L) if mask is None else mask.astype(np.float32) + 1e-4
    b = lambda x: cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    low = b(L * w) / b(w)
    ref = np.median(L[mask] if mask is not None else L)
    return c * np.exp(-share * (low - ref))[..., None]


def straighten(c, Y, period, y0, rep):
    """Move stripes along the cloth so that every stripe lies at y0 + k * period for all columns. Y: pattern height per pixel (m)."""
    h, w = c.shape[:2]
    L = cv2.GaussianBlur(np.log(np.maximum(c @ LUM, 1e-3)), (0, 0), 3)
    hi = cv2.GaussianBlur(cv2.dilate(L, np.ones((int(1.3 * period / abs(np.median(np.diff(Y[:, w // 2])))), 1))), (0, 0), 20)
    dark = L < hi - 0.75
    st = 8
    cols = np.arange(st // 2, w, st)
    ctr = []
    for x in cols:
        d = np.diff(np.r_[0, dark[:, x].astype(np.int8), 0])
        a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        ln = (b - a) * abs(Y[0, x] - Y[-1, x]) / h
        ok = (ln > 0.18 * period) & (ln < 0.62 * period) & (a > 2) & (b < h - 2)
        m = np.clip(((a + b - 1) / 2)[ok], 0, h - 1)
        ctr.append(np.interp(m, np.arange(h), Y[:, x]))
    mid = len(cols) // 2
    idx = lambda y, off: np.round((y - y0 - off) / period)
    n_k = int(np.ptp(Y) / period) + 6
    off = np.full((len(cols), 2 * n_k), np.nan)
    base = np.median((ctr[mid] - y0 + period / 2) % period - period / 2) if len(ctr[mid]) else 0
    for rng_ in (range(mid, len(cols)), range(mid - 1, -1, -1)):
        prev = {}
        for i in rng_:
            for y in ctr[i]:
                near = min(prev, key=lambda k: abs(prev[k] - y)) if prev else None
                k = near if near is not None and abs(prev[near] - y) < 0.4 * period else int(idx(y, base if not prev else np.median([prev[q] - y0 - q * period for q in prev])))
                if abs(k) < n_k:
                    off[i, k + n_k] = y - y0 - k * period
            prev = {k - n_k: v + y0 + (k - n_k) * period for k, v in enumerate(off[i]) if np.isfinite(v)}
        if rng_.start == mid:
            pass
    med = np.nanmedian(off)
    good = np.isfinite(off) & (np.abs(off - np.nanmedian(off, 1, keepdims=True)) < 0.45 * period)
    w8 = good.astype(np.float32)
    f = lambda x: ndi.gaussian_filter(x, (3.0, 0.6), mode="nearest")
    O = f(np.where(good, off, 0) * w8) / np.maximum(f(w8), 1e-3)
    O2 = ndi.gaussian_filter(np.where(good, off, 0) * w8, (12, 2)) / np.maximum(ndi.gaussian_filter(w8, (12, 2)), 1e-4)
    k_ = np.clip(f(w8) / 0.2, 0, 1)
    O = O * k_ + np.where(ndi.gaussian_filter(w8, (12, 2)) > 1e-3, O2, med) * (1 - k_)
    # sample position: canonical height Y -> photo height Y + offset(column, Y)
    kk = (Y - y0) / period + n_k
    ci = np.broadcast_to((np.arange(w) - st / 2) / st, (h, w))
    D = ndi.map_coordinates(O, [np.clip(ci, 0, len(cols) - 1), np.clip(kk, 0, 2 * n_k - 1)], order=1)
    dy = np.gradient(Y, axis=0)
    rows = np.arange(h)[:, None] + D / dy
    out = cv2.remap(c, np.broadcast_to(np.arange(w), (h, w)).astype(np.float32), rows.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    rep.append({"stripes_tracked": int(good.any(0).sum()), "rms_shift_mm": round(float(np.sqrt(np.nanmean((off[good] - med) ** 2)) * 1000), 2)})
    return np.clip(out, 0.001, 1)


def canonical_stripes(c, Y, period, y0, ref, rep):
    """Two yarn colours with the photo's knit detail. Pixels whose colour contradicts the stripe phase (folds, silhouette) are replaced."""
    L = c @ LUM
    d = np.abs((Y - y0 + period / 2) % period - period / 2)   # distance to the stripe centre
    top = Y > np.quantile(Y, 0.93)
    mid = (d < 0.5 * period) & ~top
    b = np.linspace(0, 0.5, 26)
    prof = np.array([np.median(L[mid & (d >= u * period) & (d < v * period)][::7]) for u, v in zip(b[:-1], b[1:])])
    hw = float(np.interp(0.5 * (prof[0] + prof[-1]), np.maximum.accumulate(prof), (b[:-1] + b[1:]) / 2)) * period if ref is None else ref[2]
    if ref is None:
        ref = (np.median(c[d > hw + 0.1 * period][::11], 0), np.median(c[d < hw * 0.6][::11], 0) * 0.55, hw)      # 0.55: the scene exposure is set for the whites
    soft = 0.00025
    k = np.clip((d - hw) / (2 * soft) + 0.5, 0, 1)            # 0 navy, 1 cream
    out = np.zeros_like(c)
    inside = Y >= y0 - 0.45 * period                          # below the last stripe there is only cream
    k = np.where(inside, k, 1)
    for m, col in ((k > 0.5, ref[0]), (k <= 0.5, ref[1])):
        own = (col @ LUM) / (1.0 if col is ref[0] else 0.55)
        ok = m & (np.abs(np.log(np.maximum(L, 1e-4) / own)) < (0.30 if col is ref[0] else 0.9))
        w = ok.astype(np.float32)
        G_ = lambda x: cv2.GaussianBlur(x, (0, 0), 9)
        low = G_(np.where(ok, L, 0)) / np.maximum(G_(w), 1e-3)
        det = np.where(ok, np.clip(L / np.maximum(low, 1e-4), 0.8, 1.25), 1)
        out[m] = (col * det[..., None])[m]
        rep["photo_px_pct_" + ("cream" if col is ref[0] else "navy")] = round(float(ok.sum() / max(m.sum(), 1) * 100), 1)
    e = (np.abs(d - hw) < soft * 1.0) & inside
    out[e] = (ref[1] * (1 - k[..., None]) + ref[0] * k[..., None])[e]
    return out.astype(np.float32), ref


def pack_uv(P):
    """Per-corner atlas UV for P['quads'] (same order as pattern.build)."""
    na, out = P["grid"]["na"], []

    def rect(name, r, c, nr, nc):
        x0, y0, x1, y1 = R[name]
        pad = 3
        return np.stack([(x0 + pad + (x1 - x0 - 2 * pad) * c / nc) / ATLAS, 1 - (y0 + pad + (y1 - y0 - 2 * pad) * r / nr) / ATLAS], -1)
    for name, a in P["ids"].items():
        nr, nc = a.shape[0] - 1, a.shape[1] - 1
        r, c = np.indices((nr, nc))
        rr, cc = np.stack([r, r, r + 1, r + 1], -1).astype(float), np.stack([c, c + 1, c + 1, c], -1).astype(float)
        if name in ("front", "back"):
            uv = rect(name, nr - rr, cc, nr, nc)              # row 0 is the hem
        elif name == "rib":
            uv = rect("rib", rr, cc, nr, nc)
        else:
            k = "sl" if name == "sleeve_left" else "sr"
            uv = np.where((c < na)[..., None, None], rect(k + "f", rr, cc, nr, na), rect(k + "b", rr, cc - na, nr, na))
        uv = uv.reshape(-1, 4, 2)
        out.append(uv if P["sign"][name] > 0 else uv[:, ::-1])
    return np.concatenate(out)


def textures(P, gid, g, assets, out):
    """Albedo and height atlas. Mode 2: the front panel sees only the front photo, the back panel only the back photo."""
    t0, na = time.time(), P["grid"]["na"]
    alb, hgt = np.zeros((ATLAS, ATLAS, 3), np.float32), np.full((ATLAS, ATLAS), 0.5, np.float32)
    rng, rep = np.random.default_rng(1), {}
    size = lambda n: (R[n][2] - R[n][0], R[n][3] - R[n][1])

    def put(n, c, h=None):
        x0, y0, x1, y1 = R[n]
        alb[y0:y1, x0:x1] = c
        if h is not None:
            hgt[y0:y1, x0:x1] = h
    weave = lambda w, h, s: cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), s)
    if gid == "tee":
        photo = srgb_to_lin(cv2.imread(f"{assets}/preprocessed/user_fullbody_clean.png")[..., ::-1].astype(np.float32) / 255)
        px, white = g["px_m"], np.array([0.800, 0.795, 0.790], np.float32)
        for n in R:
            w, h = size(n)
            v = weave(w, h, 1.2)
            v = v / v.std()
            put(n, white * (1 + 0.012 * v[..., None]), 0.5 + 0.12 * v)
        # Lettering: ink coverage from the photo, enlarged 8x and re-sharpened, placed at its measured position on the front panel.
        x0, x1, y0, y1 = 326, 506, 384, 474
        L = photo[y0:y1, x0:x1] @ LUM
        up = cv2.resize(L, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
        bg = cv2.GaussianBlur(cv2.dilate(up, np.ones((61, 61))), (0, 0), 30)
        ink = np.clip((0.80 - up / bg) / 0.42, 0, 1)
        ink = ink * ink * (3 - 2 * ink)
        F = grid_map(P["flat"]["front"][::-1], *size("front"))
        hps = g["hps_px"]
        mx = (F[..., 0] / px + 416.0 - x0) * 8 - 4
        my = (-F[..., 1] / px / 1.045 + hps - y0) * 8 - 4
        a = cv2.remap(ink.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
        X0, Y0, X1, Y1 = R["front"]
        alb[Y0:Y1, X0:X1] = alb[Y0:Y1, X0:X1] * (1 - a) + np.array([0.022, 0.021, 0.023], np.float32) * a
        rep["ink_pixels_front"] = int((a > 0.5).sum())
        for (n, flat) in (("front", "front"), ("back", "back")):
            F = grid_map(P["flat"][flat][::-1], *size(n))
            d = np.abs(F[..., 1] + P["size"]["length"] - 0.021)
            X0, Y0, X1, Y1 = R[n]
            hgt[Y0:Y1, X0:X1] -= 0.5 * np.exp(-(d / 0.0007) ** 2)
        for n in ("slf", "slb", "srf", "srb"):
            F = grid_map(P["flat"]["sleeve_left"][:, :na + 1], *size(n))
            X0, Y0, X1, Y1 = R[n]
            hgt[Y0:Y1, X0:X1] -= 0.5 * np.exp(-((F[..., 1] + P["size"]["sleeve_under"] - 0.021) / 0.0007) ** 2)
        tone = white
    else:
        base = f"{assets}/preprocessed/garments/{g['file']}"
        ph = {v: Photo(base, v) for v in ("front", "back")}
        k = (g["hem"] - g["top"]) / P["size"]["length"]
        jobs = [("front", "front", P["flat"]["front"][::-1], None), ("back", "back", P["flat"]["back"][::-1], None)]
        nodes = {}
        for v in ("front", "back"):
            nodes[v], _ = panel_nodes(P, v, g, 1)
            nodes[v] = nodes[v][::-1]
        col, Yf = {}, {}
        take = (lambda v, xy, seam=None: ph[v].sample(xy)) if g.get("period") else (lambda v, xy, seam=None: ph[v].sample_filled(xy, g["cx"] - 170, 1050, seam=seam))
        for v in ("front", "back"):
            nd = nodes[v].copy()
            if v == "back":                                    # seen from behind, the wearer's left is on the viewer's left
                nd[..., 0] = 2 * g["cx"] - nd[..., 0]
            w, h = size(v)
            col[v] = take(v, grid_map(nd, w, h), seam=(g["cx"], *g["seam"]) if g.get("seam") else None)
            Yf[v] = grid_map(P["flat"][v][::-1], w, h)[..., 1]
        for side, s in (("sleeve_left", "sl"), ("sleeve_right", "sr")):
            for v, e in (("front", "f"), ("back", "b")):
                w, h = size(s + e)
                col[s + e] = take(v, grid_map(sleeve_nodes(P, side, g, v), w, h))
                c0 = slice(0, na + 1) if v == "front" else slice(na, 2 * na + 1)
                Yf[s + e] = grid_map(P["flat"][side][:, c0], w, h)[..., 1]
        ref = None
        for n in ("front", "back", "slf", "slb", "srf", "srb"):
            c = np.clip(col[n], 0.001, 1)
            if g.get("period"):
                m = (c @ LUM) > 0.30
                c = flatten_light(c, 40, 0.8, m)
                per = g["period"] / k
                # Body stripes are counted from the hem, sleeve stripes from the cuff: the same numbers for front and back halves.
                y0 = -P["size"]["length"] + 0.0095 if n in ("front", "back") else -P["size"]["sleeve_under"] + 0.0095
                c = straighten(c, Yf[n], per, y0, rep.setdefault("stripes", []))
                c = canonical_stripes(c, Yf[n], per, y0, ref, rep["stripes"][-1])
                c, ref = c
            else:
                btn = None
                if n == "front" and g.get("buttons"):          # keep the buttons out of the light estimate
                    bx, by = g["buttons"]
                    XY = grid_map(nodes["front"], *size("front"))
                    btn = np.ones(c.shape[:2], bool)
                    for b_ in by:
                        btn &= np.hypot(XY[..., 0] - bx, XY[..., 1] - b_) > 24
                c = flatten_light(c, 22, 0.85, btn)
                t = np.median(c.reshape(-1, 3), 0)
                ref = t if ref is None else ref
                c = c * ref / t
            Lc = np.log(np.maximum(c @ LUM, 1e-3))
            hp = Lc - cv2.GaussianBlur(Lc, (0, 0), 5)
            hp = np.clip(hp, -0.25, 0.25)
            if g.get("period"):
                v = weave(*c.shape[1::-1], 1.2)
                hp = 0.12 * v / v.std() * 0.5
            put(n, c, np.clip(0.5 + hp * 1.2, 0, 1))
        w, h = size("rib")
        x = np.linspace(0, P["neckline"], w)
        if g.get("period"):
            tone = ref[0]
            put("rib", np.broadcast_to(tone, (h, w, 3)) * (1 + 0.01 * rng.normal(0, 1, (h, w, 1))), None)
        else:
            tone = ref
            rib = 0.5 + 0.5 * np.sin(2 * np.pi * x / 0.0030)
            put("rib", tone * (0.86 + 0.24 * rib[None, :, None] ** 0.8) * (1 + 0.03 * rng.normal(0, 1, (h, w, 1))), np.broadcast_to(0.2 + 0.6 * rib[None], (h, w)))
    # Seam lines: armholes and the neck band, a fine shadow in the stitch groove
    line = lambda n, w_, d_: 1 - d_ * np.exp(-((np.arange(n) - 2) / w_) ** 2)[:, None, None].astype(np.float32)
    for n, w_, d_ in (("slf", 5, 0.30), ("slb", 5, 0.30), ("srf", 5, 0.30), ("srb", 5, 0.30), ("rib", 4, 0.38)):
        x0, y0, x1, y1 = R[n]
        alb[y0:y1, x0:x1] *= line(y1 - y0, w_, d_)
        hgt[y0:y0 + 14, x0:x1] = np.minimum(hgt[y0:y0 + 14, x0:x1], np.linspace(0, 1, 14)[:, None] ** 0.5)
    if gid == "tee":
        x0, y0, x1, y1 = R["rib"]
        r_ = 0.5 + 0.5 * np.sin(2 * np.pi * np.linspace(0, P["neckline"], x1 - x0) / 0.0024)
        alb[y0:y1, x0:x1] *= (0.93 + 0.06 * r_)[None, :, None]
        hgt[y0 + 14:y1, x0:x1] = (0.3 + 0.4 * r_)[None]
    cv2.imwrite(f"{out}/albedo.png", np.round(lin_to_srgb(alb) * 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cv2.imwrite(f"{out}/height.png", np.round(np.clip(hgt, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    # Side seams: front edge column against back edge column, both below the armpit
    from skimage.color import deltaE_ciede2000
    e = []
    for a_, b_ in ((slice(8, 60), slice(2048 + 8, 2048 + 60)), (slice(1988, 2040), slice(4036, 4088))):
        rows = slice(int(2560 * P["grid"]["na"] / (P["grid"]["na"] + P["grid"]["ns"])) + 20, 2540)
        f = lambda s_: cv2.GaussianBlur(alb[rows, s_].mean(1)[:, None], (1, 41), 0)[:, 0] if not g.get("period") else alb[rows, s_].mean(1)
        e.append(deltaE_ciede2000(lin_to_lab(f(a_)[None]), lin_to_lab(f(b_)[None])).ravel())
    e = np.concatenate(e)
    rep["side_seam_delta_e2000"] = {"mean": round(float(e.mean()), 3), "p95": round(float(np.percentile(e, 95)), 3)}
    rep["texture_sec"] = round(time.time() - t0, 2)
    return rep, tone


def body_numbers(v, dom, names, size, J):
    m = lambda *k: np.isin(dom, [i for i, n in enumerate(names) if n in k])
    tr = m("spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder", "neck", "left_arm", "right_arm")
    p = v[tr]
    sh = p[np.abs(np.abs(p[:, 0]) - size["neck_w"] - 0.004) < 0.008]
    i = sh[:, 2].argmax()
    top = float(sh[i, 2])
    ch = p[(np.abs(p[:, 2] - (top - 0.19)) < 0.02) & (np.abs(p[:, 0]) < 0.12)]
    yc = float((ch[:, 1].min() + ch[:, 1].max()) / 2)
    return dict(top=top + 0.010, yc=yc, ysh=float(sh[i, 1]), front=yc - float(ch[:, 1].min()) + 0.022, back=float(ch[:, 1].max()) - yc + 0.022)


def cap_hull(v, nr, nc):
    """Skirt hull closed at both ends so that inside and outside are defined everywhere."""
    top, bot = v[:nc].mean(0), v[-nc:].mean(0)
    q = np.arange(nr * nc).reshape(nr, nc)
    q = np.concatenate([q, q[:, :1]], 1)
    Q = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 4)
    t, b = nr * nc, nr * nc + 1
    c = np.arange(nc)
    d = (c + 1) % nc
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]], np.stack([np.full(nc, t), c, d], 1), np.stack([np.full(nc, b), (nr - 1) * nc + d, (nr - 1) * nc + c], 1)])
    V = np.concatenate([v, [top], [bot]])
    vol = np.einsum("ij,ij->i", V[T[:, 0]] - top, np.cross(V[T[:, 1]] - top, V[T[:, 2]] - top)).sum()
    return V, T if vol > 0 else T[:, ::-1]


def pinch_pads(v, quads, dom, names):
    """Where arm and trunk nearly touch in the final pose, sleeve and body cloth do not fit between the full contact offsets: shrink them."""
    from scipy.spatial import cKDTree
    pad = np.zeros(len(v))
    tr = np.isin(dom, [i for i, n in enumerate(names) if n.startswith("spine") or n in ("hips", "left_shoulder", "right_shoulder", "left_leg", "right_leg")])
    for s in ("left", "right"):
        ar = np.isin(dom, [i for i, n in enumerate(names) if n.startswith(s) and any(k in n for k in ("_arm", "_elbow", "_hand"))])
        for a, b in ((ar, tr), (tr, ar)):
            d, _ = cKDTree(v[b]).query(v[a])
            pad[a] = np.minimum(pad[a], np.clip((d - 0.016) / 2, -0.0032, 0))
    for _ in range(6):
        pad_n, c = np.zeros(len(v)), np.zeros(len(v))
        m = pad[quads].mean(1)
        for k in range(4):
            np.add.at(pad_n, quads[:, k], m), np.add.at(c, quads[:, k], 1)
        pad = np.where(c > 0, pad_n / np.maximum(c, 1), pad)
    return pad


def drape(gid, g, bd, of, out, quick):
    import warp as wp

    import cloth
    wp.config.quiet = True
    wp.init()
    dev = "cuda:0"
    names = [str(x) for x in bd["joint_names"]]
    seq = bd["seq"].astype(float)
    J = dict(zip(names, bd["seq_joints"][0]))
    sk = bd["skin"]
    q = bd["quads"][sk[bd["quads"]].all(1)]
    body = cloth.Body(seq[0], q[:, ::1], dev)
    vol = np.einsum("ij,ij->i", seq[0][body.tri[:, 0]], np.cross(seq[0][body.tri[:, 1]], seq[0][body.tri[:, 2]])).sum()
    if vol < 0:
        body = cloth.Body(seq[0], q[:, ::-1], dev)
    pad = pinch_pads(seq[-1], bd["quads"], bd["dom"], names)
    body.pad.assign(pad.astype(np.float32))
    nc = 360
    hv, ht = cap_hull(of["hull_v"].astype(float), len(of["hull_v"]) // nc, nc)
    hull = cloth.Body.__new__(cloth.Body)
    hull.v, hull.tri = hv, ht
    hull.mesh = wp.Mesh(points=wp.array(hv.astype(np.float32), dtype=wp.vec3, device=dev), indices=wp.array(ht.ravel().astype(np.int32), dtype=int, device=dev))
    hull.pad, hull.grip = (wp.array(np.full(len(hv), k, np.float32), dtype=float, device=dev) for k in (0.002, 1.0))
    P0 = pt.build(1, size=g["size"], grid=g["grid"], hem_ratio=g.get("hem_ratio", 1.0))
    X = pt.initial_shape(P0, J, body_numbers(seq[0], bd["dom"], names, g["size"], J))
    np.save(f"{out}/_start.npy", X)
    t = time.time()
    c0 = cloth.Tee(P0, body, dev, g["fabric"], 32, 12, g["stiffer"], hull)
    N = pt.vertex_normals(X, c0.T)
    X = pt.fold_seeds(P0, X, N, g["folds"])
    log = {"coarse_setup": round(time.time() - t, 2)}
    t = time.time()
    X, s1 = c0.settle(X, 44, grow=20, level=0.6)
    log["strain_arms_out"] = c0.strain(X)["grain_p50_p95_p99_max"]
    log["neck_ring_arms_out_m"] = [round(float(np.linalg.norm(np.diff(X[a_], axis=0), axis=1).sum()), 3) for a_ in P0["ids"]["rib"]]
    np.save(f"{out}/_armsout.npy", X)
    X, s2 = c0.settle(X, len(seq) + 26, path=seq, damp=((0, 1), (6, 14)), keep=True)
    log["coarse_sim"] = round(time.time() - t, 2)
    if quick:
        return P0, X, c0, body, hull, {**log, "speed": [s1[-1], s2[-1]]}
    t = time.time()
    P1 = pt.build(2, size=g["size"], grid=g["grid"], hem_ratio=g.get("hem_ratio", 1.0))
    c1 = cloth.Tee(P1, body, dev, g["fabric"], 48, 16, g["stiffer"], hull)
    log["fine_setup"] = round(time.time() - t, 2)
    t = time.time()
    X, s3 = c1.settle(pt.upsample(P0, P1, X), 34, grow=4, damp=((0, 0.3, 0.7, 1), (40, 8, 8, 40)))
    log["fine_sim"] = round(time.time() - t, 2)
    return P1, X, c1, body, hull, {**log, "speed": [s1[-1], s2[-1], s3[-1]]}


def push_out(X, T, body, hull, dev, want=0.0012, rounds=25):
    """Final contact projection: vertices, edge midpoints and face centres that ended inside a collider are moved to its surface."""
    import warp as wp

    @wp.kernel
    def near(m: wp.uint64, p: wp.array(dtype=wp.vec3), o: wp.array(dtype=float), n: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        q = wp.mesh_query_point_sign_normal(m, p[i], 0.5)
        d = p[i] - wp.mesh_eval_position(m, q.face, q.u, q.v)
        l = wp.length(d)
        o[i] = q.sign * l
        n[i] = wp.mesh_eval_face_normal(m, q.face)
        if l > 1.0e-5:
            n[i] = d / l * q.sign
    X, K = X.copy(), [T[:, [0, 0, 0]], T[:, [1, 1, 1]], T[:, [2, 2, 2]], T[:, [0, 1, 1]], T[:, [1, 2, 2]], T[:, [2, 0, 0]], T]
    K = np.concatenate(K)
    moved = np.zeros(len(X), bool)
    for _ in range(rounds):
        S = (X[K[:, 0]] + X[K[:, 1]] + X[K[:, 2]]) / 3
        S[3 * len(T):6 * len(T)] = (X[K[3 * len(T):6 * len(T), 0]] + X[K[3 * len(T):6 * len(T), 1]]) / 2
        D, C = np.zeros_like(X), np.zeros(len(X))
        for m in (body.mesh, hull.mesh):
            o, n = wp.zeros(len(S), dtype=float, device=dev), wp.zeros(len(S), dtype=wp.vec3, device=dev)
            wp.launch(near, len(S), [m.id, wp.array(S.astype(np.float32), dtype=wp.vec3, device=dev)], [o, n], device=dev)
            o, n = o.numpy(), n.numpy()
            b = np.flatnonzero(o < want)
            u = n[b] * np.minimum(want + 2e-4 - o[b], 0.003)[:, None]
            for k in range(3):
                np.add.at(D, K[b, k], u), np.add.at(C, K[b, k], 1)
        if not C.any():
            break
        X += D / np.maximum(C, 1)[:, None]
        moved |= C > 0
    return X, int(moved.sum())


def measure(P, X, c, body, hull, bd, of):
    """Clipping on dense surface samples, clearance, strain, and which body vertices the clothes cover."""
    import warp as wp
    dev = "cuda:0"
    T = c.T
    rng = np.random.default_rng(0)
    a = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1)
    k = rng.choice(len(T), 200_000, p=a / a.sum())
    b = rng.dirichlet([1, 1, 1], len(k))
    S = np.einsum("nk,nkd->nd", b, X[T[k]])

    @wp.kernel
    def sd(m: wp.uint64, p: wp.array(dtype=wp.vec3), o: wp.array(dtype=float)):
        i = wp.tid()
        q = wp.mesh_query_point_sign_normal(m, p[i], 0.5)
        o[i] = q.sign * wp.length(p[i] - wp.mesh_eval_position(m, q.face, q.u, q.v))

    def dist(mesh, p):
        o = wp.zeros(len(p), dtype=float, device=dev)
        wp.launch(sd, len(p), [mesh.id, wp.array(p.astype(np.float32), dtype=wp.vec3, device=dev)], [o], device=dev)
        return o.numpy()
    db, dh = dist(body.mesh, S), dist(hull.mesh, S)
    rep = {"clipping_pct_body": round(float((db < 0).mean() * 100), 4), "clipping_pct_skirt_hull": round(float((dh < 0).mean() * 100), 4),
           "clearance_mm_p5_p50_p95": [round(float(v) * 1000, 1) for v in np.percentile(db, [5, 50, 95])], "samples": len(S)}
    # Cover test: rays from the skin outward, against the garment and the skirt
    V, q = bd["v"].astype(float), bd["quads"]
    n = np.zeros_like(V)
    f = np.cross(V[q[:, 2]] - V[q[:, 0]], V[q[:, 3]] - V[q[:, 1]])
    for j in range(4):
        np.add.at(n, q[:, j], f)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if np.einsum("ij,ij->i", V - V.mean(0), n).mean() < 0:
        n = -n
    sq = of["skirt_q"]
    W = np.concatenate([X, of["skirt_v"]])
    TT = np.concatenate([T, sq[:, [0, 1, 2]] + len(X), sq[:, [0, 2, 3]] + len(X)])
    cm = wp.Mesh(points=wp.array(W.astype(np.float32), dtype=wp.vec3, device=dev), indices=wp.array(TT.ravel().astype(np.int32), dtype=int, device=dev))

    @wp.kernel
    def ray(m: wp.uint64, p: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), o: wp.array(dtype=int)):
        i = wp.tid()
        q = wp.mesh_query_ray(m, p[i], d[i], 0.12)
        o[i] = wp.where(q.result, 1, 0)
    cov = np.ones(len(V), bool)
    t1 = np.cross(n, [0.3, 0.5, 0.81])
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-9)
    t2 = np.cross(n, t1)
    for u, w in ((0, 0), (0.9, 0), (-0.9, 0), (0, 0.9), (0, -0.9)):
        d = n + u * t1 + w * t2
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = wp.zeros(len(V), dtype=int, device=dev)
        wp.launch(ray, len(V), [cm.id, wp.array((V - 0.001 * n).astype(np.float32), dtype=wp.vec3, device=dev), wp.array(d.astype(np.float32), dtype=wp.vec3, device=dev)], [o], device=dev)
        cov &= o.numpy() > 0
    names = [str(x) for x in bd["joint_names"]]
    cov &= ~np.isin(bd["dom"], [i for i, s in enumerate(names) if "hand" in s or "head" in s or "eye" in s])
    for _ in range(3):                                         # keep a rim of skin under every edge
        bad = np.zeros(len(V), bool)
        bad[q[~cov[q].all(1)]] = True
        cov &= ~bad
    rep["body_vertices_hidden_under_clothes"] = int(cov.sum())
    return rep, cov


def buttons(P, X, g, T):
    """Eight shallow four-hole discs on the front placket, following the draped cloth."""
    F, a, r = P["flat"]["front"], P["ids"]["front"], P["ids"]["rib"]
    k = (g["hem"] - g["top"]) / P["size"]["length"]
    N = pt.vertex_normals(X, T)
    n_ = 28
    th = np.linspace(0, 2 * np.pi, n_, endpoint=False)
    prof = [(0.0, 0.0012), (0.45, 0.0012), (0.62, 0.0014), (0.78, 0.0024), (0.93, 0.0022), (1.0, 0.0012), (1.0, -0.001)]
    V, Q = [], []
    rad = 14.0 / k
    for by in g["buttons"][1]:
        y = -(by - g["top"]) / k
        x = (g["buttons"][0] - g["cx"]) / k
        d = np.hypot(F[..., 0] - x, F[..., 1] - y)
        i = np.unravel_index(d.argmin(), d.shape)
        if d[i] > 0.008:                                       # the top button sits on the neck rib
            j = np.abs(F[-1][:, 0] - x).argmin()
            c0 = a[-1, j]
            col = np.flatnonzero(r[0] == c0)[0]
            row = r.shape[0] // 2
            p, n = X[r[row, col]], N[r[row, col]]
        else:
            w = np.exp(-(d / 0.004) ** 2)
            p = (X[a] * w[..., None]).sum((0, 1)) / w.sum()
            n = (N[a] * w[..., None]).sum((0, 1))
            n /= np.linalg.norm(n)
        t = np.cross([0, 0, 1.0], n)
        t /= np.linalg.norm(t)
        b = np.cross(n, t)
        off = len(V) * 0 + sum(len(v) for v in V)
        ring = np.concatenate([p + n * (0.0022 + h) + rad * max(q, 0.02) * (np.cos(th)[:, None] * t + np.sin(th)[:, None] * b) for q, h in prof])
        i0 = np.arange(len(prof) * n_).reshape(len(prof), n_)
        i0 = np.concatenate([i0, i0[:, :1]], 1) + off
        V.append(ring)
        Q.append(np.stack([i0[:-1, :-1], i0[1:, :-1], i0[1:, 1:], i0[:-1, 1:]], -1).reshape(-1, 4))
    return np.concatenate(V), np.concatenate(Q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True, choices=list(G))
    ap.add_argument("--build", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="coarse mesh only")
    ap.add_argument("--texture-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0, g = time.time(), dict(G[a.id])
    bd, of = dict(np.load(f"{a.build}/body.npz")), dict(np.load(f"{a.build}/outfit.npz"))
    g["px_m"], g["hps_px"] = float(bd["px_m"]), 322.0
    r = 1 if a.quick else 2
    P = pt.build(r, size=g["size"], grid=g["grid"], hem_ratio=1.0)
    tex, tone = textures(P, a.id, g, a.assets, a.out)
    t_build = time.time() - t0
    if a.texture_only:
        print(json.dumps(tex))
        return
    t1 = time.time()
    P, X, c, body, hull, log = drape(a.id, g, bd, of, a.out, a.quick)
    t_sim = time.time() - t1
    X, n_mv = push_out(X, c.T, body, hull, "cuda:0")
    log["projected_vertices"] = n_mv
    t_sim = time.time() - t1
    t2 = time.time()
    m, hide = measure(P, X, c, body, hull, bd, of)
    ex = {}
    if g.get("buttons"):
        ex["btn_v"], ex["btn_q"] = buttons(P, X, g, c.T)
    json.dump(g.get("gain", [1.0, 1.0, 1.0]), open(f"{a.out}/gain.json", "w"))      # render exposure -> photo colour
    np.savez_compressed(f"{a.out}/garment.npz", v=X, quads=P["quads"], uv=pack_uv(P), piece=P["piece"], hide=hide, **ex)
    ext = {"hem_z_m": round(float(X[P["ids"]["front"][0]][:, 2].mean()), 3), "hem_half_width_m": round(float(np.abs(X[P["ids"]["front"][0]][:, 0]).max()), 3)}
    rep = {"id": a.id, "mode": "mode2_front_back" if a.id != "tee" else "photo_reconstruction", "vertices": len(X), "quads": len(P["quads"]), "size_m": g["size"], "fabric": g["fabric"], "material": g["mat"],
           "garment_build_sec": round(t_build + time.time() - t2, 2), "warp_xpbd_sec": round(t_sim, 2), "sim_log": log, "strain_pct": c.strain(X), **m, **ext, "texture": tex, "buttons": len(g["buttons"][1]) if g.get("buttons") else 0}
    json.dump(rep, open(f"{a.out}/garment.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("id", "vertices", "garment_build_sec", "warp_xpbd_sec", "sim_log", "clipping_pct_body", "clipping_pct_skirt_hull", "clearance_mm_p5_p50_p95", "strain_pct", "hem_z_m", "hem_half_width_m", "texture")}))


if __name__ == "__main__":
    main()
