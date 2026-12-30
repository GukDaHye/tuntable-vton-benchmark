#!/usr/bin/env python3
"""Short see-through bob as real strands, authored from the photo's silhouette. numpy, CPU. No learned hair model.

Every strand lives in (azimuth, m, layer) around the head: m = 0 at the parting point, 1 at brow height, 2 at the hem of the bob.
Layer 0 is the scalp, layer 1 the outer silhouette read on the photo. Azimuth 0 = front (-Y), + toward subject-left (+X).
"""
import argparse
import json
import time

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from body_model import load

NP, NM, K = 97, 161, 40
# (height above chin, half width) of the hair silhouette in the photo, in photo pixels.
SIL = np.array([[156, 0], [147, 23], [134, 39], [109, 55], [84, 65], [59, 71.5], [44, 69], [26, 62], [9, 56], [-13, 49]], float)


def ray_table(V, T, C, dirs):
    """Distance from C to the outermost hit of the head mesh along each direction (brute force, chunked)."""
    a, e1, e2 = V[T[:, 0]] - C, V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    out = np.zeros(len(dirs))
    for i, d in enumerate(dirs):
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-14
        s = -a
        u = (s * p).sum(1) / np.where(ok, det, 1)
        qv = np.cross(s, e1)
        v = (qv @ d) / np.where(ok, det, 1)
        t = (e2 * qv).sum(1) / np.where(ok, det, 1)
        h = ok & (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0002) & (t > 0)
        out[i] = t[h].max() if h.any() else np.nan
    return out


def resample(P, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, P[:, k]) for k in range(2)], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--photo", required=True)
    ap.add_argument("--count", type=int, default=62000)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    t0, rng = time.time(), np.random.default_rng(a.seed)
    d = np.load(f"{a.dir}/body.npz")
    h = load("gnm_head")
    G = {str(n): h["vertex_groups"][i] > 0.5 for i, n in enumerate(h["vertex_group_names"])}
    V = d["v"][d["head_map"]]
    q = h["quads"][G["skin_exterior"][h["quads"]].all(1)]
    noear = q[~G["ears"][q].any(1)]
    T = np.concatenate([noear[:, [0, 1, 2]], noear[:, [0, 2, 3]]])
    s = float(d["px_m"])
    chin, crown = V[G["chin_region"], 2].min(), V[:, 2].max()
    brow = max(V[G["left_brow_region"], 2].max(), V[G["right_brow_region"], 2].max())
    eye = V[G["eyes"], 2].mean()
    front, back = V[G["forehead_region"], 1].min(), V[V[:, 2] > eye, 1].max()
    C = np.array([0, front + 0.42 * (back - front), brow])
    pole_y = front + 0.36 * (back - front)                     # parting point, forward of the crown as in the photo
    bot = chin - 0.022

    # --- inner (scalp) and outer (silhouette) profile for every azimuth ----------------------------------------
    phis = np.radians(np.linspace(-180, 180, NP))
    half = PchipInterpolator(SIL[::-1, 0] * s + chin, SIL[::-1, 1] * s)
    zz = np.linspace(-13, 156, 340) * s + chin                 # no kink at the widest point
    half = PchipInterpolator(zz, gaussian_filter1d(half(zz), 10, mode="nearest") * np.clip((156 * s + chin - zz) / (6 * s), 0, 1) ** 0.5)
    inner, outer = np.zeros((NP, NM, 2)), np.zeros((NP, NM, 2))
    nt = (NM - 1) // 2
    al = np.linspace(0, np.pi / 2, 60)
    zs = np.linspace(brow, bot, 40)
    top_z = crown + 0.013
    pole = np.array([0, pole_y, 0])
    # Rays start on the vertical axis through the parting point, so that m = 0 is one point for all azimuths.
    C = np.array([0, pole_y, brow])
    dirs = np.array([[np.sin(p) * np.sin(x), -np.cos(p) * np.sin(x), np.cos(x)] for p in phis for x in al])
    r = ray_table(V, T, C, dirs).reshape(NP, 60)
    low = np.array([[np.sin(p), -np.cos(p), 0] for p in phis])
    rl = np.stack([ray_table(V, T, np.array([0, pole_y, z]), low) for z in zs], 1)
    EQB, EQF = np.nanmax(rl[0]), np.nanmax(rl[NP // 2][:6])         # head depth behind / before the axis at brow height
    for i, p in enumerate(phis):
        r[i] = np.interp(al, al[np.isfinite(r[i])], r[i][np.isfinite(r[i])])
        ok = np.isfinite(rl[i])
        rl[i] = np.interp(zs[::-1], zs[ok][::-1], rl[i][ok][::-1])[::-1]
        A = np.stack([r[i] * np.sin(al), brow + r[i] * np.cos(al)], 1)
        c, sn = np.cos(p), abs(np.sin(p))
        eq = A[-1, 0]
        side, bk = sn ** 2, max(-c, 0) ** 2
        fr = max(c, 0) ** 2
        t = (brow - zs) / (brow - bot)
        # Below the brow: hair hangs from the widest point and only gently follows the neck.
        hang = eq * (1 - (0.10 * side + 0.34 * bk) * t ** 1.6)
        rin = np.maximum(gaussian_filter1d(rl[i], 2) * (fr + (1 - fr) * (t < 0.55)), hang * (1 - fr)) + 0.003
        inner[i, :nt + 1], inner[i, nt:] = resample(A, nt + 1), resample(np.stack([rin, zs], 1), nt + 1)
        # Outer: one superellipse per height. Half width from the photo, back a round bob, front close to the forehead.
        def ring(z, base, sa, tt):
            hw = np.maximum(half(np.clip(z, None, SIL[0, 0] * s + chin)), 0.002)
            bd = (EQB + 0.026) * (sa ** 0.80 if tt is None else 1 - 0.27 * tt ** 1.8)
            fd = (EQF + 0.013) * (sa ** 0.95 if tt is None else 1.0)
            dp = np.maximum(bd if c < 0 else fd, 0.002)
            return np.maximum((np.abs(sn / hw) ** 2.2 + np.abs(c / dp) ** 2.2) ** (-1 / 2.2), base)
        zt = brow + (top_z - brow) * np.cos(al)
        O = np.stack([ring(zt, A[:, 0] + 0.004, np.sin(al), None), zt], 1)
        O[0] = [0, top_z]
        L = np.stack([ring(zs, rl[i] * (fr + (1 - fr) * (t < 0.5)) + 0.005, 1.0, t), zs], 1)
        O[-1] = L[0]
        O[:, 0] = np.maximum.accumulate(O[:, 0])
        outer[i, :nt + 1], outer[i, nt:] = resample(O, nt + 1), resample(L, nt + 1)
    outer = np.maximum(outer, 0)
    m_ax = np.linspace(0, 2, NM)
    fin, fout = (RegularGridInterpolator((phis, m_ax), x, bounds_error=False, fill_value=None) for x in (inner, outer))
    wrap = lambda p: (p + np.pi) % (2 * np.pi) - np.pi

    def place(phi, m, lay):
        phi = wrap(phi)
        pt = np.stack([phi, np.clip(m, 0, 2)], -1)
        x = fin(pt) * (1 - lay[..., None]) + fout(pt) * lay[..., None]
        x[..., 1] -= np.maximum(m - 2, 0) * (brow - bot)
        return np.stack([x[..., 0] * np.sin(phi), pole_y - x[..., 0] * np.cos(phi), x[..., 1]], -1)

    # --- roots -------------------------------------------------------------------------------------------------
    qz = V[q].mean(1)
    ar = np.linalg.norm(np.cross(V[q[:, 2]] - V[q[:, 0]], V[q[:, 3]] - V[q[:, 1]]), axis=1) / 2
    ph = np.arctan2(qz[:, 0], -(qz[:, 1] - pole_y))
    hl = PchipInterpolator(np.radians([0, 25, 50, 68, 84, 100, 125, 150, 180]),
                           np.array([crown - 0.052, crown - 0.054, crown - 0.068, brow - 0.004, eye - 0.012, eye - 0.004, eye - 0.035, chin + 0.036, chin + 0.022]))
    ok = (qz[:, 2] > hl(np.abs(ph))) & ~G["ears"][q].any(1)
    Vn = np.cross(V[q[:, 2]] - V[q[:, 0]], V[q[:, 3]] - V[q[:, 1]])
    f = rng.choice(np.flatnonzero(ok), a.count, p=ar[ok] / ar[ok].sum())
    u, v = rng.random((2, a.count, 1))
    Q = V[q[f]]
    root = (1 - u) * (1 - v) * Q[:, 0] + u * (1 - v) * Q[:, 1] + u * v * Q[:, 2] + (1 - u) * v * Q[:, 3]
    p0 = np.arctan2(root[:, 0], -(root[:, 1] - pole_y))
    rho = np.hypot(root[:, 0], root[:, 1] - pole_y)
    cand = np.linspace(0, 1.75, 200)
    I = np.stack([fin(np.stack([p0, np.full(len(p0), c)], 1)) for c in cand], 1)
    m0 = cand[((I[..., 0] - rho[:, None]) ** 2 + (I[..., 1] - root[:, 2:3]) ** 2).argmin(1)]

    # --- locks: strands gather toward a shared path at their tips ------------------------------------------------
    absd = lambda p: np.degrees(np.abs(p))
    end_of = PchipInterpolator([0, 16, 27, 36, 46, 57, 66, 80, 110, 145, 180], [1.15, 1.17, 1.25, 1.40, 1.58, 1.78, 1.96, 2.00, 1.98, 1.96, 1.95])
    n_l = 620
    li = rng.choice(a.count, n_l, replace=False)
    feat = np.stack([np.sin(p0) * (0.25 + m0), np.cos(p0) * (0.25 + m0), 0.5 * m0], 1)
    _, lock = cKDTree(feat[li]).query(feat + rng.normal(0, 0.012, feat.shape))
    lp, lm = p0[li], m0[li]
    lend = end_of(absd(lp)) + rng.normal(0, 0.050, n_l)
    llay = np.clip(1.0 - 0.60 * np.clip(lm - 0.25, 0, 1.5) / 1.5 + rng.normal(0, 0.08, n_l), 0.12, 1.04)
    # The parting: hair next to the middle leaves it to both sides; the bangs drift outward a little.
    side = np.sign(lp + rng.normal(0, 0.04, n_l))
    drift = side * np.radians(np.interp(absd(lp), [0, 20, 45, 80, 180], [5, 8, 9, 3, 0])) + rng.normal(0, 0.035, n_l)
    flick = (rng.normal(0.16, 0.30, n_l) + 0.45 * (rng.random(n_l) < 0.16)) * (absd(lp) > 50)
    wave_a, wave_p = rng.normal(0, 0.040, n_l), rng.uniform(0, 6.28, n_l)
    pull = np.clip(rng.normal(0.74, 0.10, n_l), 0.4, 0.93)

    bang = absd(p0) < 34
    # See-through: thin out the bangs, and drop whole locks so that forehead shows between them.
    keep = ~bang | (rng.random(a.count) < np.where(m0 < 0.45, 0.60, 0.46))
    gap = rng.random(n_l) < 0.20
    keep &= ~(bang & gap[lock] & (rng.random(a.count) < 0.85))
    # Ears stay partly free, as in the photo.
    root, p0, m0, lock = root[keep], p0[keep], m0[keep], lock[keep]
    n = len(root)
    end = lend[lock] - np.abs(rng.normal(0, 0.055, n)) - 0.30 * (rng.random(n) < 0.05) * rng.random(n)
    end = np.maximum(end, m0 + 0.22)
    t = np.linspace(0, 1, K)
    m = m0[:, None] + (end - m0)[:, None] * t
    g = np.clip(t, 0, 1) ** 1.25 * pull[lock][:, None]
    phi = p0[:, None] + drift[lock][:, None] * t ** 1.1 + wrap(lp[lock] - p0)[:, None] * g
    phi = phi + (wave_a[lock][:, None] * np.sin(3.6 * t + wave_p[lock][:, None]) + rng.normal(0, 0.010, n)[:, None] * np.sin(5 * t + rng.uniform(0, 6.28, n)[:, None])) * t
    L0 = np.clip(llay[lock] + rng.normal(0, 0.05, n), 0.06, 1.06)
    rise = 1 - np.exp(-(m - m0[:, None]) / 0.16)
    lay = L0[:, None] * rise
    lay = lay + (rng.normal(0, 0.085, n_l)[lock][:, None] * np.sin(4.4 * t + rng.uniform(0, 6.28, n_l)[lock][:, None])) * t
    tip = np.clip((t - 0.72) / 0.28, 0, 1) ** 1.6
    lay = lay + (flick[lock] + rng.normal(0, 0.05, n))[:, None] * tip
    bs = np.clip((36 - absd(p0)) / 10, 0, 1)[:, None]
    lay = lay * (1 - bs * 0.55 * np.clip((m - 0.75) / 0.4, 0, 1))      # bangs come back to the forehead at brow height
    P = place(phi, m, np.clip(lay, 0.02, 1.35))
    s0 = np.exp(-np.linspace(0, 1, K) * 9)[None, :, None]
    P = P + (root[:, None] - P[:, :1]) * s0
    # Flyaways
    fly = rng.random(n) < 0.022
    P[fly] += (rng.normal(0, 0.009, (fly.sum(), 1, 3)) * (t[None, :, None] ** 1.5))
    # Keep strands out of the skin (nearest-vertex half space, enough at this density)
    Vs, tree = V[G["skin_exterior"]], None
    N = np.zeros_like(V)
    fn = np.cross(V[q[:, 2]] - V[q[:, 0]], V[q[:, 3]] - V[q[:, 1]])
    for k in range(4):
        np.add.at(N, q[:, k], fn)
    N = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12))[G["skin_exterior"]]
    body = d["v"][d["skin"]]
    tree = cKDTree(Vs)
    for _ in range(2):
        dd, nn = tree.query(P.reshape(-1, 3), workers=-1)
        dep = ((P.reshape(-1, 3) - Vs[nn]) * N[nn]).sum(1)
        lim = np.repeat(np.linspace(0, 1, K)[None] > 0.06, n, 0).ravel() * 0.0016
        fix = np.maximum(lim - dep, 0) * (dd < 0.03)
        P = (P.reshape(-1, 3) + N[nn] * fix[:, None]).reshape(P.shape)
        P[:, 1:-1] = 0.5 * P[:, 1:-1] + 0.25 * (P[:, :-2] + P[:, 2:])
    # Colours root / middle / tip from the photo
    im = cv2.imread(a.photo)[..., ::-1].astype(np.float32) / 255
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    med = lambda x0, x1, y0, y1: np.quantile(lin[y0:y1, x0:x1].reshape(-1, 3), 0.6, 0)
    col = np.stack([med(408, 424, 142, 152), (med(362, 382, 190, 225) + med(452, 470, 190, 225)) / 2, (med(362, 380, 262, 285) + med(452, 468, 262, 285)) / 2])
    tone = np.exp(rng.normal(0, 0.12, n) + rng.normal(0, 0.13, n_l)[lock])
    np.savez_compressed(f"{a.dir}/hair.npz", P=P.astype(np.float32), col=col, tone=tone.astype(np.float32), radius=(0.042e-3 * np.exp(rng.normal(0, 0.12, n))).astype(np.float32))
    json.dump({"strands": int(n), "points": K, "locks": n_l, "colour_linear": col.round(4).tolist(), "sec": round(time.time() - t0, 1)}, open(f"{a.dir}/hair.json", "w"), indent=1)
    print(f"{n} strands, z {P[..., 2].min():.3f}..{P[..., 2].max():.3f}, half width {np.abs(P[..., 0]).max():.3f}, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
