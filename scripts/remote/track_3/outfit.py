#!/usr/bin/env python3
"""Frozen lower outfit read off the photo: yellow box-pleat skirt, ribbed white crew socks, white low-top sneakers. numpy, CPU.

Writes outfit.npz: for every part vertices, quads, per-corner UV (metres), and the smooth skirt hull used as a cloth collider.
"""
import argparse
import json
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

FLOOR = 1180.0


def grid_quads(nr, nc, closed=False, off=0):
    i = np.arange(nr * nc).reshape(nr, nc) + off
    if closed:
        i = np.concatenate([i, i[:, :1]], 1)
    return np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


def grid_uv(U, W):
    """Per-corner UV of a grid with (rows, cols) coordinates U, W (cols may include the closing column)."""
    f = lambda A: np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:], A[1:, :-1]], -1).reshape(-1, 4)
    return np.stack([f(U), f(W)], -1)


class Parts:
    def __init__(self):
        self.d = {}

    def add(self, name, X, closed=False, uv=None, flip=False):
        nr, nc = X.shape[:2]
        q = grid_quads(nr, nc, closed)
        Y = np.concatenate([X, X[:, :1]], 1) if closed else X
        U = np.concatenate([np.zeros((nr, 1)), np.cumsum(np.linalg.norm(np.diff(Y, axis=1), axis=2), 1)], 1)
        W = np.concatenate([np.zeros((1, Y.shape[1])), np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=2), 0)], 0)
        w = grid_uv(U, W) if uv is None else grid_uv(*uv)
        if flip:
            q, w = q[:, ::-1], w[:, ::-1]
        if name in self.d:
            v0, q0, w0 = self.d[name]
            self.d[name] = (np.concatenate([v0, X.reshape(-1, 3)]), np.concatenate([q0, q + len(v0)]), np.concatenate([w0, w]))
        else:
            self.d[name] = (X.reshape(-1, 3), q, w)

    def tube(self, name, C, r, n=10, up=(0, 0, 1), flat=1.0):
        """Tube along a polyline; flat < 1 squashes it along the local normal (flat laces)."""
        C = np.asarray(C, float)
        t = np.gradient(C, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        a = np.cross(t, np.broadcast_to(up, C.shape))
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        b = np.cross(a, t)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = np.broadcast_to(r, len(C))
        X = C[:, None] + r[:, None, None] * (np.cos(th)[None, :, None] * a[:, None] + flat * np.sin(th)[None, :, None] * b[:, None])
        self.add(name, X, closed=True)


def body_rings(V, zs, c, phis, dom_ok, stat=np.max):
    """Radius of the body around the vertical axis through c, per height and azimuth (convex in azimuth)."""
    out = np.zeros((len(zs), len(phis)))
    W = V[dom_ok]
    for i, z in enumerate(zs):
        p = W[np.abs(W[:, 2] - z) < 0.012][:, :2] - (c[i] if np.ndim(c) == 2 else c)
        # support function -> radius of the convex hull
        u = np.stack([np.sin(phis), -np.cos(phis)], 1)
        th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        n = np.stack([np.sin(th), -np.cos(th)], 1)
        hs = (p @ n.T).max(0)
        den = u @ n.T
        out[i] = np.where(den > 0.05, hs[None] / np.maximum(den, 0.05), np.inf).min(1)
    return out


def skirt(P, V, dom_ok, px, z_waist):
    zt = lambda y: (FLOOR - y) * px
    z_hem, z_tee = zt(875), zt(707)
    n_z, n_a = 90, 360
    zs = np.linspace(z_waist, z_hem, n_z)
    c = np.array([0, np.mean([V[dom_ok & (np.abs(V[:, 2] - zt(690)) < 0.02), 1].min(), V[dom_ok & (np.abs(V[:, 2] - zt(690)) < 0.02), 1].max()])])
    ph = np.linspace(-np.pi, np.pi, n_a, endpoint=False)
    body = body_rings(V, np.maximum(zs, zt(735)), c, ph, dom_ok)
    # A-line: waist on the body, hem half width from the photo (135 px), a little less deep than wide.
    t = (zs[0] - zs) / (zs[0] - zs[-1])
    hx, hy = 131.5 * px, 100 * px
    hem = (np.abs(np.sin(ph) / hx) ** 2.25 + np.abs(np.cos(ph) / hy) ** 2.25) ** (-1 / 2.25)
    w = np.clip((t - 0.10) / 0.90, 0, 1)[:, None] ** 0.85
    top = body[0] + 0.004
    hull = np.maximum((1 - w) * top + w * hem, body + 0.006)
    for _ in range(3):
        hull = gaussian_filter1d(gaussian_filter1d(hull, 5, axis=1, mode="wrap"), 3, axis=0, mode="nearest")
        hull = np.maximum(hull, body + 0.005)
    P["skirt_hull"] = np.stack([hull * np.sin(ph) + c[0], -hull * np.cos(ph) + c[1], np.repeat(zs[:, None], n_a, 1)], -1)
    # Inverted box pleats at +-25 deg (photo), then evenly round to the back; one overlap in the middle front.
    pl = np.radians([-155, -112, -70, -27.5, 27.5, 70, 112, 155])
    cols = []                                                 # (kind, pleat, a): piecewise description of one cross-section
    seg = 34
    fall = np.clip((zt(730) - zs) / (zt(730) - z_hem), 0, 1)
    open_h = 0.0025 + 0.036 * fall ** 1.1                     # visible opening of a pleat, m
    depth = 0.004 + 0.021 * fall ** 0.9
    rng = np.random.default_rng(2)
    var = 1 + rng.normal(0, 0.10, len(pl))
    X, arc = [], []
    fr = RegularRing(hull, ph)
    for i, z in enumerate(zs):
        a_r, a_d = [], []
        for k, p in enumerate(pl):
            nx = pl[(k + 1) % len(pl)] + (2 * np.pi if k == len(pl) - 1 else 0)
            R = fr(i, p)
            half = open_h[i] * var[k] / 2 / R
            half2 = open_h[i] * var[(k + 1) % len(pl)] / 2 / fr(i, nx)
            tuck = 0.012 / R * (0.3 + fall[i])
            dd = depth[i] * var[k]
            # recess: fold under the left panel, floor, fold back under the right panel
            a_r += [p - half + 0.0008 / R, p - half - tuck, p - half * 0.5, p, p + half * 0.5, p + half + tuck, p + half - 0.0008 / R]
            a_d += [0.0010, dd * 0.75, dd, dd * 1.04, dd, dd * 0.75, 0.0010]
            u = np.linspace(0, 1, seg)
            ang = p + half + (nx - half2 - p - half) * u
            puff = 0.0045 * fall[i] * np.sin(np.pi * u) ** 0.7 # each panel is a soft arc between two folds
            wob = 0.0022 * fall[i] * np.sin(2 * np.pi * (1.3 * u + var[k] * 7)) + 0.0012 * np.sin(9 * z / 0.1 + 5 * u + k)* fall[i]
            lift = 0.0035 * np.exp(-u * 14) + 0.0035 * np.exp(-(1 - u) * 14)
            step = np.zeros(seg)
            if k == 3:                                        # middle front: right panel overlaps the left one
                step = 0.0036 * (0.25 + 0.75 * fall[i]) / (1 + np.exp(-(u - 0.51) * 260)) * np.exp(-np.maximum(u - 0.51, 0) * 9)
            a_r += ang.tolist()
            a_d += (-(puff + wob + lift + step)).tolist()
        a_r, a_d = np.array(a_r), np.array(a_d)
        r = np.array([fr(i, x) for x in a_r]) - a_d
        droop = 0.0025 * np.sin(3 * a_r + 1) * fall[i] - 0.004 * np.clip(a_d, 0, None) / 0.02 * fall[i] * -1
        X.append(np.stack([r * np.sin(a_r) + c[0], -r * np.cos(a_r) + c[1], z + droop], 1))
    X = np.array(X)
    parts = Parts()
    parts.add("skirt", X, closed=True, flip=True)
    # inner turn-up so that the hem reads as cloth with thickness
    return parts


class RegularRing:
    def __init__(self, R, ph):
        self.R, self.n = R, len(ph)

    def __call__(self, i, a):
        x = ((a + np.pi) / (2 * np.pi) * self.n) % self.n
        k = int(x)
        f = x - k
        return self.R[i, k % self.n] * (1 - f) + self.R[i, (k + 1) % self.n] * f


def sock(parts, V, sel, J_knee, J_foot, px, side, foot_frame):
    zt = lambda y: (FLOOR - y) * px
    z1, z0 = zt(1036), 0.050
    n, na = 120, 72
    zs = np.linspace(z1, z0, n)
    f = (zs - J_foot[2]) / (J_knee[2] - J_foot[2])
    ax = J_foot[None] + np.clip(f, -0.2, 1)[:, None] * (J_knee - J_foot)[None]
    c = ax[:, :2]
    ph = np.linspace(-np.pi, np.pi, na, endpoint=False)
    zq = np.maximum(zs, J_foot[2] + 0.004)
    R = body_rings(V, zq, c, ph, sel)
    R = gaussian_filter1d(gaussian_filter1d(R, 2.0, axis=1, mode="wrap"), 4, axis=0, mode="nearest") + 0.0028
    rng = np.random.default_rng(5 + (side > 0))
    for y, amp, wid in ((1076, 0.0052, 0.0052), (1088, 0.0048, 0.0050), (1099, 0.0046, 0.0055)):  # slouch folds
        zc = zt(y) + 0.0040 * np.sin(ph + rng.uniform(0, 6.3)) + 0.0015 * np.sin(2 * ph + rng.uniform(0, 6.3))
        R += amp * (1 + 0.3 * np.sin(ph * 2 + rng.uniform(0, 6)))[None] * np.exp(-((zs[:, None] - zc[None]) / wid) ** 2)
    R += 0.0016 * (zs[:, None] < zt(1056)) * 0
    R[:3] += np.array([-0.0016, 0.0003, 0.0006])[:, None]
    X = np.stack([c[:, :1] + R * np.sin(ph), c[:, 1:] - R * np.cos(ph), np.repeat(zs[:, None], na, 1)], -1)
    k = np.clip((0.106 - zs) / 0.022, 0, 1)[:, None, None] * np.array([1, 1, 0]) * 0.42     # inside the shoe
    X = X - (X - np.concatenate([c, zs[:, None]], 1)[:, None]) * k
    lip = X[:1].copy()                                        # turned-in top edge
    lip[..., :2] = c[0] + (lip[..., :2] - c[0]) * (1 - 0.0045 / np.linalg.norm(lip[..., :2] - c[0], axis=-1, keepdims=True))
    lip[..., 2] -= 0.004
    X = np.concatenate([lip, X])
    u = np.broadcast_to(np.linspace(0, 1, na + 1), (n + 1, na + 1))
    w = np.broadcast_to(np.r_[z1, zs][:, None], (n + 1, na + 1))
    parts.add("socks", X, closed=True, uv=(u, w), flip=True)


def shoe(parts, V, footsel, J_foot, J_toe, side):
    """Low-top sneaker lofted along the foot. Local frame: s from heel to toe, x lateral (+ = outer side), z up."""
    d = (J_toe - J_foot)[:2]
    d = d / np.linalg.norm(d)
    lat = np.array([-d[1], d[0]]) * 1.0
    if lat[0] * side < 0:
        lat = -lat
    F = V[footsel]
    s, l = F[:, :2] @ d, F[:, :2] @ lat
    low = F[:, 2] < 0.085
    s0, s1 = s[low].min() - 0.008, s[low].max() + 0.013
    L = s1 - s0
    mid = lambda a, b: (l[low & (s > s0 + a * L) & (s < s0 + b * L)].min() + l[low & (s > s0 + a * L) & (s < s0 + b * L)].max()) / 2
    lh, lt = mid(0, 0.25), mid(0.62, 0.8)
    cen = PchipInterpolator([0, 0.2, 0.7, 1.0], [lh, lh, lt, lt - 0.004])
    wid = PchipInterpolator([0.0, 0.02, 0.06, 0.16, 0.30, 0.45, 0.62, 0.74, 0.86, 0.94, 0.98, 1.0],
                            [0.004, 0.0165, 0.0255, 0.0335, 0.0345, 0.0375, 0.0445, 0.0465, 0.0410, 0.0290, 0.0175, 0.004])
    asym = PchipInterpolator([0, 0.3, 0.5, 0.8, 1.0], [0, 0.002, 0.003, 0.000, -0.005])
    world = lambda s_, x, z: np.concatenate([np.asarray(s_ * L + s0)[..., None] * d + np.asarray(cen(s_) + asym(s_) + x)[..., None] * lat, np.asarray(z)[..., None]], -1)
    sole_h = PchipInterpolator([0, 0.3, 0.7, 0.9, 1.0], [0.026, 0.024, 0.022, 0.023, 0.026])
    spring = PchipInterpolator([0, 0.08, 0.75, 1.0], [0.002, 0.0, 0.0, 0.007])
    S = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 90))
    # sole wall: outline ring around the foot, five heights
    ring_s, ring_x = np.r_[S, S[::-1][1:-1]], np.r_[wid(S), -wid(S[::-1][1:-1])]
    rows = []
    for h, o in ((0.0, -0.004), (0.02, 0.0), (0.25, 0.0025), (0.62, 0.0026), (0.66, 0.0014), (0.70, 0.0026), (0.96, 0.0018), (1.0, 0.0), (1.0, -0.006)):
        g = np.sign(ring_x) * (np.abs(ring_x) + o)
        so = (ring_s - 0.5) * (1 + 2 * o / L) + 0.5
        X = world(ring_s, g, spring(ring_s) + h * sole_h(ring_s))
        X[..., :2] += ((so - ring_s) * L)[:, None] * d
        rows.append(X)
    parts.add("shoe_sole", np.array(rows), closed=True, flip=side > 0)
    parts.add("shoe_outsole", np.array([rows[0] + [0, 0, 0.0005], rows[0].mean(0, keepdims=True) + 0.02 * (rows[0] - rows[0].mean(0)) + [0, 0, 0.0005]]), closed=True, flip=side < 0)
    # upper: height of the ridge and section fullness along the foot
    ridge = PchipInterpolator([0, 0.03, 0.10, 0.22, 0.34, 0.42, 0.50, 0.62, 0.72, 0.84, 0.94, 0.985, 1.0],
                              [0.045, 0.072, 0.078, 0.067, 0.070, 0.088, 0.078, 0.057, 0.043, 0.035, 0.028, 0.018, 0.009])
    full = PchipInterpolator([0, 0.2, 0.45, 0.7, 1.0], [0.42, 0.42, 0.64, 0.72, 0.66])
    lean = PchipInterpolator([0, 0.2, 0.4, 0.6, 1.0], [0.55, 0.30, 0.55, 0.9, 1.0])
    n_s, n_t = 110, 61
    Su = 0.5 - 0.5 * np.cos(np.linspace(0.02, np.pi - 0.02, n_s))
    th = np.linspace(0, np.pi, n_t)
    U = np.zeros((n_s, n_t, 3))
    hgt = np.zeros((n_s, n_t))
    for i, a in enumerate(Su):
        w, h, e = float(wid(a)) - 0.0012, float(ridge(a)), float(full(a))
        x = np.cos(th)
        zz = np.sin(th) ** e
        x = np.sign(x) * np.abs(x) ** (0.55 + 0.45 * e)
        x = x * (1 - (1 - float(lean(a))) * 0.42 * zz ** 2.2)  # quarters lean in toward the ankle
        zb = float(sole_h(a)) * 0.95 + float(spring(a))
        z = zb + (h) * zz * (1 - 0.0 * a)
        well = np.clip(1 - np.abs((a - 0.20) / 0.17) ** 4, 0, 1) * np.exp(-(np.cos(th) / 0.52) ** 6)
        z -= 0.022 * well                                     # ankle opening: the lining sinks around the sock
        rim = np.clip(1 - np.abs((a - 0.20) / 0.21) ** 6, 0, 1) * np.exp(-((np.abs(np.cos(th)) - 0.80) / 0.13) ** 2)
        x = x * (1 + 0.05 * rim)
        U[i] = world(np.full(n_t, a), x * w * (0.0 if i in (0, n_s - 1) else 1.0), z)
    N = np.cross(np.gradient(U, axis=1), np.gradient(U, axis=0))
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    N *= np.sign((N[..., 2:]).mean())
    ss, tt = np.meshgrid(Su, th, indexing="ij")
    ct = np.cos(tt)
    groove = lambda f, w_: np.exp(-(f / w_) ** 2)
    sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    throat = 0.30 + 0.10 * (0.66 - ss) / 0.24                  # half width (in cos) of the lace gap
    inth = (ss > 0.42) & (ss < 0.665)
    D = np.zeros_like(ss)
    D -= 0.0022 * (1 - sm(np.abs(ct), throat - 0.10, throat)) * sm(ss, 0.41, 0.44) * (1 - sm(ss, 0.655, 0.675))   # tongue lies lower
    D += 0.0008 * (np.abs(ct) > throat) * (np.abs(ct) < 0.72) * sm(ss, 0.40, 0.43) * (1 - sm(ss, 0.69, 0.71))     # eyestay
    D -= 0.0007 * groove(np.abs(ct) - 0.74, 0.035) * inth
    D -= 0.0009 * groove(ss - 0.70 - 0.05 * np.abs(ct) ** 2, 0.006)                                              # vamp seam
    D -= 0.0008 * groove(ss - 0.11, 0.005) * (np.abs(ct) > 0.3)                                                  # heel counter
    U = U + N * D[..., None]
    parts.add("shoe_upper", U, flip=side < 0)
    # laces: six bars over the throat, a knot and a bow
    from scipy.interpolate import RegularGridInterpolator
    g = RegularGridInterpolator((Su, th), U + N * 0.0016, bounds_error=False, fill_value=None)
    up = np.array([0, 0, 1.0])
    ks = np.linspace(0.655, 0.445, 6)
    for i, k in enumerate(ks):
        half = np.interp(k, [0.44, 0.66], [0.52, 0.42])
        for sg in ((1, -1) if i < 5 else (1,)):
            c0, c1 = np.linspace(-half, half, 24), None
            sl = (0.021 if i < 5 else 0.0) * sg
            q = np.stack([k - sl * (c0 / half * 0.5 + 0.5), np.arccos(np.clip(c0, -1, 1))], 1)
            C = g(q)
            C[:, 2] += 0.0018 * np.sin(np.linspace(0, np.pi, 24)) + (0.0012 if sg > 0 else 0)
            parts.tube("laces", C, 0.0026, up=up, flat=0.42)
    K0 = g(np.array([[0.435, np.pi / 2]]))[0] + [0, 0, 0.003]
    D3, L3 = np.r_[d, 0], np.r_[lat, 0]
    parts.tube("laces", K0 + np.outer(np.linspace(-0.006, 0.006, 8), L3) + np.outer(np.sin(np.linspace(0, np.pi, 8)) * 0.002, up), 0.0042, up=up)
    for sg in (1, -1):
        t = np.linspace(0, 1, 40)
        ang = 2 * np.pi * t
        lx = sg * (0.021 - 0.021 * np.cos(ang)) * 1.0
        ly = 0.010 * np.sin(ang) + 0.012 * (1 - np.cos(ang)) / 2
        lz = 0.007 * np.sin(np.pi * t) - 0.017 * ((1 - np.cos(ang)) / 2) ** 1.6
        parts.tube("laces", K0 + np.outer(lx, L3) + np.outer(ly, D3) + np.outer(lz, up), 0.0024, up=up, flat=0.55)
        t = np.linspace(0, 1, 26)
        th_e = np.pi / 2 - sg * (0.15 + 0.85 * t)
        C = g(np.stack([0.435 + 0.19 * t ** 1.1, th_e], 1)) + np.outer(0.0022 + 0.004 * (1 - t), up)
        parts.tube("laces", C, np.interp(t, [0, 0.93, 1], [0.0024, 0.0022, 0.0015]), up=up, flat=0.55)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    b = np.load(f"{a.dir}/body.npz")
    V, J, names, px = b["v"], b["joints"], [str(x) for x in b["joint_names"]], float(b["px_m"])
    jt = lambda n: J[names.index(n)]
    is_ = lambda *k: np.isin(b["dom"], [i for i, n in enumerate(names) if n in k]) & b["skin"]
    trunk = is_("hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg")
    P = {}
    waist = jt("spine_1")[2] + 0.055
    sk = skirt(P, V, trunk, px, waist)
    parts = sk
    for side, s in ((1, "left"), (-1, "right")):
        foot = is_(f"{s}_foot", f"{s}_toe_base")
        sock(parts, V, is_(f"{s}_knee", f"{s}_foot"), jt(f"{s}_knee"), jt(f"{s}_foot"), px, side, None)
        shoe(parts, V, foot, jt(f"{s}_foot"), jt(f"{s}_toe_base"), side)
    out = {}
    for n, (v, q, uv) in parts.d.items():
        out[n + "_v"], out[n + "_q"], out[n + "_uv"] = v.astype(np.float32), q.astype(np.int32), uv.astype(np.float32)
    hull = P["skirt_hull"]
    out["hull_v"], out["hull_q"] = hull.reshape(-1, 3).astype(np.float32), grid_quads(*hull.shape[:2], closed=True)[:, ::-1].astype(np.int32)
    np.savez_compressed(f"{a.dir}/outfit.npz", parts=np.array(list(parts.d)), waist_z=waist, **out)
    # Hands against the skirt
    hands = is_(*[n for n in names if "hand" in n])
    H = V[hands]
    tr = cKDTree(out["skirt_v"])
    dd, nn = tr.query(H)
    rad = lambda X: np.hypot(X[:, 0], X[:, 1] - hull[..., 1].mean())
    gap = np.where(H[:, 2] < hull[0, 0, 2], rad(H) - rad(out["skirt_v"][nn]), 1)
    rep = {"hand_to_skirt_min_gap_mm": round(float(gap[dd < 0.05].min() * 1000) if (dd < 0.05).any() else 99.0, 1), "parts": {n: len(parts.d[n][1]) for n in parts.d}, "sec": round(time.time() - t0, 1)}
    json.dump(rep, open(f"{a.dir}/outfit.json", "w"), indent=1)
    print(rep)


if __name__ == "__main__":
    main()
