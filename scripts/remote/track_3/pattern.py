"""Sewing patterns of the four tops (adapted from avatar-realism-benchmark, overfit tee Track C), as a welded quad mesh. numpy / scipy only.

Five flat pieces: front, back, two sleeves, neck rib. Pattern metres: X toward the wearer's left, Y up, 0 at the high shoulder
point. Each piece is a regular grid; pieces share vertices along the seams (no seam pairs to keep closed, no gap possible).
The flat pattern is the rest shape of the cloth AND the texture layout, so print and knit cannot stretch in UV.
"""
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

# Sizes in metres. The photo's flat width/height (0.59 at the chest) would give a 0.78 m chest at this length, tighter than the
# 0.894 m bust: length and lettering scale follow the photo, the width is graded up until the WORN front view has its proportions.
SIZE = dict(length=0.655, chest=0.62, armpit_y=-0.262, shoulder_x=0.198, shoulder_y=-0.050, neck_w=0.093, neck_drop_front=0.092, neck_drop_back=0.020,
            bicep=0.41, cuff=0.385, sleeve_under=0.105, rib=0.021, rib_ratio=(0.98, 0.885))
GRID = dict(nx=64, ns=40, na=26, nsh=14, nl=16, nr=2)  # web level; the simulation level doubles every count


def arc(P, n, t=None):
    """n + 1 points of a polyline, equal arc length (or at fractions t)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = (np.linspace(0, 1, n + 1) if t is None else t) * s[-1]
    return np.stack([np.interp(q, s, P[:, k]) for k in range(P.shape[1])], 1)


def bezier(p, n=400):
    t = np.linspace(0, 1, n)[:, None]
    a, b, c, d = map(np.asarray, p)
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d


length = lambda P: float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def coons(L, R, B, T, smooth=60):
    """Grid (rows bottom to top, columns left to right) between four curves, interior relaxed."""
    v, u = np.linspace(0, 1, len(L))[:, None, None], np.linspace(0, 1, len(B))[None, :, None]
    G = (1 - u) * L[:, None] + u * R[:, None] + (1 - v) * B[None] + v * T[None] - ((1 - u) * (1 - v) * B[0] + u * (1 - v) * B[-1] + (1 - u) * v * T[0] + u * v * T[-1])
    for _ in range(smooth):
        G[1:-1, 1:-1] = 0.5 * G[1:-1, 1:-1] + 0.125 * (G[:-2, 1:-1] + G[2:, 1:-1] + G[1:-1, :-2] + G[1:-1, 2:])
    return G


def body_panel(s, g, drop, width):
    """Front or back piece."""
    A, S, H = np.array([width / 2, s["armpit_y"]]), np.array([s["shoulder_x"], s["shoulder_y"]]), s["length"]
    hem = np.array([width / 2 * s["hem_ratio"], -H])
    side = arc(np.stack([hem, A]), g["ns"])
    hole = arc(bezier([A, A + s.get("scoop", [-0.062, 0.020]), S + [-0.004, -0.45 * (S[1] - A[1])], S]), g["na"])
    right = np.concatenate([side, hole[1:]])
    th = np.linspace(0, np.pi, 400)
    neck = np.stack([-s["neck_w"] * np.cos(th), -drop * np.sin(th) ** 0.9], 1)
    sh = arc(np.stack([S * [-1, 1], [-s["neck_w"], 0]]), g["nsh"])
    top = np.concatenate([sh, arc(neck, g["nx"] - 2 * g["nsh"])[1:], (sh[::-1] * [-1, 1])[1:]])
    bottom = arc(np.stack([hem * [-1, 1], hem]), g["nx"])
    return coons(right * [-1, 1], right, bottom, top), length(hole)


def sleeve_panel(s, g, hole):
    """Columns: underarm -> front armhole -> shoulder -> back armhole -> underarm. Row 0 = cap, last row = cuff."""
    x = np.linspace(-s["bicep"] / 2, s["bicep"] / 2, 801)
    cap = lambda h: np.stack([x, h * 0.5 * (1 + np.cos(2 * np.pi * x / s["bicep"]))], 1)
    h = brentq(lambda h: length(cap(h)) - 2 * hole, 0.001, 0.3)  # cap height that makes the cap as long as the armhole
    T = arc(cap(h), 2 * g["na"])
    c = np.array([[-s["cuff"] / 2, -s["sleeve_under"]], [s["cuff"] / 2, -s["sleeve_under"]]])
    G = coons(arc(np.stack([c[0], T[0]]), g["nl"]), arc(np.stack([c[1], T[-1]]), g["nl"]), arc(c, 2 * g["na"]), T)
    return G[::-1], h


def build(refine=1, hem_ratio=0.993, back_width_ratio=1.0, size=None, grid=None):
    """hem_ratio and back_width_ratio come from tee_meta.json (front only in Mode 1)."""
    s, g = {**SIZE, **(size or {}), "hem_ratio": hem_ratio}, {k: v * refine for k, v in {**GRID, **(grid or {})}.items()}
    nx, ns, na, nsh, nl, nr = (g[k] for k in ("nx", "ns", "na", "nsh", "nl", "nr"))
    ny = ns + na
    F, hf = body_panel(s, g, s["neck_drop_front"], s["chest"])
    B, hb = body_panel(s, g, s["neck_drop_back"], s["chest"] * back_width_ratio)
    SL, cap = sleeve_panel(s, g, (hf + hb) / 2)
    ids, nid = {}, 0

    def new(k):
        nonlocal nid
        a = np.arange(nid, nid + k)
        nid += k
        return a
    f = ids["front"] = new((ny + 1) * (nx + 1)).reshape(ny + 1, nx + 1)
    b = np.full((ny + 1, nx + 1), -1)
    b[:ns + 1, 0], b[:ns + 1, nx] = f[:ns + 1, 0], f[:ns + 1, nx]            # side seams
    b[ny, :nsh + 1], b[ny, nx - nsh:] = f[ny, :nsh + 1], f[ny, nx - nsh:]    # shoulder seams
    b[b < 0] = new(int((b < 0).sum()))
    ids["back"] = b
    for name, c in (("sleeve_left", nx), ("sleeve_right", 0)):
        ring = np.r_[f[ns:, c], b[ns:-1, c][::-1]]  # armhole: underarm, front, shoulder, back, underarm
        a = np.full((nl + 1, 2 * na + 1), -1)
        a[0] = ring
        a[1:, :-1] = new(nl * 2 * na).reshape(nl, 2 * na)
        a[:, -1] = a[:, 0]                                                   # underarm seam
        ids[name] = a
    ring = np.r_[f[ny, nsh:nx - nsh + 1], b[ny, nsh + 1:nx - nsh][::-1]]
    r = np.empty((nr + 1, len(ring) + 1), int)
    r[0, :-1] = ring
    r[1:, :-1] = new(nr * len(ring)).reshape(nr, -1)
    r[:, -1] = r[:, 0]
    ids["rib"] = r
    neck = np.concatenate([F[ny, nsh:nx - nsh + 1], B[ny, nsh + 1:nx - nsh][::-1], F[ny, nsh:nsh + 1]])
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(neck, axis=0), axis=1))]
    row = np.linspace(0, 1, nr + 1)
    k = s["rib_ratio"][0] + (s["rib_ratio"][1] - s["rib_ratio"][0]) * row
    RB = np.stack([(cum - cum[-1] / 2)[None] * k[:, None], np.repeat(row[:, None] * s["rib"], len(cum), 1)], 2)
    flat = {"front": F, "back": B, "sleeve_left": SL, "sleeve_right": SL.copy(), "rib": RB}
    # Orientation: +1 when (d/dcol x d/drow) already points out of the shirt.
    sign = {"front": 1, "back": -1, "sleeve_left": -1, "sleeve_right": 1, "rib": 1}
    P = {"ids": ids, "flat": flat, "sign": sign, "n": nid, "grid": g, "size": s, "cap_height": cap, "armhole": [hf, hb], "neckline": float(cum[-1])}
    quads, piece = [], []
    for i, (name, a) in enumerate(ids.items()):
        q = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4)
        quads.append(q if sign[name] > 0 else q[:, ::-1])
        piece.append(np.full(len(q), i))
    P["quads"], P["piece"] = np.concatenate(quads), np.concatenate(piece)
    return P


def constraints(P):
    """Edges and triangles with their flat rest length; seam edges take the mean of both pieces (the rib is sewn on stretched)."""
    E, R, D, TR = [], [], [], []
    for name, a in P["ids"].items():
        x = P["flat"][name]
        r, c = np.indices((a.shape[0] - 1, a.shape[1] - 1))
        odd = ((r + c) % 2 == 1)
        i00, i01, i11, i10 = a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]
        p, q = np.where(odd, i01, i00), np.where(odd, i10, i11)                              # alternating diagonal
        x00, x01, x11, x10 = x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]
        dl = np.where(odd, np.linalg.norm(x01 - x10, axis=2), np.linalg.norm(x00 - x11, axis=2))
        for u, v, l, d in ((a[:, :-1], a[:, 1:], np.linalg.norm(x[:, 1:] - x[:, :-1], axis=2), 0), (a[:-1], a[1:], np.linalg.norm(x[1:] - x[:-1], axis=2), 0), (p, q, dl, 1)):
            u, v, l = u.ravel(), v.ravel(), l.ravel()
            if name == "rib" and d == 0:                                                     # its seam edge keeps the neckline's length
                keep = ~(np.isin(u, a[0]) & np.isin(v, a[0]))
                u, v, l = u[keep], v[keep], l[keep]
            E.append(np.stack([np.minimum(u, v), np.maximum(u, v)], 1)), R.append(l), D.append(np.full(len(l), d))
        t = np.where(odd[..., None, None], np.stack([np.stack([i00, i01, i10], -1), np.stack([i01, i11, i10], -1)], -2),
                     np.stack([np.stack([i00, i01, i11], -1), np.stack([i00, i11, i10], -1)], -2)).reshape(-1, 3)
        TR.append(t if P["sign"][name] > 0 else t[:, ::-1])
    E, R, D = np.concatenate(E), np.concatenate(R), np.concatenate(D)
    e, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv)
    return e, np.bincount(inv, R) / cnt, np.bincount(inv, D) / cnt > 0.5, np.concatenate(TR), int((cnt > 1).sum())


def bands(P):
    """Vertices of the hem and cuff bands (rib or double-stitched)."""
    s, hem, cuff = P["size"], np.zeros(P["n"], bool), np.zeros(P["n"], bool)
    for n in ("front", "back"):
        hem[P["ids"][n][P["flat"][n][..., 1] < -s["length"] + s.get("hem_band", 0.021) + 1e-6]] = True
    for n in ("sleeve_left", "sleeve_right"):
        cuff[P["ids"][n][P["flat"][n][..., 1] < -s["sleeve_under"] + s.get("cuff_band", 0.021) + 1e-6]] = True
    return hem, cuff


def gather(P, e, l):
    """Rest lengths with ribbed bands knitted narrower than the cloth sewn to them (only edges running round the body)."""
    s, hem, cuff = P["size"], *bands(P)
    l = l.copy()
    F = np.full((P["n"], 2), np.nan)
    for n in ("front", "back", "sleeve_left", "sleeve_right"):
        F[P["ids"][n]] = P["flat"][n]
    d = np.abs(F[e[:, 0]] - F[e[:, 1]])
    across = np.nan_to_num(d[:, 0] / np.maximum(np.linalg.norm(d, axis=1), 1e-9))
    seam = ~np.isfinite(across) | (np.linalg.norm(d, axis=1) > 0.05)          # neighbours across a seam: treat as across
    across[seam] = 1
    for m, k in ((hem, s.get("hem_gather", 1.0)), (cuff, s.get("cuff_gather", 1.0))):
        w = m[e].all(1)
        l[w] *= 1 + (k - 1) * across[w] ** 2
    return l


def vertex_tags(P):
    """Bending factors: bands, seams and the neck rib are thicker than the single cloth."""
    k, g, s = np.ones(P["n"]), P["grid"], P["size"]
    ids, (hem, cuff) = P["ids"], bands(P)
    for n in ("sleeve_left", "sleeve_right"):
        k[ids[n]] = 1.8
    k[hem], k[cuff] = s.get("band_stiff", 4), s.get("band_stiff", 4)
    for n in ("front", "back"):
        k[ids[n][:g["ns"] + 1, [0, -1]]] = 4
    k[ids["front"][-1, :g["nsh"] + 1]] = k[ids["front"][-1, -g["nsh"] - 1:]] = 6
    for n in ("sleeve_left", "sleeve_right"):
        k[ids[n][0]] = 5
    if s.get("placket"):
        k[ids["front"][np.abs(P["flat"]["front"][..., 0]) < s["placket"]]] = 4
    k[ids["rib"]] = 30
    return k


def initial_shape(P, J, B):
    """Loose 3D start around the body in the arms-out pose. B: measured body numbers (top, yc, ysh, front, back)."""
    g, s, X = P["grid"], P["size"], np.zeros((P["n"], 3))
    ns, ny = g["ns"], g["ns"] + g["na"]
    top, yc, ysh = B["top"], B["yc"], B["ysh"]
    smooth = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))
    for name, sg in (("back", 1), ("front", -1)):
        x = P["flat"][name]
        half = x[:, -1, 0]
        for r in range(ny + 1):
            Y, w = x[r, :, 1], half[r]
            line = np.interp(abs(x[r, :, 0]), [s["neck_w"], s["shoulder_x"]], [0, s["shoulder_y"]])
            depth = np.clip((line - Y) / 0.17, 0, 1) ** 0.5 * (B["front"] if sg < 0 else B["back"])
            t = np.clip((r - ns) / g["na"], 0, 1)
            open_ = 0.066 * np.sin(np.pi * t) ** 0.7
            b0 = max(float(depth[g["nx"] // 2]), 0.03)
            b0 = min(b0, 0.92 * w)
            ph1 = np.arccos(np.clip(open_ / b0, 0, 0.9))
            ph = np.linspace(-ph1, ph1, 801)
            f_ = lambda a: length(np.stack([a * np.sin(ph), b0 * np.cos(ph)], 1)) - 2 * w
            a = brentq(f_, 0.001, 1) if f_(0.001) < 0 else 0.001
            c = np.stack([a * np.sin(ph), b0 * np.cos(ph)], 1)
            cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            f = np.interp((x[r, :, 0] + w) / (2 * w) * cum[-1], cum, ph)
            y0 = yc + (ysh - yc) * smooth(t * 1.3 - 0.3)
            dd = np.minimum(depth, b0)
            y = np.full(len(f), y0) + sg * (np.maximum(dd, open_ * (abs(f) / max(ph1, 1e-6)) ** 6) if t < 1 else dd) * np.cos(f)
            z = top + Y - 0.020 * smooth((abs(x[r, :, 0]) - 0.10) / 0.10) * smooth(t * 2)
            X[P["ids"][name][r]] = np.stack([a * np.sin(f), y, z], 1)
    for name, side in (("sleeve_left", "left"), ("sleeve_right", "right")):
        a, A, W = P["ids"][name], np.array(J[f"{side}_arm"]), np.array(J[f"{side}_hand"])
        L = np.linalg.norm(W - A)
        d = (W - A) / L
        up = np.array([0, 0, 1.0]) - d * d[2]
        up /= np.linalg.norm(up)
        th = np.linspace(0, 2 * np.pi, a.shape[1])
        side_v = np.cross(up, d)
        side_v *= -np.sign(side_v[1])                                         # front half of the sleeve faces -Y
        cap = X[a[0]]
        mid = cap.mean(0)
        reach = float((mid - A) @ d) + s["sleeve_under"] * 0.97 + P["cap_height"] * 0.5
        E = np.array(J[f"{side}_elbow"])
        axis = lambda q: np.stack([np.interp(q, [0, np.linalg.norm(E - A), L, 2 * L], [A[k], E[k], W[k], 2 * W[k] - A[k]]) for k in range(3)])
        d0 = float((mid - A) @ d)
        for r in range(1, a.shape[0]):
            q = r / (a.shape[0] - 1)
            rad = (s["bicep"] * (1 - q) + s["cuff"] * q) / (2 * np.pi)
            ring = axis(d0 + (reach - d0) * q) - up * 0.004 + rad * (-np.cos(th)[:, None] * up + np.sin(th)[:, None] * side_v)
            w = smooth(q * s["sleeve_under"] / 0.12)
            X[a[r]] = (1 - w) * (cap + d * q * s["sleeve_under"]) + w * ring
    a = P["ids"]["rib"]
    ring = X[a[0]]
    mid = ring.mean(0) + [0, 0, 0.02]
    for r in range(1, a.shape[0]):
        X[a[r]] = ring + (mid - ring) / np.linalg.norm(mid - ring, axis=1, keepdims=True) * s["rib"] * r / (a.shape[0] - 1)
    return X


def upsample(P0, P1, X):
    """Shape on the grid of P1 (twice as fine) from the shape on P0."""
    Y, n = np.zeros((P1["n"], 3)), np.zeros(P1["n"])
    for name, a in P0["ids"].items():
        b, G = P1["ids"][name], X[a]
        u, v = np.linspace(0, 1, a.shape[0]), np.linspace(0, 1, a.shape[1])
        U, V = np.linspace(0, 1, b.shape[0]), np.linspace(0, 1, b.shape[1])
        k = min(3, a.shape[0] - 1)
        H = np.stack([RectBivariateSpline(u, v, G[..., c], kx=k, ky=3, s=0)(U, V) for c in range(3)], -1)
        np.add.at(Y, b, H), np.add.at(n, b, 1)
    return Y / n[:, None]


def vertex_normals(X, T, n=None):
    N = np.zeros_like(X)
    f = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    for k in range(3):
        np.add.at(N, T[:, k], f)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-18)


def mirror(P):
    """Index of the left-right partner of every vertex, and how much the collar and shoulders are kept level (1) or left free (0)."""
    ids, m, w = P["ids"], np.arange(P["n"]), np.zeros(P["n"])
    for n in ("front", "back"):
        m[ids[n]] = ids[n][:, ::-1]
        w[ids[n]] = np.maximum(w[ids[n]], np.clip((P["flat"][n][..., 1] + 0.17) / 0.10, 0, 1))
    m[ids["sleeve_left"]], m[ids["sleeve_right"]] = ids["sleeve_right"], ids["sleeve_left"]
    r = ids["rib"][:, :-1]
    col = {int(v): k for k, v in enumerate(r[0])}
    m[r] = r[:, [col[int(m[v])] for v in r[0]]]
    w[r] = 1
    return m, w


def fold_seeds(P, X, N, amp, seed=5, calm=None):
    """Small outward ripples that run down the grain. A perfectly smooth start settles into two or three broad folds only; cotton that
    was put on by hand starts with many. The solver keeps the ripples the free girth allows and flattens the others."""
    rng, D, hit = np.random.default_rng(seed), np.zeros(P["n"]), np.zeros(P["n"])
    for name in ("front", "back", "sleeve_left", "sleeve_right"):
        x = P["flat"][name]
        u, v = x[..., 0], x[..., 1]
        w = np.clip((-0.10 - v) / 0.22, 0, 1) if name in ("front", "back") else 0.5
        s = sum(np.cos(2 * np.pi * (u / l + t * v) + p) for l, t, p in zip(rng.uniform(0.055, 0.12, 5), rng.normal(0, 1.6, 5), rng.uniform(0, 6.28, 5)))
        np.add.at(D, P["ids"][name], np.clip(s / 2.2, 0, 1.4) * w), np.add.at(hit, P["ids"][name], 1)
    return X + N * (amp * D / np.maximum(hit, 1) * (1 if calm is None else 1 - 0.8 * calm))[:, None]
