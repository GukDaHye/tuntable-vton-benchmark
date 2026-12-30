#!/usr/bin/env python3
"""Fit GNM Body to the photo, set the relaxed standing pose and mount the fitted GNM head. CPU.

The fit is the MAP slider fit of avatar-realism-benchmark (Track A), with this photo's measurements. Under the tee and skirt
the body is not visible: those widths and all depths are priors for a slender adult, not observations.
Writes body.npz: final pose, the arm-lowering sequence used by the cloth solver, joints, head map.
"""
import argparse
import json
import time

import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from body_model import Body, Slicer, load, rodrigues, shade, sheet

# Pixel rows/columns read on user_fullbody_clean.png (832x1248), +-2 px.
PX = dict(hair_top=132.5, chin=289.0, floor=1180.0, shoulder=378.0, wrist=667.0, knee=905.0, ankle=1092.0,
          knee_w=62.0, calf_w=60.5, shin_low_w=47.0, knee_sep=86.0, ankle_sep=74.0, wrist_w=30.0, wrist_sep=242.0, hip_joint=640.0)
HAIR_LIFT, SOLE = 0.016, 0.026
TRUNK = ["hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg"]
WIDTH_PRIOR = ((0.30, 0.268, 0.008), (0.52, 0.232, 0.008), (0.98, 0.312, 0.008))
DEPTH_PRIOR = ((0.30, 0.203, 0.006), (0.47, 0.176, 0.006), (0.56, 0.172, 0.006), (0.98, 0.208, 0.007))
ARM_ABD, ARM_FWD, ELBOW, PRONATE = 9.0, 3.0, 13.0, -28.0       # deg, relaxed hanging arms
GAZE_DOWN = 6.0
SIM_ABD = (42.0, 36, 9.0)
Y = np.array([0, 1.0, 0])


def head_correspondence(b):
    """Body index of every GNM Head vertex (body UV = head UV / 2 + (0, 0.5)), checked to be a bijection."""
    h = load("gnm_head")
    g = {str(n): h["vertex_groups"][i] > 0.5 for i, n in enumerate(h["vertex_group_names"])}
    off = b.J0[b.j("left_eye")] - h["template_joint_positions"][2]
    Vt = load("gnm_body")["template_vertex_positions"]
    sel = b.groups["head"][b.quads].all(1)
    hq, bq, buv = h["quads"], b.quads[sel], b.uv[sel]
    huv, skin = h["quad_uvs"].astype(float).copy(), g["skin"][hq].all(1)
    huv[skin] = huv[skin] * 0.5 + [0, 0.5]                # only skin is rescaled; eyes, teeth and tongue share the head's UVs
    key = lambda V, q, uv: np.concatenate([uv.mean(1) * 50, V[q].mean(1)], 1)
    _, i = cKDTree(key(Vt, bq, buv)).query(key(h["template_vertex_positions"] + off, hq, huv))
    m = np.full(len(h["template_vertex_positions"]), -1)
    dc = np.abs(huv[:, :, None] - buv[i][:, None]).max(-1)
    m[hq] = np.take_along_axis(bq[i], dc.argmin(2), 1)
    if (m < 0).any() or len(np.unique(m)) != len(m) or set(m) != set(np.flatnonzero(b.groups["head"])):
        raise SystemExit("head/body correspondence failed")
    return m, g, h


def fit(b, sl, height, px_m, chin_off, crown_off):
    """MAP fit of skeleton PCA + body sliders. Offsets are measured from the eye joints of the fitted head."""
    j = b.j
    sk, bo = b.idx("skel"), b.idx("body")
    A_v = b.sym(np.concatenate([np.tensordot(b.skel_map, b.VB[sk].astype(float), 1), b.VB[bo].astype(float)]))
    A_j = b.symj(np.concatenate([np.tensordot(b.skel_map, b.JB[sk].astype(float), 1), b.JB[bo].astype(float)]))
    names = [b.names[i] for i in bo]
    prior = np.zeros(len(A_v))
    prior[len(sk) + names.index("body_000")], prior[len(sk) + names.index("body_001")] = -1.2, 2.0
    g = lambda k: (PX["floor"] - PX[k]) * px_m - SOLE
    lens = {"upper+fore arm": (PX["wrist"] - PX["shoulder"]) * px_m / np.cos(np.radians(7))}
    X_, Z_ = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    x = prior.copy()

    def residuals(x):
        V, J = b.V0 + np.tensordot(x, A_v, 1), b.J0 + np.tensordot(x, A_j, 1)
        r, D, log = [], [], []

        def add(n, v, t, s, gr):
            r.append((v - t) / s), D.append(gr / s), log.append((n, float(v), float(t)))

        def dist(u, v):
            d = J[j(u)] - J[j(v)]
            return np.linalg.norm(d), np.einsum("kc,c->k", A_j[:, j(u)] - A_j[:, j(v)], d / np.linalg.norm(d))
        a, ga = dist("left_arm", "left_elbow")
        c, gc = dist("left_elbow", "left_hand")
        add("arm length", a + c, lens["upper+fore arm"], 0.006, ga + gc)
        v, gr = dist("left_arm", "right_arm")
        add("shoulder joints", v, 0.292, 0.006, gr)
        eye, eg = J[j("left_eye"), 1], A_j[:, j("left_eye"), 1]
        foot = np.flatnonzero(b.groups["skin_exterior"] & (b.dom == j("left_foot")))
        lo = foot[V[foot, 1].argmin()]
        add("stature", eye + crown_off - V[lo, 1], height, 0.0015, eg - A_v[:, lo, 1])
        add("chin over shoulder", eye + chin_off - J[j("left_arm"), 1], (PX["shoulder"] - PX["chin"]) * px_m, 0.008, eg - A_j[:, j("left_arm"), 1])
        for n, u, k, s in (("knee height", "left_knee", "knee", 0.008), ("hip height", "left_leg", "hip_joint", 0.015)):
            add(n, J[j(u), 1] - V[lo, 1], g(k), s, A_j[:, j(u), 1] - A_v[:, lo, 1])

        def width(n, js, c, nrm, u, t, s):
            v, (e1, t1, e2, t2) = sl.width(V, js, c, nrm, u)
            P = lambda e, k: A_v[:, e[0]] * (1 - k) + A_v[:, e[1]] * k
            add(n, v, t, s, (P(e1, t1) - P(e2, t2)) @ u)
        at = lambda t: J[j("left_arm")] + (J[j("left_leg")] - J[j("left_arm")]) * t
        for t, w, s in WIDTH_PRIOR:
            width(f"trunk width {t}", TRUNK, at(t), Y, X_, w, s)
        for t, w, s in DEPTH_PRIOR:
            width(f"trunk depth {t}", TRUNK, at(t), Y, Z_, w, s)
        for u, v, t, k, s in (("left_leg", "left_knee", 0.99, "knee_w", 0.003), ("left_knee", "left_foot", 0.28, "calf_w", 0.003),
                              ("left_knee", "left_foot", 0.68, "shin_low_w", 0.003), ("left_elbow", "left_hand", 0.93, "wrist_w", 0.003)):
            bone = J[j(v)] - J[j(u)]
            ax = np.cross(bone / np.linalg.norm(bone), Z_)
            width(k, [u, v], J[j(u)] + bone * t, bone, ax / np.linalg.norm(ax), PX[k] * px_m, s)
        return np.array(r), np.array(D), log, V, J
    for _ in range(14):
        r, D, *_ = residuals(x)
        x = x - 0.8 * np.linalg.solve(D.T @ D + np.eye(len(x)), D.T @ r + x - prior)
    r, D, log, V, J = residuals(x)
    return V, J, log


def pose_angles(b, V, J, px_m):
    """Closed loop for legs and feet; arms are given. Returns rot(abduction, share) and the resting legs."""
    j = b.j
    base = {}
    for s in ("left", "right"):
        at = lambda f, i: J[j(f"{s}_hand_{f}_{i}")]
        palm = np.cross(at("pinky", 1) - at("index", 1), at("middle", 2) - J[j(f"{s}_hand")])
        palm *= np.sign(palm[2])
        for f, bend in (("index", (14, 18, 10)), ("middle", (20, 24, 13)), ("ring", (25, 27, 14)), ("pinky", (28, 28, 15))):
            ax = np.cross(at(f, 3) - at(f, 2), palm)
            for i, k in zip((2, 3, 4), bend):
                base[f"{s}_hand_{f}_{i}"] = ax / np.linalg.norm(ax) * np.radians(k)
        ax = np.cross(at("thumb", 3) - at("thumb", 2), at("index", 3) - at("index", 2))
        for i, k in ((1, 12), (2, 10), (3, 10)):
            base[f"{s}_hand_thumb_{i}"] = ax / np.linalg.norm(ax) * np.radians(k)
    leg = {"leg": 0.0, "pitch": 0.0, "knee": 0.0}
    down = np.array([0, -1.0, 0])

    def rot(abd, share=1.0):
        """share 0..1: how much of forward swing, elbow bend and pronation is applied."""
        q = dict(base)
        for s, k in (("left", 1), ("right", -1)):
            q[f"{s}_shoulder"] = (0, 0, -k * np.radians(4.0 * share))
            sh = rodrigues(q[f"{s}_shoulder"])
            a0 = J[j(f"{s}_elbow")] - J[j(f"{s}_arm")]
            a0 = a0 / np.linalg.norm(a0)
            w = np.array([k * np.sin(np.radians(abd)), -np.cos(np.radians(abd)), np.tan(np.radians(ARM_FWD * share))])
            w = sh.T @ (w / np.linalg.norm(w))
            ax = np.cross(a0, w)
            q[f"{s}_arm"] = ax / np.linalg.norm(ax) * np.arccos(np.clip(a0 @ w, -1, 1))
            f0 = J[j(f"{s}_hand")] - J[j(f"{s}_elbow")]
            f0 = f0 / np.linalg.norm(f0)
            R = sh @ rodrigues(q[f"{s}_arm"])
            # The forearm hangs at the same abduction and bends forward at the elbow.
            fa = abd + (-1.0 - abd) * share * 0.62
            tgt = np.array([k * np.sin(np.radians(fa)), -np.cos(np.radians(fa)), np.tan(np.radians((ARM_FWD + ELBOW) * share))])
            tgt = R.T @ (tgt / np.linalg.norm(tgt))
            ax = np.cross(f0, tgt)
            q[f"{s}_elbow"] = ax / max(np.linalg.norm(ax), 1e-9) * np.arccos(np.clip(f0 @ tgt, -1, 1))
            h0 = J[j(f"{s}_hand_middle_1")] - J[j(f"{s}_hand")]
            q[f"{s}_hand"] = f0 * np.radians(PRONATE * share) * k * -1.0
            fx = J[j(f"{s}_toe_base")] - J[j(f"{s}_foot")]
            fx = np.array([fx[2], 0, -fx[0]]) / np.hypot(fx[0], fx[2])
            q[f"{s}_leg"] = (0, 0, -k * np.radians(leg["leg"]))
            q[f"{s}_knee"] = (0, 0, -k * np.radians(leg["knee"]))
            q[f"{s}_foot"] = np.array([0, 0, k * np.radians(leg["leg"] + leg["knee"])]) + fx * np.radians(leg["pitch"])
        return q
    sole = np.flatnonzero(b.groups["skin_exterior"] & (b.dom == j("left_foot")))
    for _ in range(10):
        PV, PJ = b.pose_rig(V, J, rot(ARM_ABD))
        F = PV[sole]
        z = np.quantile(F[:, 2], [0.22, 0.65])
        heel, ball = F[F[:, 2] < z[0]], F[F[:, 2] > z[1]]
        heel, ball = heel[heel[:, 1].argmin()], ball[ball[:, 1].argmin()]
        leg["pitch"] -= np.degrees(np.arctan2(heel[1] - ball[1], ball[2] - heel[2]))
        th = np.linalg.norm(J[j("left_knee")] - J[j("left_leg")])
        shn = np.linalg.norm(J[j("left_foot")] - J[j("left_knee")])
        leg["leg"] += np.degrees((PJ[j("left_knee"), 0] * 2 - PX["knee_sep"] * px_m) / 2 / th)
        leg["knee"] += np.degrees((PJ[j("left_foot"), 0] * 2 - PX["ankle_sep"] * px_m) / 2 / shn) * 0.8
    return rot, leg


def closed_lips(V, G):
    """The fitted lips part by a fraction of a millimetre; the photo shows them closed."""
    V = V.copy()
    up, lo = V[G["upper_lip"]], V[G["lower_lip"]]
    half = 0.9 * np.abs(up[:, 0]).max()
    xs = np.linspace(-half, half, 41)
    near = lambda p, x: p[np.abs(p[:, 0] - x) < 0.003]
    yu = np.array([near(up, x)[:, 1].min() for x in xs])
    yl = np.array([near(lo, x)[:, 1].max() for x in xs])
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    sm = lambda v: np.convolve(np.pad(v, 6, mode="edge"), k / k.sum(), "valid")
    gap = sm(np.clip(yu - yl + 0.0016, 0, 0.0025)) * np.clip((half - np.abs(xs)) / 0.005, 0, 1)
    soft = ~(G["teeth"] | G["gums"] | G["tongue"] | G["eyes"])
    dy = V[:, 1] - np.interp(V[:, 0], xs, sm((yu + yl) / 2))
    mv = 0.5 * np.interp(V[:, 0], xs, gap, 0, 0) * np.exp(-(dy / 0.006) ** 2) * (V[:, 2] > lo[:, 2].min() - 0.012)
    V[:, 1] -= np.where(soft, np.sign(dy) * mv, 0)
    return V


def mount(b, PV, hmap, HG, H, p, G1):
    """Displacement field that puts the fitted head (exact above mid neck) on the posed body, biharmonic below."""
    JH = H["template_joint_positions"] + np.tensordot(p["identity"], H["joint_identity_basis"], 1)
    fc, ext = b.idx("face"), HG["skin_exterior"]
    near = hmap[ext]
    B = b.VB[fc][:, near].astype(float).reshape(len(fc), -1).T
    B = np.concatenate([B, -np.tile(np.eye(3), (len(near), 1))], 1)
    ex = np.tensordot(p["expression"], b.EB.astype(float), 1)
    base = PV[near] + ex[near]
    sol = np.linalg.solve(B.T @ B + np.diag(np.r_[np.full(len(fc), 0.003 ** 2), np.zeros(3)]), B.T @ (G1[ext] - base).ravel())
    zf, t = sol[:-3], sol[-3:]
    t[0] = -np.median(G1[ext][:, 0] + G1[H["mirror_indices"]][ext][:, 0]) / 2
    target = G1 + t
    P2 = PV + np.tensordot(zf, b.VB[fc].astype(float), 1) + ex
    miss = np.linalg.norm(P2[near] - target[ext], axis=1) * 1000
    exact = G1[:, 1] - JH[0, 1] > 0.022 - 0.30 * (G1[:, 2] - JH[0, 2])
    exact |= ~HG["skin"] | HG["mouth_sock"] | HG["eye_sockets"]
    n, q = len(PV), b.quads
    e = np.unique(np.sort(np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0)
    A = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    Lap = eye(n) - diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    fixed, disp = np.zeros(n, bool), np.zeros((n, 3))
    fixed[hmap[exact]] = True
    disp[hmap[exact]] = target[exact] - P2[hmap[exact]]
    d, _ = cKDTree(P2[hmap[~exact]]).query(P2)
    fixed |= ~b.groups["head"] & (d > 0.045)
    free = np.flatnonzero(~fixed)
    LL = (Lap.T @ Lap).tocsc()
    disp[free] = splu(LL[free][:, free].tocsc()).solve(-(LL[free][:, fixed] @ disp[fixed]))
    out = P2 + disp
    out[hmap[exact]] = target[exact]
    return out - PV, float(miss.mean()), exact, t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    b = Body()
    sl = Slicer(b)
    hmap, HG, H = head_correspondence(b)
    p = np.load(a.head)
    G1 = closed_lips(p["unposed_expression_verts"].astype(float), HG)
    JH = H["template_joint_positions"] + np.tensordot(p["identity"], H["joint_identity_basis"], 1)
    R_ = rodrigues(np.array([np.radians(GAZE_DOWN), 0, 0]))     # level gaze: the photo shows the iris resting on the lower lid
    for k in (2, 3):
        m = HG["eyes"] & (np.abs(G1[:, 0] - JH[k, 0]) < 0.02)
        G1[m] = (G1[m] - JH[k]) @ R_.T + JH[k]
    eye = (H["template_joint_positions"] + np.tensordot(p["identity"], H["joint_identity_basis"], 1))[2:4].mean(0)
    crown, chin = float(G1[:, 1].max()), float(G1[HG["chin_region"], 1].min())
    px_m = (crown + HAIR_LIFT - chin) / (PX["chin"] - PX["hair_top"])
    height = (PX["floor"] - PX["hair_top"]) * px_m - HAIR_LIFT - SOLE
    print(f"head crown-chin {1000 * (crown - chin):.1f} mm -> {px_m * 1000:.3f} mm/px -> stature {height:.3f} m")
    if not 1.55 < height < 1.68:                       # head size from one photo is uncertain; keep a plausible adult stature
        height = float(np.clip(height, 1.55, 1.68))
        px_m = (height + HAIR_LIFT + SOLE) / (PX["floor"] - PX["hair_top"])
        print(f"clamped: stature {height:.3f} m, {px_m * 1000:.3f} mm/px")
    V, J, log = fit(b, sl, height, px_m, chin - eye[1], crown - eye[1])
    for n, v, t in log:
        print(f"  {n:22s} fit {v * 100:7.2f}  target {t * 100:7.2f} cm")
    rot, leg = pose_angles(b, V, J, px_m)
    PV, PJ = b.pose_rig(V, J, rot(ARM_ABD))
    D, miss, exact, t_head = mount(b, PV, hmap, HG, H, p, G1)
    lift = PV[:, 1].min() - SOLE                       # feet stand on the shoe sole, floor is y = 0
    W = lambda X: np.stack([X[..., 0], -X[..., 2], X[..., 1] - lift], -1)
    n = SIM_ABD[1]
    seq, seqJ = [], []
    for k in range(n + 1):
        s = k / n
        s = s * s * (3 - 2 * s)
        v, jj = b.pose_rig(V, J, rot(SIM_ABD[0] + (ARM_ABD - SIM_ABD[0]) * s, s))
        seq.append(W(v + D)), seqJ.append(W(jj))
    F = seq[-1]
    print(f"legs {leg}; head slider residual {miss:.2f} mm; wrist x {seqJ[-1][b.j('left_hand')].round(3)}; crown z {F[:, 2].max():.3f}")
    np.savez_compressed(f"{a.out}/body.npz", v=F, seq=np.array(seq, np.float32), joints=seqJ[-1], seq_joints=np.array(seqJ), joint_names=np.array(b.joints),
                        quads=b.quads, uv=b.uv, head_map=hmap, exact_head=exact, head_offset=np.array([t_head[0], -t_head[2], t_head[1] - lift]), dom=b.dom,
                        px_m=px_m, height=height, skin=b.groups["skin_exterior"])
    json.dump({"stature_m": height, "mm_per_px": px_m * 1000, "fit": [{"name": n_, "fit_cm": round(v * 100, 2), "target_cm": round(t * 100, 2)} for n_, v, t in log],
               "arm_abduction_deg": ARM_ABD, "leg": leg, "sec": round(time.time() - t0, 1)}, open(f"{a.out}/body.json", "w"), indent=1)
    M = np.stack([F[:, 0], F[:, 2], -F[:, 1]], 1)
    q = b.quads[b.groups["skin"][b.quads].all(1)]
    sheet([shade(M, q, k, span=1.76, centre=(0, 0.84, 0))[0] for k in (0, 45, 90, 180)]).save(f"{a.out}/body_preview.png")
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
