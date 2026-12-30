#!/usr/bin/env python3
"""Skin textures: the photo projected onto the GNM head UV where it shows skin, synthetic skin everywhere else. CPU.

The face is about 90 px wide in the photo and in the final 720x1280 frame, so the photo pixels carry the identity and
the synthetic layer only has to be quiet. Lips, brows, nostrils and lash lines come from the photo.
Writes head_albedo.png (head UV), body_albedo.png (body UV), skin.json.
"""
import argparse
import json
import time

import cv2
import numpy as np

from body_model import Body, load
from common import blur, interp, lin_to_lab, masked_blur, noise3, pad, raster, save_rgb, smooth_normals, smoothstep, srgb_to_lin

RES = 2048
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def tri(q):
    return q[:, np.array([[0, 1, 2], [0, 2, 3]])].reshape(-1, 3)


def sh(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--photo", required=True)
    a = ap.parse_args()
    t0 = time.time()
    fit = np.load(f"{a.dir}/gnm_head_params.npz")
    crop = srgb_to_lin(cv2.imread(f"{a.dir}/face_crop.png")[..., ::-1].astype(np.float32) / 255)
    H, W = crop.shape[:2]
    h = load("gnm_head")
    G = {str(n): h["vertex_groups"][i] for i, n in enumerate(h["vertex_group_names"])}
    q, quv = h["quads"], h["quad_uvs"]
    sq = (G["skin"][q] > 0.5).all(1)
    st, suv = tri(q[sq]), quv[sq][:, np.array([[0, 1, 2], [0, 2, 3]])].reshape(-1, 3, 2)
    idx, bary, _ = raster(np.stack([suv[..., 0] * RES, (1 - suv[..., 1]) * RES], -1), RES, RES)
    cov = idx >= 0
    posed, rest = fit["posed_verts"].astype(float), fit["unposed_expression_verts"].astype(float)
    P, R = interp(posed, st, idx, bary), interp(rest, st, idx, bary) * 1000
    N = interp(smooth_normals(posed, q), st, idx, bary)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    K, E = fit["K"], fit["world_to_camera"]
    cam = lambda p: p @ E[:3, :3].T + E[:3, 3]
    vc = cam(posed)
    vp = np.stack([K[0, 0] * vc[:, 0] / vc[:, 2] + K[0, 2], K[1, 1] * vc[:, 1] / vc[:, 2] + K[1, 2]], -1)
    at = tri(q)
    iidx, _, zb = raster(vp[at], W, H, vc[at][..., 2])
    Pc = cam(P)
    z = np.maximum(Pc[..., 2], 1e-6)
    ix, iy = (K[0, 0] * Pc[..., 0] / z + K[0, 2]).astype(np.float32), (K[1, 1] * Pc[..., 1] / z + K[1, 2]).astype(np.float32)
    ix[~cov], iy[~cov] = -10, -10
    samp = lambda im, m=cv2.INTER_LINEAR: cv2.remap(im.astype(np.float32), ix - 0.5, iy - 0.5, m, borderMode=cv2.BORDER_CONSTANT)
    zf = np.where(np.isfinite(zb), zb, 1e3).astype(np.float32)
    vis = cov & (z <= samp(cv2.erode(zf, np.ones((3, 3))), cv2.INTER_NEAREST) + 0.004)
    eye_img = ((iidx >= 0) & (G["eyes"] > 0.5)[at[iidx]].all(-1)).astype(np.uint8)
    view = -E[:3, :3].T @ E[:3, 3] - P
    view /= np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-6)
    cos = np.clip((view * N).sum(-1), 0, 1)
    raw = np.log(np.maximum(cv2.remap(crop, ix - 0.5, iy - 0.5, cv2.INTER_CUBIC), 0.004))

    zone = lambda g: interp(np.clip(G[g], 0, 1), st, idx, bary)
    top = lambda g: float(rest[G[g] > 0.5, 1].max() * 1000)
    brow_top = max(top("left_brow_region"), top("right_brow_region"))
    eye_y = float(rest[G["eyes"] > 0.5, 1].mean() * 1000)
    chin_y = float(rest[G["chin_region"] > 0.5, 1].min() * 1000)
    cheeks = vis & (cos > 0.75) & (np.maximum(zone("left_cheek_region"), zone("right_cheek_region")) > 0.6)
    tone = np.median(raw[cheeks], 0)
    # Hair in front of skin: darker than skin, outside brows, lids, nostrils and lips.
    face_mid = (np.abs(R[..., 0]) < 48) & (R[..., 1] < brow_top - 2)
    hair = (raw @ LUM < tone @ LUM - 0.42) & ~face_mid
    hair |= R[..., 1] > brow_top + 1                         # bangs: the forehead is synthetic, the 3D bangs cover it
    hair |= np.abs(R[..., 0]) > 60
    px = 1 / 0.13
    bad = cv2.dilate((hair | ~vis | (cos < 0.30)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dist = cv2.distanceTransform((~bad & cov).astype(np.uint8), cv2.DIST_L2, 5) / px
    jaw = smoothstep(R[..., 1] + 0.45 * np.clip(R[..., 2] - R[cheeks][:, 2].mean(), -40, 10), chin_y - 6, chin_y + 6)
    w = smoothstep(dist, 0.1, 7.0) * smoothstep(cos, 0.30, 0.6) * jaw
    y_ = R[..., 1]
    inner = smoothstep(43 - np.abs(R[..., 0]), 0, 14) * smoothstep(y_, chin_y + 2, chin_y + 22) * smoothstep(cos, 0.3, 0.55)
    w = np.maximum(w, inner * vis)
    # Above the eyes only brows and clear skin come from the photo; the photo's bangs must not be painted on the skin.
    brow = blur(np.clip(zone("left_brow_region") + zone("right_brow_region"), 0, 1).astype(np.float32), 6)
    brow = brow * smoothstep(np.abs(R[..., 0]), 15, 21) * smoothstep(y_, brow_top - 16, brow_top - 11) * (1 - smoothstep(y_, brow_top - 4, brow_top + 2))
    strand = blur(cv2.dilate((raw @ LUM < tone @ LUM - 0.13).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(np.float32), 4)
    up = smoothstep(y_, eye_y + 7, eye_y + 11) * smoothstep(36 - np.abs(R[..., 0]), -8, 4)
    up = np.maximum(up, smoothstep(y_, eye_y - 2, eye_y + 4) * (1 - smoothstep(np.abs(R[..., 0]), 15, 21)))
    w = w * (1 - up * np.clip(strand - brow * 0.95, 0, 1)) * (1 - smoothstep(y_, brow_top - 5, brow_top + 1))
    # Soft frontal light: remove most of the low-order shading.
    clean = vis & (w > 0.8) & (np.abs(raw @ LUM - tone @ LUM) < 0.35)
    sel = np.random.default_rng(0).choice(np.flatnonzero(clean), 60000)
    B, y = sh(N.reshape(-1, 3)[sel]), raw.reshape(-1, 3)[sel]
    c = np.linalg.solve(B.T @ B + 3e-3 * len(sel) * np.diag([0] + [1] * 8), B.T @ y)
    shade = sh(N) @ c
    photo = raw - 0.75 * np.clip(shade - np.median(shade[clean], 0), -0.6, 0.6)
    photo_tone = np.median(photo[clean], 0)
    # Slow colour drift (hair shadow and bounce light at the jaw) is pulled to the common skin tone; blush keeps a third.
    skinpx = vis & (w > 0.3) & (np.abs(photo @ LUM - photo_tone @ LUM) < 0.45) & (np.maximum(zone("upper_lip"), zone("lower_lip")) < 0.1)
    low, _ = masked_blur(photo.astype(np.float32), skinpx, 38)
    photo = photo - 0.68 * np.clip(low - photo_tone, -0.5, 0.5)
    # Lid margins facing the eyeball carry sclera pixels: take the skin next to them, a little darker.
    eye = (samp(cv2.erode(eye_img, np.ones((5, 5), np.uint8))) > 0.5) & (z < samp(zf, cv2.INTER_NEAREST) + 0.03)
    pts = R[cov]
    syn = np.zeros((RES, RES, 3), np.float32)
    v = 0.018 * noise3(pts, 0.5, 11) + 0.012 * noise3(pts, 1.4, 12) + 0.010 * noise3(pts, 9, 13)
    red = 0.010 * noise3(pts, 14, 14)
    syn[cov] = v[:, None] + red[:, None] * np.array([0.5, -0.6, -0.5], np.float32)
    syn += photo_tone
    syn += zone("ears")[..., None] * np.array([0.02, -0.10, -0.08], np.float32)
    lash = blur(eye.astype(np.float32), 2)[..., None]
    out = photo * w[..., None] + syn * (1 - w[..., None])
    out = out * (1 - lash) + (photo_tone + np.array([-0.55, -0.95, -0.95], np.float32)) * lash
    sock = np.maximum(zone("mouth_sock"), 0)[..., None]
    out = out * (1 - sock) + np.log(np.array([0.25, 0.07, 0.06], np.float32)) * sock
    alb = pad(np.exp(out).astype(np.float32), cov)
    # The photo's exposure puts a cheek at this display value; the render is colour-matched later (calibrate.json).
    save_rgb(f"{a.dir}/head_albedo.png", np.clip(alb, 0, 1))
    save_rgb(f"{a.dir}/head_weight.png", np.repeat(w[..., None], 3, 2))

    # --- body ------------------------------------------------------------------------------------------------
    full = srgb_to_lin(cv2.imread(a.photo)[..., ::-1].astype(np.float32) / 255)
    med = lambda x0, x1, y0, y1: np.median(full[y0:y1, x0:x1].reshape(-1, 3), 0)
    tones = {"arm": (med(283, 300, 540, 640) + med(531, 547, 540, 640)) / 2, "leg": (med(352, 388, 930, 1010) + med(444, 480, 930, 1010)) / 2,
             "knee": (med(355, 395, 885, 910) + med(440, 478, 885, 910)) / 2, "hand": med(278, 300, 690, 720), "face": np.exp(photo_tone)}
    b, d = Body(), np.load(f"{a.dir}/body.npz")
    V, J, names = d["v"] * 1000, d["joints"] * 1000, [str(x) for x in d["joint_names"]]
    jt = lambda n: J[names.index(n)]
    bq = ~b.groups["head"][b.quads].all(1) & b.groups["skin"][b.quads].all(1)
    t3, uv = tri(b.quads[bq]), b.uv[bq][:, np.array([[0, 1, 2], [0, 2, 3]])].reshape(-1, 3, 2)
    idx, bary, _ = raster(np.stack([uv[..., 0] * RES, (1 - uv[..., 1]) * RES], -1), RES, RES)
    cov = idx >= 0
    X = interp(V.astype(np.float32), t3, idx, bary)[cov]
    dom = b.dom[t3[idx[cov]][:, 0]]
    is_ = lambda *k: np.isin(dom, [i for i, n in enumerate(names) if any(s in n for s in k)])
    lg = lambda k: np.log(tones[k])
    col = np.repeat(lg("face")[None], len(X), 0)
    neck_z = jt("neck")[2]
    arm = smoothstep(np.where(is_("arm", "elbow", "hand"), 1.0, 0.0), 0, 1)
    col += (lg("arm") - lg("face")) * arm[:, None]
    col[is_("leg", "knee", "foot", "toe")] = lg("leg")
    blob = lambda c, r: np.exp(-((X - c) ** 2).sum(1) / (2 * r * r))[:, None]
    for s in ("left", "right"):
        col += (lg("knee") - lg("leg")) * 0.9 * blob(jt(f"{s}_knee") + [0, -40, 5], 30) * is_("leg", "knee")[:, None]
        col += np.array([0.03, -0.10, -0.08]) * blob(jt(f"{s}_elbow") + [0, 30, 0], 22)
        for f in ("index", "middle", "ring", "pinky"):
            for i in (1, 2, 3, 4):
                col += np.array([0.03, -0.09, -0.07]) * blob(jt(f"{s}_hand_{f}_{i}"), 7)
    n = 0.020 * noise3(X, 0.9, 31) + 0.014 * noise3(X, 3.0, 32) + 0.016 * noise3(X, 16, 33)
    r = 0.014 * noise3(X, 22, 34)
    col = col + n[:, None] + r[:, None] * np.array([0.5, -0.6, -0.5])
    im = np.zeros((RES, RES, 3), np.float32)
    im[cov] = np.exp(col)
    save_rgb(f"{a.dir}/body_albedo.png", np.clip(pad(im, cov), 0, 1))
    lab = {k: lin_to_lab(np.float32(v)[None, None])[0, 0].round(1).tolist() for k, v in tones.items()}
    json.dump({"photo_tones_lab": lab, "photo_share_of_face": float((w[cov.shape[0] * 0:] > 0.5).mean()), "sec": round(time.time() - t0, 1)}, open(f"{a.dir}/skin.json", "w"), indent=1)
    print(lab, f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
