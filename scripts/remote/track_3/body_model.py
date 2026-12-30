"""GNM Body helpers for Track A (numpy, CPU): model, LBS, plane sections, quick shaded preview.

Model space: metres, +Y up, +Z front, +X subject-left.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import interp, raster, smooth_normals  # noqa: E402

HF = os.environ.get("HF_HOME", "/home/higgs/turntable-vton-bench/cache/hf")
FLIP = np.array([-1.0, 1.0, 1.0])


def rodrigues(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(r) / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def load(name):
    return np.load(sorted(glob.glob(f"{HF}/hub/models--google--gnm-v4/snapshots/*/v4_0/{name}.npz"))[-1])


class Body:
    def __init__(self):
        d = load("gnm_body")
        s = lambda k: [str(x) for x in d[k]]
        self.names, self.joints, self.parents = s("identity_names"), s("joint_names"), d["joint_parent_indices"]
        self.quads, self.uv = d["quads"].astype(np.int64), d["quad_uvs"]
        self.groups = {n: d["vertex_groups"][i] > 0.5 for i, n in enumerate(s("vertex_group_names"))}
        self.mirror = d["mirror_indices"]
        jm = [self.joints.index(n.replace("left", "#").replace("right", "left").replace("#", "right")) for n in self.joints]
        self.sym = lambda v: (v + v[..., self.mirror, :] * FLIP) / 2
        self.symj = lambda j: (j + j[..., jm, :] * FLIP) / 2
        self.V0, self.J0 = self.sym(d["template_vertex_positions"].astype(float)), self.symj(d["template_joint_positions"].astype(float))
        self.VB, self.JB = d["vertex_identity_basis"], d["joint_identity_basis"]
        self.EB = d["expression_basis"]
        W = d["skinning_weights"].astype(float)
        self.W = (W + W[jm][:, self.mirror]) / 2
        self.W /= self.W.sum(0)
        self.dom = self.W.argmax(0)
        r = lambda k: d["deformation_rig/" + k]
        dn = [str(x) for x in r("joint_names")]
        dm = [dn.index(n.replace("left", "#").replace("right", "left").replace("#", "right")) for n in dn]
        WD = r("skinning_weights").astype(float)
        self.WD = (WD + WD[dm][:, self.mirror]) / 2
        self.WD /= self.WD.sum(0)
        self.ctl, self.drv, self.frac = r("control_joint_indices"), r("twist_driver_indices"), r("twist_fractions")
        self.axis = d["bone_aligned_template_joint_orientations"][:, :, 2].astype(float)
        self.skel_map = d["skeletal_pca_mapping"].astype(float)
        self.idx = lambda p: np.array([i for i, n in enumerate(self.names) if n.startswith(p + "_")])

    def j(self, n):
        return self.joints.index(n)

    def pose(self, V, J, rot):
        """LBS with world-axis local rotations {joint: axis-angle}. Returns posed vertices and joints."""
        n = len(J)
        G, P = np.zeros((n, 3, 3)), np.zeros((n, 3))
        for i, name in enumerate(self.joints):
            p, R = self.parents[i], rodrigues(rot.get(name, (0, 0, 0)))
            G[i] = R if p < 0 else G[p] @ R
            P[i] = J[i] if p < 0 else P[p] + G[p] @ (J[i] - J[p])
        T = P - np.einsum("jab,jb->ja", G, J)
        return np.einsum("jv,jab,vb->va", self.W, G, V, optimize=True) + self.W.T @ T, P


    def pose_rig(self, V, J, rot):
        """Like pose(), with GNM's helper joints: a twist of the hand spreads along the forearm instead of wringing the wrist."""
        n = len(J)
        G, P = np.zeros((n, 3, 3)), np.zeros((n, 3))
        for i, name in enumerate(self.joints):
            p, R = self.parents[i], rodrigues(rot.get(name, (0, 0, 0)))
            G[i] = R if p < 0 else G[p] @ R
            P[i] = J[i] if p < 0 else P[p] + G[p] @ (J[i] - J[p])
        GD = np.empty((len(self.ctl), 3, 3))
        for d, (c, k, f) in enumerate(zip(self.ctl, self.drv, self.frac)):
            GD[d] = G[c]
            if k >= 0:
                r, a = np.asarray(rot.get(self.joints[k], (0, 0, 0)), float), self.axis[c]
                t = np.linalg.norm(r)
                if t > 1e-9:
                    ang = 2 * np.arctan2(np.sin(t / 2) * (r / t) @ a, np.cos(t / 2))
                    GD[d] = G[c] @ rodrigues(a * ang * ((f - 1) if k == c else f))
        T = P[self.ctl] - np.einsum("jab,jb->ja", GD, J[self.ctl])
        return np.einsum("jv,jab,vb->va", self.WD, GD, V, optimize=True) + self.WD.T @ T, P


class Slicer:
    """Plane sections restricted to vertices whose dominant joint is in a set."""

    def __init__(self, body):
        q = body.quads[body.groups["skin_exterior"][body.quads].all(1)]
        e = np.sort(np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1)
        self.e, self.b = np.unique(e, axis=0), body

    def points(self, V, joints, c, n):
        n = np.asarray(n, float) / np.linalg.norm(n)
        ok = np.isin(self.b.dom, [self.b.j(x) for x in joints])
        e = self.e[ok[self.e].all(1)]
        d = (V - c) @ n
        a, b = d[e[:, 0]], d[e[:, 1]]
        k = np.flatnonzero((a < 0) != (b < 0))
        t = a[k] / (a[k] - b[k])
        return e[k], t, V[e[k, 0]] * (1 - t)[:, None] + V[e[k, 1]] * t[:, None]

    def width(self, V, joints, c, n, u):
        """Extent along u of the section; also the two edges that realise it (for the linearised fit)."""
        e, t, p = self.points(V, joints, c, n)
        x = p @ u
        hi, lo = x.argmax(), x.argmin()
        return x[hi] - x[lo], (e[hi], t[hi], e[lo], t[lo])

    def girth(self, V, joints, c, n, side=0):
        *_, p = self.points(V, joints, c, n)
        if side:
            p = p[p[:, 0] * side > 0]
        n = np.asarray(n, float) / np.linalg.norm(n)
        u = np.cross(n, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        q = np.stack([p @ u, p @ np.cross(n, u)], 1)
        return ConvexHull(q).area


def shade(V, quads, az_deg, size=(620, 1100), span=1.75, centre=(0, 0.83, 0), base=(205, 170, 150)):
    """Fast orthographic Lambert preview (CPU)."""
    a = np.radians(az_deg)
    right, view = np.array([np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, np.cos(a)])
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    p = V - np.asarray(centre)
    s = size[1] / span
    xy = np.stack([size[0] / 2 + p @ right * s, size[1] / 2 - p[:, 1] * s], 1)
    N = smooth_normals(V, quads)
    idx, bary, _ = raster(xy[tris].astype(np.float32), *size, depth=(10 - p @ view)[tris].astype(np.float32))
    n = interp(N, tris, idx, bary)
    light = np.array([-0.35, 0.55, 0.0]) @ np.stack([right, [0, 1, 0], view]) + 0.75 * view
    k = np.clip(n @ (light / np.linalg.norm(light)), 0, 1)[..., None] * 0.8 + 0.2
    im = np.where((idx >= 0)[..., None], np.array(base) * k, 95)
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)), idx >= 0


def sheet(ims):
    out = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width
    return out
