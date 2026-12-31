#!/usr/bin/env python3
"""Track 2 stage 2: LHM single-image 3DGS avatar + static 360-degree orbit (envs/track2).

- Input: the four shared Phase 0 FASHN VTON images, checked against their manifest.json.
- One process: load once, then reconstruct + render scenarios A..D.
- Body shape/pose come from scenario A only and are reused for B..D, because it is the
  same person in the same pose; only the image conditioning changes.
- Gaussians are posed once and the *camera* orbits, so no motion is involved.
- Rasterisation uses gsplat (Apache-2.0) rather than Inria's rasteriser.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_utils import FileAudit

audit = FileAudit().install()
sys.path.insert(0, str(HERE / "shims"))

import cv2
import numpy as np
import torch
from PIL import Image

W, H = 720, 1280
SCENARIOS = ["scenario_a_original", "scenario_b_stripe", "scenario_c_sweatshirt", "scenario_d_cardigan"]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class LHMTurntable:
    def __init__(self, lhm_root, weights, points=40000):
        os.chdir(lhm_root)
        sys.path.insert(0, str(lhm_root))
        torch._dynamo.config.disable = True
        from accelerate import Accelerator
        self.acc = Accelerator()
        from omegaconf import OmegaConf
        import LHM.runners.infer.human_lrm as hl
        from engine.SegmentAPI.SAM import SAM2Seg
        from LHM.models import model_dict
        self.hl = hl
        cfg = OmegaConf.load("configs/inference/human-lrm-1B.yaml")
        self.source_size, self.head_size = cfg.dataset.source_image_res, cfg.dataset.src_head_size
        self.face = hl.FaceDetector("./pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd", device="cuda")
        self.pose = hl.PoseEstimator("./pretrained_models/human_model_files/", device="cuda")
        self.seg = SAM2Seg()
        cls = hl.wrap_model_hub(model_dict["human_lrm_sapdino_bh_sd3_5"])
        if points == 40000:
            self.model = cls.from_pretrained(str(weights))
        else:
            # The point count only appears in SMPL-X lookup buffers that the constructor rebuilds, never in learned
            # weights, so another count (upstream ships 60k and 80k point sets) can load everything else.
            from safetensors.torch import load_file
            conf = json.loads((weights / "config.json").read_text())
            self.model = cls({**conf, "dense_sample_pts": points})
            sd, own = load_file(str(weights / "model.safetensors")), self.model.state_dict()
            skip = [k for k in sd if k in own and own[k].shape != sd[k].shape]
            assert skip and all(k.startswith("renderer.smplx_model.") for k in skip), skip
            miss, extra = self.model.load_state_dict({k: v for k, v in sd.items() if k not in skip}, strict=False)
            # Frozen helpers (Sapiens, ArcFace) load from their own files and are absent from the checkpoint; any
            # module the checkpoint does provide must be complete.
            groups = {k.split(".")[0] for k in sd}
            bad = [k for k in miss if k.split(".")[0] in groups and not k.startswith("renderer.smplx_model.")]
            print("not in checkpoint:", sorted({k.split(".")[0] for k in miss}), "provided:", sorted(groups), flush=True)
            assert not bad and not extra, (bad, extra)
        self.model = self.model.to("cuda").to(torch.float32)
        self.model.eval()  # LHM's train() override returns None, so this cannot be chained

    @torch.no_grad()
    def estimate_body(self, path):
        """Multi-HMR shape + pose (upstream LHM keeps only the shape)."""
        p = self.pose
        img, _, _ = p.img_center_padding(np.asarray(Image.open(path).convert("RGB")))
        t, _ = p._preprocess(img)
        with torch.cuda.amp.autocast(enabled=True):
            hs = p.mhmr_model(t, is_training=False, nms_kernel_size=3, det_thresh=0.3, K=p.get_camera_parameters(),
                              idx=None, max_dist=None)
        assert len(hs) == 1, f"expected one person, got {len(hs)}"
        return hs[0]["shape"].float(), hs[0]["rotvec"].float()

    def smplx(self, betas, rotvec, mode):
        """Standing pose facing +z.

        est: Multi-HMR limbs as is (head pitches down and the spine leans, a bias from the photo's perspective).
        neutral: hand-set A-pose. upright: estimated arms and hands on a zeroed spine, neck, head and legs.
        """
        z = lambda *s: torch.zeros(1, 1, *s, device="cuda")
        body, lh, rh = z(21, 3), z(15, 3), z(15, 3)
        if mode != "neutral":
            body[0, 0] = rotvec[1:22]
            if mode == "upright":
                body[0, 0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14]] = 0  # all but collars, shoulders, elbows, wrists
            lh[0, 0], rh[0, 0] = rotvec[22:37], rotvec[37:52]
        else:
            body[0, 0, 15, 2], body[0, 0, 16, 2] = -math.radians(68), math.radians(68)
        return dict(betas=betas[None], root_pose=z(3), body_pose=body, jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3),
                    lhand_pose=lh, rhand_pose=rh, expr=z(100), trans=z(3))

    @torch.no_grad()
    def reconstruct(self, path, params, dbg, name=None):
        name = name or path.stem
        t0 = sync()
        mask = (self.seg(img_path=str(path), bbox=None).masks * 255).astype(np.uint8)
        image, _, _ = self.hl.infer_preprocess_image(
            str(path), mask=mask, intr=None, pad_ratio=0, bg_color=1.0, max_tgt_size=896, aspect_standard=5.0 / 3,
            enlarge_ratio=[1.0, 1.0], render_tgt_size=self.source_size, multiply=14, need_mask=True)
        rgb = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)
        b = [int(v) for v in self.face(rgb)]
        head = rgb[:, max(b[1], 0):b[3], max(b[0], 0):b[2]].permute(1, 2, 0).cpu().numpy()
        head = cv2.resize(head, (self.head_size, self.head_size), interpolation=cv2.INTER_AREA)
        Image.fromarray((image[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(dbg / f"{name}_input.png")
        Image.fromarray(head).save(dbg / f"{name}_head.png")
        head = torch.from_numpy(head / 255.0).float().permute(2, 0, 1)[None]
        t1 = sync()
        sp = {k: v.clone() for k, v in params.items()}
        gs, q, tm = self.model.infer_single_view(image[None].cuda().float(), head[None].cuda().float(), None, None, None,
                                                 None, None, smplx_params=sp)
        sp = {k: v.clone() for k, v in params.items()}
        sp["transform_mat_neutral_pose"] = tm
        posed = self.model.animation_infer_gs(gs, q, sp)
        return posed, {"preprocess_sec": round(t1 - t0, 3), "gaussian_inference_sec": round(sync() - t1, 3)}


def orbit_camera(deg, center, dist, cam_y):
    """OpenCV world->camera. Camera moves clockwise seen from above; 0 deg looks at the subject's front (+z)."""
    a = math.radians(deg)
    pos = np.array([center[0] - dist * math.sin(a), cam_y, center[2] + dist * math.cos(a)])
    f = np.array([center[0] - pos[0], 0.0, center[2] - pos[2]])
    f /= np.linalg.norm(f)
    down = np.array([0.0, -1.0, 0.0])
    right = np.cross(down, f)
    R = np.stack([right, down, f])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, -R @ pos
    return M


def framing(g, dist, frac):
    """Fixed intrinsics from scenario A: subject height = frac of the frame, vertical shift instead of tilt."""
    keep = g.opacity[:, 0] > 0.3
    v = g.xyz[keep]
    lo, hi = v[:, 1].quantile(0.0005).item(), v[:, 1].quantile(0.9995).item()
    c = [((v[:, i].quantile(0.01) + v[:, i].quantile(0.99)) / 2).item() for i in range(3)]
    cam_y = lo + 0.72 * (hi - lo)  # chest height
    f = frac * H * dist / (hi - lo)
    cy = H / 2 - f * (cam_y - (lo + hi) / 2) / dist
    return {"center": c, "cam_y": cam_y, "focal": f, "cy": cy, "dist": dist, "subject_height_m": hi - lo}


@torch.no_grad()
def render(g, fr, n, bg, ss=2):
    """Orbit render at ss x resolution, averaged down so the matted outline stays smooth."""
    from gsplat.rendering import rasterization
    K = torch.tensor([[ss * fr["focal"], 0, ss * W / 2], [0, ss * fr["focal"], ss * fr["cy"]], [0, 0, 1]],
                     dtype=torch.float32, device="cuda")
    back = torch.tensor(bg, dtype=torch.float32, device="cuda") / 255
    out = []
    for i in range(n):
        V = torch.tensor(orbit_camera(360.0 * i / n, fr["center"], fr["dist"], fr["cam_y"]), dtype=torch.float32, device="cuda")
        c, a, _ = rasterization(means=g.xyz.float(), quats=g.rotation.float(), scales=g.scaling.float(),
                                opacities=g.opacity.float().squeeze(-1), colors=g.shs.float().reshape(-1, 3),
                                viewmats=V[None], Ks=K[None], width=ss * W, height=ss * H, near_plane=0.01, far_plane=100.0,
                                eps2d=0.3, render_mode="RGB")
        # Side views carry a haze of faint, large Gaussians. Upstream drops alpha < 0.5 outright; a narrow
        # smoothstep removes the same haze but keeps an antialiased edge.
        al = a[0]
        t = ((al - 0.35) / 0.4).clamp(0, 1)
        m = t * t * (3 - 2 * t)
        img = c[0] / al.clamp_min(1e-4) * m + (1 - m) * back
        img = torch.nn.functional.avg_pool2d(img.permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
        out.append((img.clamp(0, 1) * 255).round().byte().cpu().numpy())
    return out


def encode(frames, path, fps=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
                          "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0, "ffmpeg failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lhm-root", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--shared-dir", required=True, type=Path, help="shared Phase 0 VTON images + manifest.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pose", choices=["est", "neutral", "upright"], default="upright")
    ap.add_argument("--views", type=int, default=144, help="video frames per turn; canonical frames = every views/36-th")
    ap.add_argument("--only", nargs="*", default=SCENARIOS)
    ap.add_argument("--points", type=int, default=40000)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    assert a.views % 36 == 0
    for k in ("lhm_root", "weights", "shared_dir", "out"):
        setattr(a, k, getattr(a, k).resolve())
    dbg = a.out / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    bg = (0xD8, 0xD6, 0xD0)
    manifest = json.loads((a.shared_dir / "manifest.json").read_text())
    inputs, shas = {}, {}
    for sid in SCENARIOS:
        inputs[sid] = a.shared_dir / f"{sid}_720x1280.png"
        shas[sid] = hashlib.sha256(inputs[sid].read_bytes()).hexdigest()
        assert shas[sid] == manifest["files"][inputs[sid].name]["sha256"], f"{sid}: input differs from manifest"
    a.person = inputs["scenario_a_original"]

    t0 = time.perf_counter()
    m = LHMTurntable(a.lhm_root, a.weights, a.points)
    rep = {"model_load_sec": round(sync() - t0, 3), "pose_mode": a.pose, "points": a.points, "views": a.views, "scenarios": {},
           "input_dir": str(a.shared_dir), "input_sha256": shas, "shared_vton_manifest": manifest}
    t = sync()
    betas, rotvec = m.estimate_body(a.person)
    params = m.smplx(betas, rotvec, a.pose)
    rep["body_estimation_sec"] = round(sync() - t, 3)
    rep["betas"] = [round(x, 4) for x in betas.tolist()]
    rep["rotvec"] = [[round(x, 4) for x in r] for r in rotvec.tolist()]
    if a.probe:  # pose comparison sheet for scenario A, not part of the deliverables
        rows = []
        for mode in ("est", "upright"):
            g, tm = m.reconstruct(a.person, m.smplx(betas, rotvec, mode), dbg)
            print(mode, tm, flush=True)
            rows.append(np.hstack(render(g, framing(g, dist=6.0, frac=0.82), 6, bg)[:5]))
        Image.fromarray(np.vstack(rows)).save(dbg / "pose_probe.png")
        print("rotvec", json.dumps(rep["rotvec"][:22]), "betas", rep["betas"])
        return
    fr = None
    for sid in a.only:
        t = sync()
        g, tm = m.reconstruct(inputs[sid], params, dbg, sid)
        if fr is None:
            fr = framing(g, dist=6.0, frac=0.82)
            rep["camera"] = {k: v for k, v in fr.items()}
        t1 = sync()
        frames = render(g, fr, a.views, bg)
        t2 = sync()
        encode(frames, a.out / "videos" / f"{sid}.mp4")
        fd = a.out / "frames" / sid
        fd.mkdir(parents=True, exist_ok=True)
        for i in range(36):
            Image.fromarray(frames[i * a.views // 36]).save(fd / f"frame_{i:03d}.png", compress_level=3)
        t3 = sync()
        ply = a.out / "ply" / f"{sid}.ply"
        ply.parent.mkdir(exist_ok=True)
        g.save_ply(str(ply))
        rep["scenarios"][sid] = {**tm, "render_sec": round(t2 - t1, 3), "encode_and_png_sec": round(t3 - t2, 3),
                                 "ply_save_sec": round(sync() - t3, 3), "total_sec": round(sync() - t, 3),
                                 "gaussians": int(g.xyz.shape[0]), "ply_bytes": ply.stat().st_size}
        print(sid, rep["scenarios"][sid], flush=True)
    # Second pass, timing only: separates one-off warm-up cost from the steady state. Outputs are not rewritten.
    rep["repeat_pass"] = {}
    for sid in a.only:
        t = sync()
        g, tm = m.reconstruct(inputs[sid], params, dbg, sid)
        t1 = sync()
        render(g, fr, a.views, bg)
        rep["repeat_pass"][sid] = {**tm, "render_sec": round(sync() - t1, 3), "total_sec": round(sync() - t, 3)}
        print("repeat", sid, rep["repeat_pass"][sid], flush=True)
    rep["torch_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    # files opened by native code (torch.jit / torch.load zip reader may bypass Python's open)
    pm = a.lhm_root / "pretrained_models"
    for q in ("gagatracker/vgghead/vgg_heads_l.trcd", "human_model_files/pose_estimate/multiHMR_896_L.pt",
              "sam2/sam2.1_hiera_large.pt", "BiRefNet-general-epoch_244.pth", "arcface_resnet18.pth",
              "RealESRGAN_x4plus.pth", "sapiens/pretrained/checkpoints/sapiens_1b/sapiens_1b_epoch_173_torchscript.pt2"):
        if (pm / q).exists():
            audit.add(pm / q)
    audit.add(a.weights / "model.safetensors")
    rep["files_loaded"] = audit.report()
    rep["python_modules"] = sorted({k.split(".")[0] for k in sys.modules if not k.startswith("_")})
    (a.out / "lhm_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
