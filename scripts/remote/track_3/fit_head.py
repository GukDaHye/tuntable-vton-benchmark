#!/usr/bin/env python3
"""Stage 1: fit GNM Head to the selfie (GLR landmarks -> GMR init -> PnP -> landmark fitter).

Runs in .venv-gnm. Fits one candidate per --fov and keeps the lowest landmark error;
writes gnm_head_params.npz/.json and fit_overlay.png.
"""
import argparse
import dataclasses
import glob
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter, forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics, landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax, gnm_numpy
from PIL import Image, ImageDraw

HF = os.environ.get("HF_HOME", "/home/higgs/turntable-vton-bench/cache/hf")


def cached(repo, rel):
    hits = sorted(glob.glob(f"{HF}/hub/models--google--{repo}/snapshots/*/{rel}"))
    if not hits:
        raise SystemExit(f"{repo}/{rel} is not in the shared cache {HF}")
    return hits[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fov", type=float, nargs="+", default=[35, 45, 53, 62], help="long-edge FOV candidates, degrees")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--expression-prior", type=float, default=0.2,
                    help="above the preset 0.05, so that shape is explained by identity where possible")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)

    sample = sample_data_loader.load_sample(a.image)
    H, W = sample.images.shape[:2]
    with Image.open(a.image) as im:
        full_w, full_h = im.size
    glr = landmarks.LandmarkModel.from_custom_dir(cached("glr-v4", "v4_0/tflite/glr_head_large"))
    gmr_model = gmr.GMRModel.from_custom_dir(cached("gmr-v4", "v4_0/tflite/gmr_head"),
                                            signature="inference_with_camera_to_image")
    gnm_np = gnm_numpy.GNM.from_custom_file(cached("gnm-v4", "v4_0/gnm_head.npz"))
    gnm_loader.register_fitter_vertex_groups(gnm_np)
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_IMAGE, gnm_np=gnm_np, image_processor=sample.image_processor)
    head = pipeline_module.ProcessorPipeline(processors=(
        builder.processors[0],
        box_processor.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=glr)),
        landmarks_processor.DenseLandmarksProcessor(model=glr, refinement_steps=2),
        *builder.processors[1:],
        landmark_weights.OutOfFrameWeightsProcessor()))
    obs0, par0 = head.process(collection_module.Collection(), parameters_module.FittingParameters())
    print(f"landmarks done {time.time() - t0:.1f}s, image {W}x{H}", flush=True)

    fwd = lambda parameters, collection: forward.landmark_fitting_forward(
        gnm_jnp=gnm_jnp, parameters=parameters, collection=collection)
    stage = dataclasses.replace(presets.single_image_preset()[0], num_steps=a.steps,
                                learning_rate=presets.warmup_cosine_schedule(a.steps))
    results = []
    for fov in a.fov:
        t = time.time()
        fitter = first_order_fitter.FirstOrderFitter(
            stages=(stage,), forward_fn=fwd, verbose=False,
            losses=face_losses.build_face_loss(
                gnm_np=gnm_np, overrides={"expression_prior.weight": a.expression_prior}))
        tail = pipeline_module.ProcessorPipeline(processors=(
            intrinsics.IntrinsicsFromImageSizeProcessor(fov_degrees=fov),
            gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
            pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np), fitter))
        obs, par = tail.process(obs0, par0)
        out = fwd(par, obs)
        lm = obs.landmarks
        gt = np.asarray(lm.points).reshape(-1, 2)
        pred = np.asarray(out.landmarks_2d).reshape(-1, 2)
        w = np.asarray(lm.weights).reshape(-1) if lm.weights is not None else np.ones(len(gt))
        err = np.linalg.norm(gt - pred, axis=1)
        cam = out.camera
        r = {"fov_init_deg": fov, "gt": gt, "pred": pred, "weights": w, "err": err,
             "K": np.asarray(cam.intrinsic_matrix).reshape(3, 3),
             "world_to_camera": np.asarray(cam.world_to_camera_matrix).reshape(4, 4),
             "identity": np.asarray(par.gnm.identity.value).reshape(-1),
             "expression": np.asarray(par.gnm.expression.value).reshape(-1),
             "rotations": np.asarray(par.gnm.rotations.value).reshape(-1, 3),
             "translation": np.asarray(par.gnm.translation.value).reshape(3),
             "posed_verts": np.asarray(out.vertices).reshape(-1, 3), "sec": time.time() - t}
        r["wrmse"] = float(np.sqrt((w * err**2).sum() / w.sum()))
        r["fov_final"] = float(np.degrees(2 * np.arctan(max(W, H) / 2 / r["K"][0, 0])))
        print(f"fov {fov} -> {r['fov_final']:.1f}: rmse {np.sqrt((err**2).mean()):.2f}px weighted {r['wrmse']:.2f}px "
              f"|id| {np.linalg.norm(r['identity']):.2f} |expr| {np.linalg.norm(r['expression']):.2f} "
              f"dist {np.linalg.norm(r['posed_verts'].mean(0)):.3f}m {r['sec']:.0f}s", flush=True)
        results.append(r)

    best = min(results, key=lambda r: r["wrmse"])
    s = full_w / W
    K = best["K"].copy()
    K[:2] *= s
    zero = np.zeros((4, 3), np.float32)
    neutral = np.asarray(gnm_np(identity=best["identity"], expression=np.zeros(383, np.float32),
                                rotations=zero, translation=np.zeros(3, np.float32)))
    rest = np.asarray(gnm_np(identity=best["identity"], expression=best["expression"],
                             rotations=zero, translation=np.zeros(3, np.float32)))
    np.savez(os.path.join(a.out_dir, "gnm_head_params.npz"),
             identity=best["identity"], expression=best["expression"], rotations=best["rotations"],
             translation=best["translation"], K=K, world_to_camera=best["world_to_camera"],
             image_size=np.array([full_w, full_h]), posed_verts=best["posed_verts"],
             canonical_verts=neutral, unposed_expression_verts=rest,
             landmarks_image=best["gt"] * s, landmarks_projected=best["pred"] * s, landmark_weights=best["weights"])
    info = {
        "models": ["glr-v4/glr_head_large", "gmr-v4/gmr_head", "gnm-v4/gnm_head"],
        "image_size": [full_w, full_h], "fit_image_size": [W, H], "landmark_count": len(best["gt"]),
        "landmark_rmse_px": round(float(np.sqrt((best["err"]**2).mean()) * s), 3),
        "landmark_weighted_rmse_px": round(best["wrmse"] * s, 3),
        "landmark_median_error_px": round(float(np.median(best["err"]) * s), 3),
        "landmark_p95_error_px": round(float(np.percentile(best["err"], 95) * s), 3),
        "rmse_px_is_in": "original photo pixels",
        "fov_long_edge_deg": round(best["fov_final"], 2),
        "candidates": [{k: round(float(r[k]), 3) for k in ("fov_init_deg", "fov_final", "wrmse", "sec")} for r in results],
        "canonical_pose": "head/neck/eye rotations and translation set to zero; fitted identity unchanged",
        "mesh_used_by_avatar": "unposed_expression_verts: zero pose, fitted closed-mouth resting expression kept "
                               "(canonical_verts = zero pose and zero expression)",
        "expression_prior_weight": a.expression_prior,
        "identity": best["identity"].round(5).tolist(), "expression": best["expression"].round(5).tolist(),
        "K": K.round(4).tolist(), "world_to_camera": best["world_to_camera"].round(6).tolist(),
        "rotations_axis_angle": best["rotations"].round(5).tolist(), "translation": best["translation"].round(5).tolist(),
        "runtime_sec": round(time.time() - t0, 1)}
    with open(os.path.join(a.out_dir, "gnm_head_params.json"), "w") as f:
        json.dump(info, f, indent=1)

    im = Image.open(a.image).convert("RGB")
    d = ImageDraw.Draw(im)
    for (x, y), (u, v) in zip(best["gt"] * s, best["pred"] * s):
        d.line([x, y, u, v], fill=(255, 255, 0), width=2)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(0, 255, 0))
        d.ellipse([u - 2, v - 2, u + 2, v + 2], fill=(255, 0, 0))
    im.save(os.path.join(a.out_dir, "fit_overlay.png"))
    print({k: v for k, v in info.items() if "px" in k or k in ("runtime_sec", "fov_long_edge_deg")})


if __name__ == "__main__":
    main()
