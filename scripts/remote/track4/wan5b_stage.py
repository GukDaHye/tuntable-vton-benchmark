#!/usr/bin/env python3
"""Wan2.2-TI2V-5B building blocks: loading, conditioning modes, native 704x1280 generation, MP4 and contact sheet."""
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SHARED = f"{REPO}/assets/preprocessed/vton_shared"
MODEL, REVISION = "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b8fff7315c768468a5333511427288870b2e9635"
W, H, FPS = 704, 1280, 24
SCENARIOS = ("scenario_a_original", "scenario_b_stripe", "scenario_c_sweatshirt", "scenario_d_cardigan")
PROMPTS = json.load(open(f"{HERE}/prompts_track1.json"))  # copied verbatim from outputs/track_1/metrics.json


def shared_input(sc):
    """Shared Phase 0 image, hash-checked, with 8 px cropped left and right (720 -> 704, no scaling)."""
    p = f"{SHARED}/{sc}_720x1280.png"
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    want = json.load(open(f"{SHARED}/manifest.json"))["files"][os.path.basename(p)]["sha256"]
    assert sha == want, f"{p}: sha256 {sha} != manifest {want}"
    im = Image.open(p).convert("RGB")
    assert im.size == (720, 1280)
    return im.crop((8, 0, 712, 1280)), sha


def load():
    """Official 5B weights, everything resident on the GPU: bf16 transformer and UMT5, float32 VAE, no LoRA."""
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    class LoopPipeline(WanImageToVideoPipeline):
        """Adds last-frame conditioning, which the stock 5B path (expand_timesteps) accepts but silently ignores.

        TI2V-5B conditions by writing a clean latent and giving its tokens timestep 0. The same rule is applied to
        the last latent, which holds the final 4 frames (taken from the end of a 17-frame still of last_image,
        because the VAE is causal and its first latents are not in steady state). Weights unchanged.
        """

        def prepare_latents(self, image, *args, **kw):
            args = list(args)
            last = args.pop() if len(args) == 10 else kw.pop("last_image", None)
            latents, cond, mask = super().prepare_latents(image, *args, **kw)
            if last is None:
                return latents, cond, mask
            still = last.unsqueeze(2).repeat(1, 1, 17, 1, 1).to(self.vae.device, self.vae.dtype)
            z = self.vae.encode(still).latent_dist.mode()
            mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(z)
            std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1).to(z)
            z = ((z - mean) / std).to(cond)
            full = torch.zeros_like(latents)
            full[:, :, :1], full[:, :, -1:] = cond, z[:, :, -1:]
            mask = mask.clone()
            mask[:, :, -1] = 0
            return latents, full, mask

    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(MODEL, revision=REVISION, subfolder="vae", torch_dtype=torch.float32)
    pipe = LoopPipeline.from_pretrained(MODEL, revision=REVISION, vae=vae, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    torch.cuda.synchronize()
    assert pipe.config.expand_timesteps and pipe.transformer.dtype == torch.bfloat16 and pipe.vae.dtype == torch.float32
    return pipe, time.time() - t0


def generate(pipe, image, prompt, negative, loop=False, seed=0, steps=50, guidance=5.0, frames=121):
    """Return uint8 frames (N, 1280, 704, 3)."""
    out = pipe(image=image, last_image=image if loop else None, prompt=prompt, negative_prompt=negative, height=H, width=W,
               num_frames=frames, num_inference_steps=steps, guidance_scale=guidance,
               generator=torch.Generator("cuda").manual_seed(seed), output_type="np").frames[0]
    torch.cuda.synchronize()
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def save_mp4(frames, path, fps=FPS, crf=16):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", path],
                   input=frames.tobytes(), check=True)


def contact(frames, path, n=16, tile=(176, 320)):
    ids = np.linspace(0, len(frames) - 1, n).round().astype(int)
    sheet = Image.new("RGB", (tile[0] * (n // 2), tile[1] * 2))
    for k, i in enumerate(ids):
        t = Image.fromarray(frames[i]).resize(tile, Image.LANCZOS)
        ImageDraw.Draw(t).text((4, 4), f"f{i}", fill=(200, 0, 0))
        sheet.paste(t, (k % (n // 2) * tile[0], k // (n // 2) * tile[1]))
    sheet.save(path)
