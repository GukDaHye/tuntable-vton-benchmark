#!/usr/bin/env python3
"""Stage 2 building blocks: Wan2.2 I2V-A14B loading, turntable prompts, generation, 36-frame resampling."""
import os
import time

import numpy as np
import torch

MODEL = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
W, H, FRAMES = 720, 1280, 81
DISTILL = ("lightx2v/Wan2.2-Distill-Loras",
           "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
           "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors")

PERSON = ("a young woman with a short brown bob haircut, wearing {top}, a pastel yellow pleated skirt, "
          "white crew socks and white sneakers")
TOPS = {
    "scenario_a_original": "an oversized white short-sleeve t-shirt with black cursive lettering on the chest and a plain blank white back",
    "scenario_b_stripe": "a long-sleeve top with continuous navy and cream horizontal stripes wrapping evenly around the chest, both sleeves and the back",
    "scenario_c_sweatshirt": "a solid dark charcoal oversized drop-shoulder crewneck sweatshirt with ribbed cuffs and hem and a completely plain back",
    "scenario_d_cardigan": "a deep burgundy knit crewneck cardigan, closed, with one row of buttons only on the front placket, and a plain solid deep burgundy knit back with no buttons on the back",
}
TURN = ("Studio turntable video. {p}, stands still with arms relaxed at her sides on a slowly rotating turntable platform. "
        "The turntable carries her through one full 360 degree clockwise revolution at constant speed: front view, then side profile, "
        "then her back fully facing the camera with only the back of her head and the back of her clothes visible, then the other side profile, "
        "then front view again. Her body stays rigid like a mannequin, feet planted together, neutral expression. "
        "Static locked-off camera at chest height, full body in frame from head to shoes, plain seamless warm grey studio backdrop, "
        "soft even lighting, photorealistic, sharp detail.")
HALF_OUT = ("Studio turntable video. {p}, stands still with arms relaxed at her sides on a rotating turntable platform. "
            "The turntable turns her clockwise by half a revolution at constant speed, from front view through the side profile until her back "
            "fully faces the camera. Her body stays rigid like a mannequin, feet planted together. Static locked-off camera at chest height, "
            "full body in frame from head to shoes, plain seamless warm grey studio backdrop, soft even lighting, photorealistic, sharp detail.")
HALF_IN = ("Studio turntable video. {p}, stands still with arms relaxed at her sides on a rotating turntable platform, seen from behind. "
           "The turntable keeps turning her clockwise by half a revolution at constant speed, from back view through the other side profile until she "
           "faces the camera in front view. Her body stays rigid like a mannequin, feet planted together. Static locked-off camera at chest height, "
           "full body in frame from head to shoes, plain seamless warm grey studio backdrop, soft even lighting, photorealistic, sharp detail.")
NEG = ("walking, stepping, dancing, gesturing, raising arms, camera movement, zoom, cropped body, reversing direction, turning back halfway, "
       "stopping, extra limbs, duplicate person, deformed hands, distorted limbs, face change, identity drift, hair length change, "
       "clothes changing, text, watermark, subtitles, blurry, low quality, overexposed, cartoon, painting")
NEG_X = {
    "scenario_a_original": "lettering on the back",
    "scenario_b_stripe": "text, lettering, broken stripes, vertical stripes, solid color sleeves",
    "scenario_c_sweatshirt": "text, lettering, logo, print, hood, zipper",
    "scenario_d_cardigan": "buttons on the back, duplicated buttons on back, open cardigan, text, lettering",
}


def prompts(sc, template=TURN):
    p = PERSON.format(top=TOPS[sc])
    return template.format(p=p[0].upper() + p[1:]), NEG + ", " + NEG_X[sc]


def load_wan(distill=False, shift=5.0):
    """Both 14B experts, UMT5 and VAE fully on the GPU. distill adds the Apache-2.0 4-step LoRA (previews)."""
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline
    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=shift)
    if distill:
        pipe.load_lora_weights(DISTILL[0], weight_name=DISTILL[1], adapter_name="hi")
        pipe.load_lora_weights(DISTILL[0], weight_name=DISTILL[2], adapter_name="lo", load_into_transformer_2=True)
    pipe.to("cuda")
    torch.cuda.synchronize()
    return pipe, time.time() - t0


def generate(pipe, image, prompt, negative, last=None, seed=0, steps=40, g_hi=3.5, g_lo=3.5, w=W, h=H, frames=FRAMES):
    """Return uint8 frames (N, H, W, 3)."""
    from PIL import Image
    fit = lambda im: im.convert("RGB").resize((w, h), Image.LANCZOS)
    out = pipe(image=fit(image), last_image=fit(last) if last is not None else None, prompt=prompt, negative_prompt=negative,
               height=h, width=w, num_frames=frames, num_inference_steps=steps, guidance_scale=g_hi, guidance_scale_2=g_lo,
               generator=torch.Generator("cuda").manual_seed(seed), output_type="np").frames[0]
    torch.cuda.synchronize()
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def save_mp4(frames, path, fps=24, crf=16):
    import subprocess
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", path],
                   input=frames.tobytes(), check=True)


def contact(frames, path, n=12, tile=(180, 320)):
    from PIL import Image, ImageDraw
    ids = np.linspace(0, len(frames) - 1, n).round().astype(int)
    sheet = Image.new("RGB", (tile[0] * n, tile[1]))
    for k, i in enumerate(ids):
        t = Image.fromarray(frames[i]).resize(tile, Image.LANCZOS)
        ImageDraw.Draw(t).text((4, 4), f"f{i}", fill=(200, 0, 0))
        sheet.paste(t, (k * tile[0], 0))
    sheet.save(path)
