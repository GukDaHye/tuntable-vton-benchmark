#!/usr/bin/env python3
"""Assemble outputs/track_1/metrics.json from the final run, VRAM monitor, angle calibration and output files."""
import glob
import importlib.metadata as md
import json
import os
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = f"{REPO}/outputs/track_1"
HF = "/home/higgs/turntable-vton-bench/cache/hf/hub"
load = lambda n: json.load(open(f"{OUT}/{n}"))
ver = md.version


def rev(repo):
    p = f"{HF}/models--{repo.replace('/', '--')}/refs/main"
    return open(p).read().strip() if os.path.exists(p) else None


def probe(p):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,duration", "-of", "json", p], capture_output=True, text=True, check=True).stdout)["streams"][0]
    return {**j, "size_bytes": os.path.getsize(p)}


def comp(name, version, code, weights, commercial, note="", **k):
    return {"component": name, "version": version, "code_license": code, "weights_license": weights, "commercial_use": commercial, "note": note, **k}


def main():
    run, vram, ang = load("run_final.json"), load("vram_final.json"), load("angle_calibration.json")
    sc = run["scenarios"]
    swaps = [k for k in sc if k != "scenario_a_original"]
    warm = {k: sc[k]["total_sec"] for k in swaps}
    model_load = run["fashn_load_sec"] + run["wan_load_sec"]
    initial = round(model_load + sc["scenario_a_original"]["total_sec"], 2)
    avg = round(sum(warm.values()) / len(warm), 2)
    m = {
        "track": "track_1", "stack": "FASHN VTON v1.5 -> Wan2.2-I2V-A14B", "visual_grade": None,
        "visual_grade_note": "Builder does not self-grade; Neon grades independently.",
        "initial_avatar_sec": initial,
        "model_load_sec": {"fashn_vton": run["fashn_load_sec"], "wan22_a14b": run["wan_load_sec"], "total": round(model_load, 2)},
        "scenario_a_generation_sec": sc["scenario_a_original"]["total_sec"],
        "warm_swap_sec": warm, "warm_swap_avg_sec": avg,
        "warm_swap_breakdown": {k: {"fashn_vton_sec": sc[k]["vton_sec"], "wan_360_sec": sc[k]["wan_sec"]} for k in swaps},
        "cumulative_sec": {"actual_a_to_d": round(model_load + sum(v["total_sec"] for v in sc.values()), 2),
                           "projected_3_garments": round(initial + 3 * avg, 2), "projected_10_garments": round(initial + 10 * avg, 2)},
        "timing_note": "Weights already on local disk. Timings exclude writing files, 36-frame extraction and sheets.",
        **{k: vram[k] for k in ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "foreign_peak_mib", "wall_time_sec", "gpu_lock_held")},
        "vram_scope": "FASHN VTON and both Wan 14B experts, UMT5 and VAE resident in one process, no offload.",
        "resolution": [720, 1280], "canonical_frames_per_scenario": 36, "generated_frames_per_scenario": 81,
        "videos": {os.path.basename(p)[:-4]: probe(p) for p in sorted(glob.glob(f"{OUT}/videos/*.mp4"))},
        "canonical_frame_files": {k: len(glob.glob(f"{OUT}/frames/{k}/frame_*.png")) for k in sc},
        "generation": {
            "wan": {"model": "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "steps": run["steps"], "guidance_high_low": run["guidance"], "flow_shift": run["flow_shift"],
                    "scheduler": "UniPC", "dtype": "bfloat16 (VAE float32)", "seed": run["wan_seed"], "lora_in_final_outputs": False, "fallback_5b_used": False,
                    "prompts": {k: {"positive": sc[k]["prompt"], "negative": sc[k]["negative_prompt"]} for k in sc}},
            "fashn": {"steps": run["vton_steps"], "guidance": 1.5, "category": "tops", "garment_photo_type": "flat-lay", "segmentation_free": True, "seeds": run["vton_seed"]}},
        "disclosures": [
            "The 0-degree image is given to Wan as both first and last frame so the loop closes at 360 degrees. No back keyframe was used.",
            "Garment BACK photos were not used in Track 1: every back view is Wan's inference from the front image and the text prompt, not a reproduction of the real garment back.",
            "Prompt, method and Wan seed 0 were checked with 480x832 previews using the lightx2v 4-step LoRA (Apache-2.0). No final frame was made with the LoRA.",
            "FASHN seeds were chosen by eye: stripe seed 5 out of 7 tried (42, 7, 0, 1, 2, 3, 5); sweatshirt and cardigan seed 42 out of 2 tried. Selection time is not in the timings.",
            "FASHN outputs 576x864. Only its changed garment region is upscaled and blended into the 832x1248 photo; everything else at 0 degrees is the original photo.",
            "Wan does not turn at constant speed. The 36 frames are generated frames (no interpolation) chosen by body angle measured from DWPose shoulders; the MP4s keep Wan's native timing.",
        ],
        "observed_defects": [
            "B stripe: a slit-like vertical break in the stripes at the lower back hem, visible around 170-240 degrees; small stripe mismatches beside the arms and at the front belly fold.",
            "All scenarios: eyes are lowered around 40-60 degrees although the prompt asks for a neutral look; nose and lips differ slightly from the photo in three-quarter views.",
            "Skirt pleat layout and hair strands seen from behind differ slightly between scenarios, because each back view is generated independently.",
            "She pivots on her feet rather than standing on a rigid turntable, so foot spacing changes and the floor shadow does not rotate.",
            "Faint vertical streaks in the top and bottom backdrop padding come from the shared 720x1280 input canvas.",
        ],
        "angle_calibration": {k: {x: y for x, y in v.items() if x != "shoulder_signed_px"} for k, v in ang.items()},
        "license_audit": [
            comp("FASHN VTON v1.5", "1.5.0 @ 194a30deb69ebf9acc445a13a8695a0d85aa16ea", "Apache-2.0", "Apache-2.0 (fashn-ai/fashn-vton-1.5)", "yes"),
            comp("DWPose + YOLOX ONNX", "fashn-ai/DWPose", "Apache-2.0", "Apache-2.0", "yes", "Also used to measure rotation angle."),
            comp("FASHN Human Parser", ver("fashn-human-parser"), "NVIDIA Source Code License for SegFormer (non-commercial)", "NVIDIA Source Code License for SegFormer (non-commercial)", "NO",
                 "Weights are NOT loaded for generation: with segmentation_free=True and flat-lay input the parser result is never used, so it is replaced by a stub. "
                 "The installed package is still imported for its label constants, and FASHN's official download script cached the weights on the server.",
                 weights_loaded_at_runtime=False,
                 commercial_path="Vendor the few label constants, drop the fashn-human-parser dependency and skip its download. Masked mode or model-worn garment photos would need a commercially licensed parser."),
            comp("Wan2.2-I2V-A14B", rev("Wan-AI/Wan2.2-I2V-A14B-Diffusers"), "Apache-2.0", "Apache-2.0", "yes", "Two 14B experts and Wan VAE."),
            comp("UMT5-XXL text encoder (in Wan repo)", rev("Wan-AI/Wan2.2-I2V-A14B-Diffusers"), "Apache-2.0", "Apache-2.0", "yes"),
            comp("lightx2v Wan2.2-Distill-Loras", rev("lightx2v/Wan2.2-Distill-Loras"), "n/a", "Apache-2.0", "yes", "Development previews only."),
            *[comp(p, ver(p), l, "n/a", "yes") for p, l in (("diffusers", "Apache-2.0"), ("transformers", "Apache-2.0"), ("accelerate", "Apache-2.0"), ("peft", "Apache-2.0"),
              ("torch", "BSD-3-Clause"), ("torchvision", "BSD-3-Clause"), ("onnxruntime-gpu", "MIT"), ("opencv-python-headless", "Apache-2.0"), ("safetensors", "Apache-2.0"),
              ("tokenizers", "Apache-2.0"), ("sentencepiece", "Apache-2.0"), ("ftfy", "Apache-2.0"), ("einops", "MIT"), ("numpy", "BSD-3-Clause and others"), ("scipy", "BSD-3-Clause"), ("pillow", "MIT-CMU"))],
            comp("NVIDIA CUDA / cuDNN wheels", "cu12.8", "NVIDIA proprietary EULA", "n/a", "yes, under EULA terms", "Runtime dependency of torch."),
            comp("FFmpeg + libx264", "9.1 conda-forge", "GPL (--enable-gpl --enable-version3)", "n/a", "conditional",
                 "Separate command-line process for MP4 encoding, not linked. Do not ship this binary in a closed product; use a hardware encoder, OpenH264 or an x264 commercial licence. H.264 patents are separate."),
        ],
        "installed_packages": sorted({f"{d.metadata['Name']}=={d.version}" for d in md.distributions()}),
    }
    json.dump(m, open(f"{OUT}/metrics.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: m[k] for k in ("initial_avatar_sec", "model_load_sec", "warm_swap_sec", "warm_swap_avg_sec", "cumulative_sec", "peak_vram_own_gb", "residual_vram_own_mib", "foreign_active", "videos", "canonical_frame_files")}, indent=1))


if __name__ == "__main__":
    main()
