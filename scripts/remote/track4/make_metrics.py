#!/usr/bin/env python3
"""Assemble outputs/track_4/metrics.json from the final run, VRAM monitor, angle calibration, shared manifest and notes.json."""
import glob
import importlib.metadata as md
import json
import os
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = f"{REPO}/outputs/track_4"
SHARED = f"{REPO}/assets/preprocessed/vton_shared"
REV = "b8fff7315c768468a5333511427288870b2e9635"
load = lambda p: json.load(open(p))
ver = md.version


def probe(p):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,duration", "-of", "json", p], capture_output=True, text=True, check=True).stdout)["streams"][0]
    return {**j, "size_bytes": os.path.getsize(p)}


def comp(name, version, code, weights, commercial, note="", **k):
    return {"component": name, "version": version, "code_license": code, "weights_license": weights, "commercial_use": commercial, "note": note, **k}


def main():
    run, vram, ang = (load(f"{OUT}/{n}.json") for n in ("run_final", "vram_final", "angle_calibration"))
    man, notes = load(f"{SHARED}/manifest.json"), load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.json"))
    sc, A = run["scenarios"], "scenario_a_original"
    swaps = [k for k in sc if k != A]
    vton, vload, wload = man["vton_warm_sec"], man["vton_model_load_sec"], run["wan_load_sec"]
    warm = {k: round(vton[k] + sc[k]["wan_sec"], 2) for k in swaps}
    avg = round(sum(warm.values()) / len(warm), 2)
    initial = round(wload + sc[A]["wan_sec"], 2)
    full = round(initial + vload, 2)
    want = {k: man["files"][f"{k}_720x1280.png"]["sha256"] for k in sc}
    m = {
        "track": "track_4", "stack": "Shared FASHN VTON v1.5 -> Wan2.2-TI2V-5B", "visual_grade": None,
        "visual_grade_note": "Builder does not self-grade; Neon grades independently.",
        "initial_avatar_sec": initial, "initial_avatar_sec_including_shared_vton_load": full,
        "model_load_sec": {"wan22_ti2v_5b": wload, "shared_fashn_vton_phase0": vload, "total_including_shared_vton": round(wload + vload, 2)},
        "scenario_a_generation_sec": sc[A]["wan_sec"],
        "wan_5b_gen_sec": {k: sc[k]["wan_sec"] for k in swaps},
        "warm_swap_sec": warm, "warm_swap_avg_sec": avg,
        "warm_swap_breakdown": {k: {"fashn_vton_sec": vton[k], "wan_360_sec": sc[k]["wan_sec"]} for k in swaps},
        "cumulative_sec": {"actual_a_to_d": round(full + sum(warm.values()), 2), "projected_3_garments": round(full + 3 * avg, 2),
                           "projected_10_garments": round(full + 10 * avg, 2)},
        "timing_note": "Weights already on local disk (page cache warm). FASHN times are the Phase 0 measurements in vton_shared/manifest.json, not re-run here. Cumulative values include the FASHN load. "
                       "Timings exclude writing files, 36-frame extraction, time reversal and sheets, as in Track 1.",
        **{k: vram[k] for k in ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "foreign_peak_mib", "wall_time_sec", "gpu_lock_held", "gpu_before_mib", "gpu_after_mib")},
        "free_vram_before_run_gb": run["free_vram_before_gb"], "total_vram_gb": run["total_vram_gb"],
        "torch_peak_allocated_gb": {k: sc[k]["torch_peak_gb"] for k in sc},
        "offload_or_quantization_used": False,
        "vram_scope": "Wan 5B transformer (bf16), UMT5-XXL (bf16) and VAE (float32) resident in one process, no offload, no tiling. FASHN is not in this process "
                      f"(Phase 0 peak {man['vton_peak_vram_own_gb']} GB), whereas Track 1's peak has FASHN resident too. Peak includes PyTorch's cached memory.",
        "input_sha256": {k: {"sha256": sc[k]["input_sha256"], "matches_manifest": sc[k]["input_sha256"] == want[k]} for k in sc},
        "input_preparation": "720x1280 shared PNG, 8 px cropped left and right to 704x1280; no scaling.",
        "resolution": [704, 1280], "canonical_frames_per_scenario": 36, "generated_frames_per_scenario": run["frames"],
        "videos": {os.path.basename(p)[:-4]: probe(p) for p in sorted(glob.glob(f"{OUT}/videos/*.mp4"))},
        "canonical_frame_files": {k: len(glob.glob(f"{OUT}/frames/{k}/frame_*.png")) for k in sc},
        "generation": {"wan": {
            "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "revision": REV, "steps": run["steps"], "guidance": run["guidance"], "flow_shift": run["flow_shift"],
            "scheduler": run["scheduler"], "dtype": "bfloat16 (VAE float32)", "seeds": run["seeds"], "lora_in_final_outputs": False,
            "prompts_source": f"scripts/remote/track4/{run['prompts_file']}: A, B, C verbatim from outputs/track_1/metrics.json; D with the turn reworded (see disclosures)",
            "conditioning": notes["conditioning"],
            "prompts": {k: {"positive": sc[k]["prompt"], "negative": sc[k]["negative_prompt"]} for k in sc}},
            "shared_fashn_vton": {"source": man["source"], "seeds": man["seeds"]}},
        "trials": notes["trials"], "disclosures": notes["disclosures"], "observed_defects": notes["observed_defects"],
        "angle_calibration": {k: {x: y for x, y in v.items() if x != "shoulder_signed_px"} for k, v in ang.items()},
        "license_audit": [
            comp("Wan2.2-TI2V-5B (transformer + Wan2.2 VAE)", REV, "Apache-2.0", "Apache-2.0", "yes", "Hugging Face model card licence at the pinned revision."),
            comp("UMT5-XXL text encoder (in Wan repo)", REV, "Apache-2.0", "Apache-2.0", "yes"),
            comp("FASHN VTON v1.5 (shared Phase 0 input)", "1.5.0", "Apache-2.0", "Apache-2.0 (fashn-ai/fashn-vton-1.5)", "yes", "Not run in Track 4; its Phase 0 images are the inputs."),
            comp("FASHN Human Parser (dependency of FASHN VTON)", ver("fashn-human-parser"), "NVIDIA Source Code License for SegFormer (non-commercial)",
                 "NVIDIA Source Code License for SegFormer (non-commercial)", "NO",
                 "Not loaded in Track 4. Phase 0 used segmentation_free=True with flat-lay photos, where the parser result is unused.", weights_loaded_at_runtime=False,
                 commercial_path="Vendor the few label constants, drop the fashn-human-parser dependency and skip its download."),
            comp("DWPose + YOLOX ONNX", "fashn-ai/DWPose", "Apache-2.0", "Apache-2.0", "yes", "Only used after generation to measure rotation angle."),
            *[comp(p, ver(p), l, "n/a", "yes") for p, l in (("diffusers", "Apache-2.0"), ("transformers", "Apache-2.0"), ("accelerate", "Apache-2.0"), ("torch", "BSD-3-Clause"),
              ("onnxruntime-gpu", "MIT"), ("opencv-python-headless", "Apache-2.0"), ("safetensors", "Apache-2.0"), ("tokenizers", "Apache-2.0"), ("ftfy", "Apache-2.0"),
              ("numpy", "BSD-3-Clause and others"), ("scipy", "BSD-3-Clause"), ("pillow", "MIT-CMU"))],
            comp("NVIDIA CUDA / cuDNN wheels", "cu12.8", "NVIDIA proprietary EULA", "n/a", "yes, under EULA terms", "Runtime dependency of torch."),
            comp("FFmpeg + libx264", "9.1 conda-forge", "GPL (--enable-gpl --enable-version3)", "n/a", "conditional",
                 "Separate command-line process for MP4 encoding, not linked. Do not ship this binary in a closed product; use a hardware encoder, OpenH264 or an x264 commercial licence. H.264 patents are separate."),
        ],
        "environment": "Reused /home/higgs/turntable-vton-bench/envs/track1 unchanged; package list in outputs/track_1/metrics.json.",
    }
    assert all(v["matches_manifest"] for v in m["input_sha256"].values())
    json.dump(m, open(f"{OUT}/metrics.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: m[k] for k in ("initial_avatar_sec", "initial_avatar_sec_including_shared_vton_load", "model_load_sec", "warm_swap_sec", "warm_swap_avg_sec", "cumulative_sec",
                                        "peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "free_vram_before_run_gb", "videos", "canonical_frame_files")}))


if __name__ == "__main__":
    main()
