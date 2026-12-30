# turntable-vton-benchmark — Architecture, Rules & Defect Prevention Log

## 1. Mission & Role Separation
- **Goal:** Fairly benchmark 3 architectures on the H200 server (`higgs@172.30.1.212`, 141GB VRAM) starting from a single 2D full-body user photo (`assets/preprocessed/user_fullbody_clean.png`) across 4 sequential scenarios (Original + 3 standalone upper garments: Stripe Longsleeve, Charcoal Oversized Sweatshirt, Deep Burgundy Buttoned Knit Cardigan):
  - **Track 1 (`track-1-2d-video`):** `FASHN VTON v1.5` (Apache-2.0) 2D upper swap → `Wan2.2` I2V (Apache-2.0, **14B preferred**, 5B fallback only if 14B impossible) 360° turntable video (`>= 720p`, full 360° revolution).
  - **Track 2 (`track-2-3dgs-lhm`):** `FASHN VTON v1.5` 2D upper swap → `LHM` (Large Animatable Human Reconstruction Model, Apache-2.0) single-image 3DGS avatar → 360° camera orbit (`>= 36` frames) rendered to MP4/WebM + frame sequence.
  - **Track 3 (`track-3-gnm-3d`):** `GNM Head + Body` (Apache-2.0) 1-time 3D avatar reconstruction from `user_fullbody_clean.png` (with consistent short bob hair, yellow pleated skirt, white socks, white sneakers) → Mode 2 (Front + Back `.png`) garment reconstruction + `NVIDIA Warp XPBD` (Apache-2.0) fabric-tuned drape → Blender Cycles (CUDA, ACES Filmic, soft shadows) 360° turntable (`>= 36` frames).
- **Strict Role Separation:**
  - **Neon (Orchestrator & Verifier):** Owns `CLAUDE.md`, `specs/contract.json`, `specs/eval_rubric.md`; dispatches Builder tasks; performs independent visual grading (`0–100`, Visual Veto `< 50`); runs license audit; authors final comparison report & local sync verification.
  - **Claude Code (Builder):** Implements pipelines, remote isolated envs, inference, rendering, and verification sheets. **SELF-APPROVAL IS FORBIDDEN.** Report only factual metrics, timings, VRAM, artifact paths, license inventory, and observed defects.

## 2. Remote H200 Isolation & NO-AUTO-CLEANUP Override (CRITICAL)
- **Host:** `ssh -o BatchMode=yes higgs@172.30.1.212` (ALWAYS pass `-o BatchMode=yes` to every `ssh`/`scp`/`rsync`).
- **Single-Folder Containment:** ALL code, envs, portable tools, Blender resources, and caches (`HOME`, `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `CONDA_PKGS_DIRS`, `XDG_CACHE_HOME`, `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `OPTIX_CACHE_PATH`, `BLENDER_USER_RESOURCES`, `PLAYWRIGHT_BROWSERS_PATH`) MUST live strictly inside `/home/higgs/turntable-vton-bench/`.
- **Forbidden Actions:**
  - NEVER run `sudo`, `apt`, or `apt-get`.
  - NEVER edit `~/.bashrc`, `~/.profile`, `~/.config`, or `~/.ssh/authorized_keys`.
  - NEVER touch other projects (`/home/higgs/hair-bench*`, `/home/higgs/garment-tee-bench`, etc.) or their processes.
  - NEVER delete or overwrite `/home/higgs/turntable-vton-bench/.env` (contains user's `HF_TOKEN`). Only update the `# >>> turntable-vton-bench >>>` managed block and preserve mode `600`.
  - **NO REMOTE AUTO-CLEANUP:** At project completion, DO NOT delete `/home/higgs/turntable-vton-bench`, `.env`, or `~/.ssh/authorized_keys`. Only terminate leftover processes strictly owned by `/home/higgs/turntable-vton-bench` and release `/tmp/gpu_turntable.lock` so GPU VRAM is returned cleanly.
- **CUDA & GPU Locking:**
  - Export `TORCH_CUDA_ARCH_LIST="9.0"` for all CUDA extension builds on Hopper H200.
  - Wrap every GPU job with `scripts/gpu_lock_turntable.sh` (`/tmp/gpu_turntable.lock`) and `scripts/remote/vram_monitor_turntable.py` so own-process peak VRAM and foreign GPU load are cleanly separated.

## 3. Fixed Inputs & Canonical Mapping
- **User Full-Body Photo (Original):** `assets/samples/user_fullbody.jpg` (832×1248 WebP bytes with `.jpg` extension; bottom-right 4-point star watermark).
- **User Clean Input (Used by ALL 3 Tracks):** `assets/preprocessed/user_fullbody_clean.png` (watermark removed cleanly to matched background tone; zero residual star mark).
- **3 Standalone Upper Garments (Front + Back pairs, 1790×2240 PNG, bottom-right faint star watermarks MUST be 100% excluded from `SAM 2.1` masks):**
  1. **Garment 1 (`garment_1_stripe_longsleeve`):** Navy & cream horizontal striped longsleeve top
     - Source files in `assets/samples/`: `tee_lettering_front.png` (Front) & `tee_lettering_back.png` (Back) *(user staged the striped longsleeve under these filenames — NEVER rename/delete originals; read canonical preprocessed copies under `assets/preprocessed/garments/stripe_longsleeve_*`)*
  2. **Garment 2 (`garment_2_charcoal_sweatshirt`):** Charcoal oversized drop-shoulder crewneck sweatshirt
     - Source files: `sweatshirt_charcoal_front.png` & `sweatshirt_charcoal_back.png`
  3. **Garment 3 (`garment_3_burgundy_cardigan`):** Deep burgundy buttoned knit crewneck cardigan (standalone top; 8 front buttons, plain knit back with ZERO buttons)
     - Source files: `cardigan_burgundy_front.png` & `cardigan_burgundy_back.png`
- **Reference Read-Only Repo (Track 3 reuse allowed, NEVER modify):** `/Users/dahye/orca/projects/avatar-realism-benchmark`

## 4. Unified Output & Fair Comparison Contract
- **Resolution:** `720 × 1280` (portrait 720p HD) across all 3 tracks.
- **Backdrop & Framing:** Neutral light warm-grey studio backdrop matching `user_fullbody_clean.png` (approx `#D8D6D0`), centered full-body head-to-toe framing (~82% frame height), eye/chest-level camera, smooth clockwise 360° orbit (`>= 36` canonical frames: `0°, 10°, ..., 350°`).
- **Required Deliverables per Track (`outputs/track_{1,2,3}/`):**
  - 4 MP4 videos (`scenario_a_original.mp4`, `scenario_b_stripe.mp4`, `scenario_c_sweatshirt.mp4`, `scenario_d_cardigan.mp4`)
  - 36 canonical PNG/WebP turntable frames per scenario (`frames/<scenario>/frame_000.png` .. `frame_035.png`)
  - 4 six-angle strips (`strips/<scenario>_6angles.png` showing `0° · 60° · 120° · 180° · 240° · 300°`)
  - 1 four-scenario Front/Back consistency sheet (`sheets/track_<N>_4scenario_front_back.png`)
  - `metrics.json` (Cold setup time, Warm swap latency per garment, Peak own VRAM GB, Residual own VRAM MiB `== 0`, exact model/checkpoint/prior license audit data)

## 5. Commercial License Policy
- Prefer Apache-2.0 / MIT / BSD stacks (`FASHN VTON v1.5`, `Wan2.2`, `LHM`, `GNM`, `NVIDIA Warp`, `SAM 2.1`).
- Strictly avoid paid APIs, `briaai/RMBG-2.0` (CC BY-NC-4.0), `MoGe-2` (CC BY-NC-SA 4.0), `nvdiffrast`/`cuBVH` (NVIDIA NC), GPL-3.0 (`sentfromspacevr`, `CGAL`).
- For `LHM` (Track 2) or any 3DGS model that internally depends on `SMPL-X` or other non-commercial body priors/weights: explicitly separate **Code License vs Model Weights / Body Prior License** in `metrics.json` and `reports/license_audit.md`, and document concrete commercial replacement paths.

## 6. Visual Veto & Failure Recovery (Max 3 Attempts)
- **Instant Visual Veto (`< 50 / 100`):**
  1. Identity drift into a different person's face during 360° rotation
  2. Residual cursive lettering (`Creativity doesn't sleep`) from original white tee bleeding onto swapped top
  3. Front cardigan buttons duplicated/bleeding onto the plain knit back
  4. Incomplete/stalled 360° rotation or deformed/mutated limbs
- **Max 3 Attempts:** On fail, fix only the failing defect(s). If the exact same defect fails 2 consecutive times, redesign the pipeline mechanism cleanly before Attempt 3.

## 7. Self-Updated Defect Log & Prevention Rules
> Every time a watermark artifact, identity drift, white tee lettering bleed, stripe flicker/break, cardigan back button bleed, or lower-garment/shoe/body drift is fixed, IMMEDIATELY append `[Track / Phase] Defect -> Root Cause -> Prevention Rule` below.

- **[Phase 0 — H200 Bare Environment & Shared GPU]** Root Cause: `higgs@172.30.1.212` has no `conda`/`uv`/`nvcc`/`ffmpeg`/system EGL/OptiX (`libnvoptix.so.1` absent), and other projects (`hair-bench-v2`, `garment-tee-bench`) run concurrently. Prevention: Install all user-space tools (`micromamba`, `uv`, `cmake`, `ninja`, `ffmpeg`, `nodejs`, `bpy==5.2.6`, `xorg-*` X11 libs) strictly inside `/home/higgs/turntable-vton-bench`, redirect `HOME` in `.env`, use Cycles **CUDA** (never OptiX), and measure per-PID own VRAM via `vram_monitor_turntable.py` under `/tmp/gpu_turntable.lock`.
- **[Phase 0 — Input Asset Naming & Watermarks]** Root Cause: `user_fullbody.jpg` is WebP-encoded with a bottom-right 4-point star watermark; Garment 1 (navy/cream striped longsleeve) was staged under `tee_lettering_{front,back}.png`, and all 6 garment PNGs have 1–2 faint bottom-right star watermarks. Prevention: Canonicalize all preprocessed inputs under `assets/preprocessed/`, cleanly remove the user photo watermark with local background-matched inpainting, and exclude the bottom-right corner watermark region + small disconnected components from every `SAM 2.1` garment mask (assert 0 watermark pixels inside mask).
- **[Phase 0 — SAM 2.1 Interior Button & Collar Hole Punching]** Root Cause: On `cardigan_burgundy_front.png`, `SAM 2.1` excluded the 8 contrasting dark buttons and inner collar lining as small interior holes inside the garment mask. Prevention: Always fill interior holes of the single largest `RETR_EXTERNAL` garment contour (`cv2.drawContours(..., cv2.FILLED)`) before re-applying the bottom-right watermark exclusion guard so flat-lay buttons and inner collar fabric remain 100% intact.
- **[Track 2 / Env]** Defect: `opencv-python` fails with `libGL.so.1` missing; the newest `onnxruntime-gpu` needs CUDA 13 and silently runs DWPose on CPU. Root Cause: bare H200 without system GL, and unpinned wheels. Prevention: Use `opencv-python-headless` only, pin `onnxruntime-gpu==1.22.0` with cu128 torch, and assert `CUDAExecutionProvider` in `session.get_providers()`.
- **[Track 2 / VTON Composite]** Defect: A white sliver of the original tee sleeve stayed beside the new sleeve. Root Cause: Restoring original pixels through a per-pixel difference mask; white sleeve on a light backdrop falls below any threshold. Prevention: Take whole image rows from the VTON output for the garment band and original pixels only above and below it. Never decide "unchanged" per pixel inside the garment rows.
- **[Track 2 / LHM Pose]** Defect: Avatar looked down and leaned forward in profile. Root Cause: Multi-HMR reads perspective in the photo as neck, head and spine pitch. Prevention: Keep only the estimated arms and hands; zero the spine, neck, head and legs (`--pose upright`). Reuse Scenario A's body shape and pose for B-D so body proportions cannot drift.
- **[Track 2 / LHM Identity]** Defect: Raising LHM-1B from 40,000 to 80,000 Gaussians changed the face. Root Cause: The model was trained with 40,000 query points. Prevention: Keep the trained point count; do not trade identity for texture detail.
- **[Track 2 / License]** Defect: "Apache-2.0" stacks hid non-commercial parts. Root Cause: FASHN VTON pulls in `fashn-human-parser` (NVIDIA SegFormer licence); LHM vendors MPI `smplx` code and loads SMPL-X, FLAME, Multi-HMR, Sapiens and VGGHeads. Prevention: Audit the files opened at runtime, not the repository badge. This also affects Track 1, which uses the same FASHN stage.
- **[Track 2 / Remote Ops]** Defect: `pkill -f <pattern>` over SSH killed its own shell. Root Cause: The remote shell's command line contains the pattern. Prevention: Write patterns that cannot match themselves (`trac[k]2`), and run GPU jobs detached because the shared lock can block for minutes.
