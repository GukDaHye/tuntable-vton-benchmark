# turntable-vton-benchmark — Architecture, Rules & Defect Prevention Log

## 1. Mission & Role Separation
- **Goal:** Fairly benchmark 4 architectures on the H200 server (`higgs@172.30.1.212`, 141GB VRAM) starting from a single 2D full-body user photo (`assets/preprocessed/user_fullbody_clean.png`) across 4 sequential scenarios (Original + 3 standalone upper garments: Stripe Longsleeve, Charcoal Oversized Sweatshirt, Deep Burgundy Buttoned Knit Cardigan):
  - **Shared VTON Fairness Rule:** Track 1, Track 2, and Track 4 MUST all reuse the exact same Phase 0 `FASHN VTON v1.5` outputs staged at `assets/preprocessed/vton_shared/scenario_*_720x1280.png` (byte-for-byte identical SHA-256).
  - **Sequential GPU Execution Rule:** All GPU jobs across tracks MUST serialize via `/tmp/gpu_turntable.lock` (never occupy GPU in parallel across our tracks). For Track 1 (`Wan2.2-I2V-A14B`), check `nvidia-smi` free VRAM before launch and apply FP8 quantization or CPU offload if free VRAM < 75 GB (log exact mode in `metrics.json`).
  - **Track 1 (`track-1-2d-video`):** Shared `FASHN VTON v1.5` (Apache-2.0) → `Wan2.2-I2V-A14B` (Apache-2.0, 720×1280) 360° turntable video.
  - **Track 2 (`track-2-3dgs-lhm`):** Shared `FASHN VTON v1.5` → `LHM-1B` (Large Animatable Human Reconstruction Model) single-image 3DGS avatar → 360° camera orbit (`>= 36` frames) rendered to MP4 + frame sequence.
  - **Track 3 (`track-3-gnm-3d`):** `GNM Head + Body` (Apache-2.0) 1-time 3D avatar reconstruction from `user_fullbody_clean.png` (with consistent short bob hair, yellow pleated skirt, white socks, white sneakers) → Mode 2 (Front + Back `.png`) garment reconstruction + `NVIDIA Warp XPBD` (Apache-2.0) fabric-tuned drape → Blender Cycles (CUDA, ACES Filmic, soft shadows) 360° turntable (`>= 36` frames).
  - **Track 4 (`track-4-wan5b`):** Shared `FASHN VTON v1.5` → `Wan2.2-TI2V-5B` (Apache-2.0, vertical `704×1280`, `24fps`) 360° turntable video for direct speed/VRAM/quality head-to-head comparison against Track 1 (`A14B`).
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
- **[Track 1 — White Tee Streak & Ghost Sleeve in Backdrop]** Defect: a white streak beside the new sleeve, then a faint ghost tee in the Wan video. Root Cause: the white sleeve edge differs from the backdrop by only a few levels, so a single difference threshold missed it; FASHN also leaves the uncovered backdrop slightly too bright, and Wan amplifies it. Prevention: build the swap mask with hysteresis (weak 5 / strong 24), refill uncovered backdrop from a per-side fit of the real backdrop plus its own texture, and inspect the 0° input at 12x contrast before any video run.
- **[Track 1 — Stripe Breaks in 2D Swap & Back Hem]** Defect: broken stripes on the front of the striped top in 2D swap, plus a slit-like vertical stripe break at the lower back hem around 170–240° in Wan2.2. Root Cause: FASHN seed variance at 576×864 and single-image generative inference of unseen back stripes. Prevention: compare multiple FASHN seeds for patterned garments and disclose seed selection in `metrics.json`; back-image conditioning is required for deterministic back patterns.
- **[Track 1 — Non-Uniform Turn Speed & Loop Closure]** Defect: equal-time frame sampling gave wrong angle labels, and first-frame-only I2V drifted before closing 360°. Root Cause: Wan2.2 eases in/out of rotation and is unconstrained at the final frame. Prevention: pass the 0° image as both first and last frame (drop duplicate last frame from MP4) and select the 36 canonical frames by DWPose shoulder yaw angle (`max_abs_angle_error <= 2.82°`).
- **[Track 1 & Track 2 — `libGL.so.1` Missing & Hidden Non-Commercial Parser]** Defect: `opencv-python` crashed on bare H200 (`libGL.so.1` missing), and Apache-2.0 `fashn-vton-1.5` pulled in `fashn-human-parser` (NVIDIA SegFormer non-commercial license). Prevention: replace `opencv-python` with `opencv-python-headless`, pin `onnxruntime-gpu==1.22.0` (or verify `CUDAExecutionProvider`), stub `fashn-human-parser` when `segmentation_free=True` with flat-lay garments, and vendor label constants to remove the dependency completely for commercial production.
- **[Track 2 — VTON Sleeve Composite Sliver]** Defect: a white sliver of the original tee sleeve stayed beside the new sleeve. Root Cause: restoring original pixels via a per-pixel diff mask failed where white sleeve met light backdrop. Prevention: take whole image rows from the VTON output for the garment band and original pixels only above and below it.
- **[Track 2 — LHM Pose & Identity Drift at 80K Gaussians]** Defect: Multi-HMR perspective read as neck/spine pitch leaning forward; raising LHM-1B from 40K to 80K Gaussians altered facial identity. Prevention: zero spine/neck/head/leg pitch (`--pose upright`), reuse Scenario A's body shape and pose across B–D, and keep LHM's trained 40,000 query points.
- **[Track 2 — Hidden Non-Commercial Priors in LHM-1B]** Defect: LHM repo's Apache-2.0 badge hid 8 non-commercial runtime priors/weights (`SMPL-X`, `FLAME`, `Multi-HMR`, `Sapiens-1B`, `VGGHeads`, `GFPGAN`, `ArcFace`, `FASHN Human Parser`). Prevention: audit every checkpoint file opened at runtime (not just repo LICENSE files) and separate Code License vs Model Weights/Prior License in `reports/license_audit.md`.
- **[Track 3 — Warp XPBD Armpit Clipping & Sweatshirt Shoulder/Cuff Strain]** Defect: armpit clipping up to 1.5% at 6.5° arm pose; drop-shoulder sweatshirt had smeared shoulder texture and cuff caught on thumb (2480% strain). Prevention: use 9° arm abduction with turned-in forearms, `pinch_pads` + surface `push_out` contact projection measured over 200k surface samples (`<= 0.003%` clipping), fill flat-lay outside-mask/armhole seams via `sample_filled`, and set sleeve length = arm length minus shoulder drop.
- **[Track 3 — Stripe Phase Alignment, Skin Bangs & ACES Colour Balance]** Defect: stripe tracking slipped at sleeve cap, painted photo bangs appeared behind 3D hair strands, and ACES exposure washed out dark garments. Prevention: anchor stripes to `hem + k × period` across front/back/sleeves, keep forehead skin synthetic beneath 3D hair strands, and calibrate per-garment albedo gain against measured photo colours under ACES 2.0.
- **[Track 4 — Incomplete Turn & Silently Ignored `last_image` on Wan2.2-TI2V-5B]** Defect: first-frame-only clips stopped at about 270° (121 frames) or earlier (81 frames), and passing `last_image` changed nothing. Root Cause: in diffusers 0.44 the TI2V-5B path (`expand_timesteps=True`) accepts `last_image` but never uses it and raises no error. Prevention: also clamp the last latent to the 0° image with token timestep 0 (`scripts/remote/track4/wan5b_stage.py`), take that latent from a 17-frame still, use 121 frames, and drop frames 113–120 (113–116 flash about 12 levels brighter, 117–120 are the held latent).
- **[Track 4 — Counterclockwise Turn]** Defect: Wan 5B turned counterclockwise in every measured trial, even when the prompt named the profile order. Root Cause: model bias; the word "clockwise" is not followed. Prevention: measure direction from nose − neck x at 90° (negative = clockwise, as in Track 1) and play the closed loop backwards; never assume direction from the prompt.
- **[Track 4 — Fake Rotation (Back Morphs or Dissolves into Front)]** Defect: with seed 0, C and D turned to the back and then the torso morphed into the front while only the head turned. Root Cause: the turn starts late with that seed, so the clamped last frame is reached by morphing. Prevention: reject clips above about 7°/frame, with more than two shoulder zero crossings, or with the nose near the neck line at 270°; then change seed or describe the model's real turn direction in the prompt.
- **[Track 4 — Third Leg Around 180°]** Defect: one B clip passed every rotation check but had three legs at the back view. Root Cause: shoulder-based checks do not see the legs. Prevention: always inspect a leg crop of all 36 frames (`scripts/remote/track4/zoom.py`) before accepting a clip.
