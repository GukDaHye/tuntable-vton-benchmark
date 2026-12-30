# Turntable VTON Benchmark — Independent Evaluation Rubric (Neon Only)

> **Role Rule:** ONLY Neon (Orchestrator & Verifier) assigns scores and Pass/Fail judgments. Builders (Claude Code) NEVER self-grade.

## 1. Quantitative Telemetry (Recorded in Table, 0 Visual Points)
Every track MUST emit `metrics.json` containing:
- **Initial Setup / Avatar Creation Time (`initial_avatar_sec`):** One-time preprocessing / avatar build cost per user (for Track 1 & 2, model load + user prep; for Track 3, 1-time GNM Head + Body + base outfit build).
- **Warm Swap Latency (`warm_swap_sec`):** Additional wall-clock seconds to swap 1 new upper garment and produce its 360° turntable output (recorded separately for Garment 1, 2, 3 and averaged).
- **Cumulative Multi-Swap Projections:**
  - `3-garment cumulative = initial_avatar_sec + 3 × warm_swap_sec` (actual measured total for A→B→C→D also logged)
  - `10-garment cumulative = initial_avatar_sec + 10 × warm_swap_sec`
- **VRAM Telemetry:** `peak_vram_own_gb`, `peak_vram_gpu_gb`, `residual_vram_own_mib` (MUST be `0`), `foreign_active`.
- **Output Geometry / Video Specs:** resolution (`720×1280`), frame count (`>= 36`), video duration & fps, file sizes.
- **License Audit Manifest:** separated **Code License** vs **Model Weights / Body Prior License** for every runtime component.

## 2. Visual Quality Rubric (100 Points Total — Independent Neon Grading)
Neon inspects BOTH:
- **6-Angle Strips (`0° · 60° · 120° · 180° · 240° · 300°`)** for all 4 scenarios (`A, B, C, D`)
- **4-Scenario Front (0°) & Back (180°) Consistency Comparison Sheet**

| Criterion | Max Points | Evaluation Details |
|---|---:|---|
| **① 인물·헤어 실사감 & 회전 일관성** | **25** | Face identity matches `user_fullbody_clean.png` across all 360° angles; see-through short brown bob hair stays natural and consistent; skin tone and body proportions stay natural without morphing into another person. |
| **② 의상 3종 디테일 & 앞/뒤 충실도** | **25** | Zero residual white-tee cursive lettering (`Creativity doesn't sleep`); natural short-to-long sleeve conversion; Garment 1 navy/cream horizontal stripes continuous & flicker-free around torso/sleeves; Garment 2 charcoal oversized drop-shoulder drape & ribs; Garment 3 deep burgundy front 8 buttons crisp AND back 100% plain knit with zero button bleed. |
| **③ 다중 착장 일관성 (A → B → C → D)** | **25** | Across Original → Stripe → Charcoal Sweatshirt → Burgundy Cardigan, face, hair, pastel yellow pleated skirt, white crew socks, white sneakers, height, and pose stay strictly consistent. |
| **④ 360° 회전 완성도 & 아티팩트 부재** | **25** | Full smooth 360° revolution returning cleanly to 0°; zero limb distortion/twist, zero ghosting/double limbs, zero background tearing, zero watermark remnants. |
| **Total** | **100** | Pass threshold: `>= 65 / 100` with **ZERO Visual Veto triggers**. |

## 3. Instant Disqualification (Visual Veto `< 50` Points)
Triggering ANY of the following immediately caps score `< 50` (`FAIL`) and triggers pinpoint fix/retry (max 3 attempts; redesign after 2 consecutive identical failures):
1. **Identity Swap:** Face visibly morphs into a different person during rotation or across garment swaps.
2. **Lettering Contamination:** Cursive lettering from the original white tee bleeds through or ghosts onto any swapped garment.
3. **Cardigan Back Button Bleed:** Front buttons of the burgundy cardigan are duplicated, mirrored, or hallucinated onto the back (`180°` view).
4. **Broken 360° / Anatomical Failure:** Rotation stalls before completing 360° (e.g., oscillates or freezes), or arms/legs deform grotesquely.
