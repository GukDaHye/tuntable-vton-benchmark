#!/usr/bin/env python3
"""Build cross-track integrated comparison sheets and Phase 2 WebP/MP4 turntable viewer package on H200."""
import json
import os
import shutil
from PIL import Image, ImageDraw

TB = "/home/higgs/turntable-vton-bench"
OUT_REPORTS = os.path.join(TB, "outputs", "phase3_reports", "sheets")
OUT_VIEWER = os.path.join(TB, "deliverables", "turntable_viewer")

TRACK_DIRS = {
    "track_1": os.path.join(TB, "worktrees", "track_1", "outputs", "track_1"),
    "track_2": os.path.join(TB, "worktrees", "track_2", "outputs", "track_2"),
    "track_3": os.path.join(TB, "worktrees", "track_3", "outputs", "track_3"),
}

SCENARIOS = [
    ("scenario_a_original", "A. Original (White Tee)", "원본 (화이트 티)"),
    ("scenario_b_stripe", "B. Stripe Longsleeve", "스트라이프 긴팔"),
    ("scenario_c_sweatshirt", "C. Charcoal Sweatshirt", "차콜 맨투맨"),
    ("scenario_d_cardigan", "D. Burgundy Cardigan", "버건디 가디건"),
]

NEON_SCORES = {
    "track_1": {
        "total": 90,
        "verdict": "PASS",
        "veto": 0,
        "identity_hair": 23,
        "garment_detail": 22,
        "multi_swap_consistency": 22,
        "rotation_360": 23,
        "label_ko": "Track 1: 2D VTON → Wan2.2 영상",
        "stack": "FASHN VTON v1.5 + Wan2.2-I2V-A14B (40 steps, bf16)",
        "license_status": "CONDITIONAL",
        "license_badge": "조건부 상용 (FASHN Parser 제거 시 Clean)",
        "initial_sec": 1122.65,
        "warm_swap_sec": 1072.77,
        "warm_swap_per_garment": {"scenario_b_stripe": 1071.87, "scenario_c_sweatshirt": 1073.37, "scenario_d_cardigan": 1073.06},
        "peak_vram_gb": 95.04,
        "cum_3_sec": 4340.96,
        "cum_10_sec": 11850.35,
        "strengths": "최고 첫인상 인물/헤어 실사감(23/25), 뒷면 치마 주름·가디건 무지 뒷면 자연스러움",
        "caveats": "벌당 17.9분·95GB VRAM, 스트라이프 후면 하단 미세 슬릿, 뒷면 사진 미반영(추론)",
    },
    "track_2": {
        "total": 87,
        "verdict": "PASS",
        "veto": 0,
        "identity_hair": 22,
        "garment_detail": 20,
        "multi_swap_consistency": 23,
        "rotation_360": 22,
        "label_ko": "Track 2: 2D VTON → LHM-1B 3DGS",
        "stack": "FASHN VTON v1.5 + LHM-1B (40K Gaussians) + gsplat",
        "license_status": "NON_COMMERCIAL",
        "license_badge": "현 상태 상용 불가 (SMPL-X·Sapiens·Multi-HMR 등 NC)",
        "initial_sec": 49.94,
        "warm_swap_sec": 23.97,
        "warm_swap_per_garment": {"scenario_b_stripe": 36.29, "scenario_c_sweatshirt": 17.65, "scenario_d_cardigan": 17.97},
        "peak_vram_gb": 21.02,
        "cum_3_sec": 121.85,
        "cum_10_sec": 289.64,
        "strengths": "최고 교체 속도(17.7~24초/벌, 10벌 4.8분), 21GB VRAM, 2.72MB PLY, 높은 정면 실사감",
        "caveats": "SMPL-X/Sapiens 등 8개 NC 컴포넌트, 40K Gaussian 흐림(원본 글자·치마 뒷주름 손실)",
    },
    "track_3": {
        "total": 92,
        "verdict": "PASS",
        "veto": 0,
        "identity_hair": 19,
        "garment_detail": 24,
        "multi_swap_consistency": 25,
        "rotation_360": 24,
        "label_ko": "Track 3: GNM 3D + Warp XPBD + Cycles",
        "stack": "GNM Head/Body + Mode 2 + NVIDIA Warp XPBD + Cycles CUDA",
        "license_status": "COMMERCIAL_OK",
        "license_badge": "100% 상용 Clean (Apache-2.0, NC 0건)",
        "initial_sec": 169.54,
        "warm_swap_sec": 247.38,
        "warm_swap_per_garment": {"scenario_b_stripe": 305.86, "scenario_c_sweatshirt": 223.44, "scenario_d_cardigan": 212.83},
        "peak_vram_gb": 4.48,
        "cum_3_sec": 911.67,
        "cum_10_sec": 2643.31,
        "strengths": "최고 총점(92/100)·앞/뒤 실측 정확도(3D 단추 8개·스트라이프 정합)·100% 인물/하의 고정·4.48GB VRAM·상용 Clean",
        "caveats": "얼굴/헤어 3D CG 격차(19/25), 서버 Cycles 렌더 비중(184s/벌 — 웹GL 전환 시 단축 가능)",
    },
}


def header_tile(img: Image.Image, text: str, bg=(22, 25, 31), h: int = 34) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + h), bg)
    out.paste(img, (0, h))
    dr = ImageDraw.Draw(out)
    dr.text((10, 9), text, fill=(242, 245, 250))
    return out


def build_front_back_cross_sheet():
    """Rows = Track 1 (F/B), Track 2 (F/B), Track 3 (F/B); Cols = Scenarios A, B, C, D (each showing Front|Back pair)."""
    tw, th = 270, 480
    pair_w = tw * 2 + 4
    rows = []
    track_titles = [
        ("track_1", "Track 1 (2D->Wan2.2 14B) | Neon 90/100 | Warm 1072.8s | 95.0 GB VRAM"),
        ("track_2", "Track 2 (2D->LHM-1B 3DGS) | Neon 87/100 | Warm 24.0s | 21.0 GB VRAM | NC Priors"),
        ("track_3", "Track 3 (GNM+Warp+Cycles) | Neon 92/100 | Warm 247.4s | 4.5 GB VRAM | Commercial OK"),
    ]
    bar_h = 40
    row_h = th + 34 + bar_h
    total_w = pair_w * 4 + 12 * 3
    sheet = Image.new("RGB", (total_w, row_h * 3 + 48), (15, 17, 21))
    dr = ImageDraw.Draw(sheet)
    dr.text((16, 14), "Cross-Track 4-Scenario Front (0 deg) & Back (180 deg) Consistency Comparison", fill=(255, 255, 255))

    for r_idx, (tid, tlabel) in enumerate(track_titles):
        y0 = 48 + r_idx * row_h
        dr.rectangle([0, y0, total_w, y0 + bar_h], fill=(32, 37, 48))
        dr.text((16, y0 + 12), tlabel, fill=(255, 232, 160))
        for c_idx, (sid, slabel, _) in enumerate(SCENARIOS):
            f0 = os.path.join(TRACK_DIRS[tid], "frames", sid, "frame_000.png")
            f18 = os.path.join(TRACK_DIRS[tid], "frames", sid, "frame_018.png")
            im0 = Image.open(f0).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            im18 = Image.open(f18).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            pair = Image.new("RGB", (pair_w, th), (40, 44, 52))
            pair.paste(im0, (0, 0))
            pair.paste(im18, (tw + 4, 0))
            tile = header_tile(pair, f"{slabel}  [0 deg | 180 deg]")
            sheet.paste(tile, (c_idx * (pair_w + 12), y0 + bar_h))

    out_path = os.path.join(OUT_REPORTS, "cross_track_front_back_comparison.png")
    sheet.save(out_path, "PNG")
    print(f"[sheets] Saved {out_path} ({sheet.size})")


def build_6angle_cross_sheet(scenario_pair, filename, main_title):
    tw, th = 260, 462
    angles = [0, 60, 120, 180, 240, 300]
    bar_h = 36
    row_h = th + 34 + bar_h
    total_w = tw * 6
    total_h = 48 + row_h * 6
    sheet = Image.new("RGB", (total_w, total_h), (15, 17, 21))
    dr = ImageDraw.Draw(sheet)
    dr.text((16, 14), main_title, fill=(255, 255, 255))

    row_idx = 0
    for sid, slabel in scenario_pair:
        for tid, tshort in [
            ("track_1", "Track 1 (Wan2.2 14B, 90/100)"),
            ("track_2", "Track 2 (LHM-1B 3DGS, 87/100)"),
            ("track_3", "Track 3 (GNM+Warp+Cycles, 92/100)"),
        ]:
            y0 = 48 + row_idx * row_h
            dr.rectangle([0, y0, total_w, y0 + bar_h], fill=(32, 37, 48))
            dr.text((14, y0 + 10), f"{slabel}  --  {tshort}", fill=(220, 238, 255))
            for a_idx, deg in enumerate(angles):
                f_idx = int(round((deg / 360.0) * 36)) % 36
                fp = os.path.join(TRACK_DIRS[tid], "frames", sid, f"frame_{f_idx:03d}.png")
                im = Image.open(fp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                tile = header_tile(im, f"{deg} deg")
                sheet.paste(tile, (a_idx * tw, y0 + bar_h))
            row_idx += 1

    out_path = os.path.join(OUT_REPORTS, filename)
    sheet.save(out_path, "PNG")
    print(f"[sheets] Saved {out_path} ({sheet.size})")


def build_viewer_assets():
    os.makedirs(OUT_VIEWER, exist_ok=True)
    total_webp = 0
    total_bytes = 0
    for tid in ("track_1", "track_2", "track_3"):
        for sid, _, _ in SCENARIOS:
            dst_fdir = os.path.join(OUT_VIEWER, "frames", tid, sid)
            os.makedirs(dst_fdir, exist_ok=True)
            src_fdir = os.path.join(TRACK_DIRS[tid], "frames", sid)
            for i in range(36):
                src = os.path.join(src_fdir, f"frame_{i:03d}.png")
                dst = os.path.join(dst_fdir, f"f_{i:02d}.webp")
                im = Image.open(src).convert("RGB")
                im.save(dst, "WEBP", quality=82, method=4)
                total_webp += 1
                total_bytes += os.path.getsize(dst)

            # Copy MP4 video too
            dst_vdir = os.path.join(OUT_VIEWER, "videos", tid)
            os.makedirs(dst_vdir, exist_ok=True)
            src_mp4 = os.path.join(TRACK_DIRS[tid], "videos", f"{sid}.mp4")
            dst_mp4 = os.path.join(dst_vdir, f"{sid}.mp4")
            shutil.copy2(src_mp4, dst_mp4)

    data = {
        "frame_count": 36,
        "width": 720,
        "height": 1280,
        "scenarios": [
            {"id": sid, "label_en": len_, "label_ko": lko}
            for sid, len_, lko in SCENARIOS
        ],
        "tracks": NEON_SCORES,
    }
    with open(os.path.join(OUT_VIEWER, "data.json"), "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[viewer] Packaged {total_webp} WebP frames ({total_bytes / (1024*1024):.2f} MB) + 12 MP4s -> {OUT_VIEWER}")


def main():
    os.makedirs(OUT_REPORTS, exist_ok=True)
    # Copy per-track sheets into reports/sheets/ for clean report linking
    for tid in ("track_1", "track_2", "track_3"):
        src_fb = os.path.join(TRACK_DIRS[tid], "sheets", f"{tid}_4scenario_front_back.png")
        shutil.copy2(src_fb, os.path.join(OUT_REPORTS, f"{tid}_4scenario_front_back.png"))
        for sid, _, _ in SCENARIOS:
            src_st = os.path.join(TRACK_DIRS[tid], "strips", f"{sid}_6angles.png")
            shutil.copy2(src_st, os.path.join(OUT_REPORTS, f"{tid}_{sid}_6angles.png"))

    build_front_back_cross_sheet()
    build_6angle_cross_sheet(
        [("scenario_b_stripe", "Scenario B: Stripe Longsleeve"), ("scenario_d_cardigan", "Scenario D: Burgundy Cardigan")],
        "cross_track_6angle_stripe_cardigan.png",
        "Cross-Track 6-Angle Comparison: Stripe Longsleeve (B) & Burgundy Cardigan (D)",
    )
    build_6angle_cross_sheet(
        [("scenario_a_original", "Scenario A: Original White Tee"), ("scenario_c_sweatshirt", "Scenario C: Charcoal Sweatshirt")],
        "cross_track_6angle_orig_sweatshirt.png",
        "Cross-Track 6-Angle Comparison: Original (A) & Charcoal Oversized Sweatshirt (C)",
    )
    build_viewer_assets()


if __name__ == "__main__":
    main()
