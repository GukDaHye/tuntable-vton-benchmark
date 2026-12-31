#!/usr/bin/env python3
"""Build 4-track cross-comparison sheets and upgraded Phase 2 WebP/MP4 turntable viewer package on H200."""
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
    "track_4": os.path.join(TB, "worktrees", "track_4", "outputs", "track_4"),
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
        "label_ko": "Track 1: 2D → Wan2.2-I2V-A14B",
        "stack": "Shared FASHN VTON v1.5 + Wan2.2-I2V-A14B (720×1280, 40 steps, bf16)",
        "resolution": "720×1280 (24fps)",
        "license_status": "CONDITIONAL",
        "license_badge": "조건부 상용 (FASHN Parser 제거 시 Clean)",
        "initial_sec": 1122.65,
        "warm_swap_sec": 1072.77,
        "warm_swap_per_garment": {"scenario_b_stripe": 1071.87, "scenario_c_sweatshirt": 1073.37, "scenario_d_cardigan": 1073.06},
        "peak_vram_gb": 95.04,
        "cum_3_sec": 4340.96,
        "cum_10_sec": 11850.35,
        "strengths": "4트랙 중 최고 첫인상 실사감(23/25), 루프 오차 최저(1.8~2.2), 단일 시드 안정성",
        "caveats": "벌당 17.9분·95GB VRAM(여유<75GB 시 FP8/오프로드 필요), B 후면 미세 슬릿, 뒷면 사진 미반영",
    },
    "track_2": {
        "total": 87,
        "verdict": "PASS",
        "veto": 0,
        "identity_hair": 22,
        "garment_detail": 20,
        "multi_swap_consistency": 23,
        "rotation_360": 22,
        "label_ko": "Track 2: 2D → LHM-1B 3DGS",
        "stack": "Shared FASHN VTON v1.5 + LHM-1B (40K Gaussians) + gsplat (720×1280)",
        "resolution": "720×1280 (24fps)",
        "license_status": "NON_COMMERCIAL",
        "license_badge": "현 상태 상용 불가 (SMPL-X·Sapiens·Multi-HMR 등 NC 8종)",
        "initial_sec": 50.07,
        "warm_swap_sec": 15.92,
        "warm_swap_per_garment": {"scenario_b_stripe": 27.60, "scenario_c_sweatshirt": 10.08, "scenario_d_cardigan": 10.08},
        "peak_vram_gb": 20.99,
        "cum_3_sec": 97.84,
        "cum_10_sec": 209.29,
        "strengths": "최고 교체 속도(평균 15.9s·반복 10.4s, 10벌 3.5분), 21GB VRAM, 2.72MB PLY, 높은 정면 실사감",
        "caveats": "SMPL-X/Sapiens 등 8개 NC 컴포넌트, 40K Gaussian 흐림(원본 글자·치마 뒷주름 손실·밑단 번짐)",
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
        "stack": "GNM Head/Body + Mode 2 + NVIDIA Warp XPBD + Cycles CUDA (720×1280)",
        "resolution": "720×1280 (24fps)",
        "license_status": "COMMERCIAL_OK",
        "license_badge": "100% 상용 Clean (Apache-2.0, NC 0건)",
        "initial_sec": 169.54,
        "warm_swap_sec": 247.38,
        "warm_swap_per_garment": {"scenario_b_stripe": 305.86, "scenario_c_sweatshirt": 223.44, "scenario_d_cardigan": 212.83},
        "peak_vram_gb": 4.48,
        "cum_3_sec": 911.67,
        "cum_10_sec": 2643.31,
        "strengths": "최고 총점(92/100)·앞/뒤 실측 정확도(3D 단추 8개·스트라이프 정합)·100% 인물/하의 고정·4.48GB VRAM·상용 Clean",
        "caveats": "얼굴/헤어 3D CG 격차(19/25), 서버 Cycles 렌더 비중(184s/벌 — 웹 R3F 전환 시 ~61s)",
    },
    "track_4": {
        "total": 81,
        "verdict": "PASS",
        "veto": 0,
        "identity_hair": 20,
        "garment_detail": 20,
        "multi_swap_consistency": 20,
        "rotation_360": 21,
        "label_ko": "Track 4: 2D → Wan2.2-TI2V-5B (경량)",
        "stack": "Shared FASHN VTON v1.5 + Wan2.2-TI2V-5B (704×1280, 24fps, 50 steps, bf16)",
        "resolution": "704×1280 (24fps)",
        "license_status": "CONDITIONAL",
        "license_badge": "조건부 상용 (FASHN Parser 제거 시 Clean)",
        "initial_sec": 146.55,
        "warm_swap_sec": 141.54,
        "warm_swap_per_garment": {"scenario_b_stripe": 142.00, "scenario_c_sweatshirt": 141.21, "scenario_d_cardigan": 141.40},
        "peak_vram_gb": 54.27,
        "cum_3_sec": 571.17,
        "cum_10_sec": 1561.95,
        "strengths": "Track 1(A14B) 대비 7.6배 고속(141.5s vs 1072.8s), VRAM 42.9% 절감(54.3GB vs 95.0GB), Apache-2.0",
        "caveats": "A14B 대비 -9점: 3/4 측면 얼굴 변화, B 어깨 줄무늬 불규칙·C 소매 팽창, 루프 점프(MAE 2.7~6.3), 시드/역회전 민감",
    },
}


def header_tile(img: Image.Image, text: str, bg=(22, 25, 31), h: int = 34) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + h), bg)
    out.paste(img, (0, h))
    dr = ImageDraw.Draw(out)
    dr.text((10, 9), text, fill=(242, 245, 250))
    return out


def build_front_back_cross_sheet():
    tw, th = 270, 480
    pair_w = tw * 2 + 4
    track_titles = [
        ("track_1", "Track 1 (Wan2.2-I2V-A14B 720x1280) | Neon 90/100 | Warm 1072.8s | 95.0 GB VRAM"),
        ("track_2", "Track 2 (LHM-1B 3DGS 720x1280) | Neon 87/100 | Warm 15.9s (10.4s rep) | 21.0 GB | NC Priors"),
        ("track_3", "Track 3 (GNM+Warp+Cycles 720x1280) | Neon 92/100 | Warm 247.4s | 4.5 GB VRAM | Commercial OK"),
        ("track_4", "Track 4 (Wan2.2-TI2V-5B 704x1280 24fps) | Neon 81/100 | Warm 141.5s (7.6x faster) | 54.3 GB (-43%)"),
    ]
    bar_h = 40
    row_h = th + 34 + bar_h
    total_w = pair_w * 4 + 12 * 3
    sheet = Image.new("RGB", (total_w, row_h * 4 + 48), (15, 17, 21))
    dr = ImageDraw.Draw(sheet)
    dr.text((16, 14), "Cross-Track (4 Tracks) 4-Scenario Front (0 deg) & Back (180 deg) Consistency Comparison", fill=(255, 255, 255))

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


def build_6angle_cross_sheet(scenario_pair, track_list, filename, main_title):
    tw, th = 250, 444
    angles = [0, 60, 120, 180, 240, 300]
    bar_h = 34
    row_h = th + 34 + bar_h
    total_w = tw * 6
    total_rows = len(scenario_pair) * len(track_list)
    total_h = 48 + row_h * total_rows
    sheet = Image.new("RGB", (total_w, total_h), (15, 17, 21))
    dr = ImageDraw.Draw(sheet)
    dr.text((16, 14), main_title, fill=(255, 255, 255))

    row_idx = 0
    for sid, slabel in scenario_pair:
        for tid, tshort in track_list:
            y0 = 48 + row_idx * row_h
            dr.rectangle([0, y0, total_w, y0 + bar_h], fill=(32, 37, 48))
            dr.text((14, y0 + 9), f"{slabel}  --  {tshort}", fill=(220, 238, 255))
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
    for tid in ("track_1", "track_2", "track_3", "track_4"):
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

            dst_vdir = os.path.join(OUT_VIEWER, "videos", tid)
            os.makedirs(dst_vdir, exist_ok=True)
            src_mp4 = os.path.join(TRACK_DIRS[tid], "videos", f"{sid}.mp4")
            dst_mp4 = os.path.join(dst_vdir, f"{sid}.mp4")
            shutil.copy2(src_mp4, dst_mp4)

    data = {
        "frame_count": 36,
        "scenarios": [
            {"id": sid, "label_en": len_, "label_ko": lko}
            for sid, len_, lko in SCENARIOS
        ],
        "tracks": NEON_SCORES,
    }
    with open(os.path.join(OUT_VIEWER, "data.json"), "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[viewer] Packaged {total_webp} WebP frames ({total_bytes / (1024*1024):.2f} MB) + 16 MP4s -> {OUT_VIEWER}")


def main():
    os.makedirs(OUT_REPORTS, exist_ok=True)
    for tid in ("track_1", "track_2", "track_3", "track_4"):
        src_fb = os.path.join(TRACK_DIRS[tid], "sheets", f"{tid}_4scenario_front_back.png")
        shutil.copy2(src_fb, os.path.join(OUT_REPORTS, f"{tid}_4scenario_front_back.png"))
        for sid, _, _ in SCENARIOS:
            src_st = os.path.join(TRACK_DIRS[tid], "strips", f"{sid}_6angles.png")
            shutil.copy2(src_st, os.path.join(OUT_REPORTS, f"{tid}_{sid}_6angles.png"))

    all_4 = [
        ("track_1", "Track 1 (Wan2.2-I2V-A14B, 90/100, 1073s)"),
        ("track_2", "Track 2 (LHM-1B 3DGS, 87/100, 15.9s)"),
        ("track_3", "Track 3 (GNM+Warp+Cycles, 92/100, 247s)"),
        ("track_4", "Track 4 (Wan2.2-TI2V-5B, 81/100, 142s)"),
    ]
    a14b_vs_5b = [
        ("track_1", "Track 1: Wan2.2-I2V-A14B (720x1280, 90/100, 1072.8s, 95.0 GB)"),
        ("track_4", "Track 4: Wan2.2-TI2V-5B (704x1280 24fps, 81/100, 141.5s, 54.3 GB)"),
    ]

    build_front_back_cross_sheet()
    build_6angle_cross_sheet(
        [("scenario_b_stripe", "Scenario B: Stripe Longsleeve"), ("scenario_d_cardigan", "Scenario D: Burgundy Cardigan")],
        all_4,
        "cross_track_6angle_stripe_cardigan.png",
        "4-Track 6-Angle Comparison: Stripe Longsleeve (B) & Burgundy Cardigan (D)",
    )
    build_6angle_cross_sheet(
        [("scenario_a_original", "Scenario A: Original White Tee"), ("scenario_c_sweatshirt", "Scenario C: Charcoal Sweatshirt")],
        all_4,
        "cross_track_6angle_orig_sweatshirt.png",
        "4-Track 6-Angle Comparison: Original (A) & Charcoal Oversized Sweatshirt (C)",
    )
    build_6angle_cross_sheet(
        [
            ("scenario_a_original", "A. Original"),
            ("scenario_b_stripe", "B. Stripe Longsleeve"),
            ("scenario_c_sweatshirt", "C. Charcoal Sweatshirt"),
            ("scenario_d_cardigan", "D. Burgundy Cardigan"),
        ],
        a14b_vs_5b,
        "head_to_head_a14b_vs_5b.png",
        "Head-to-Head 6-Angle Comparison: Track 1 (Wan2.2-I2V-A14B) vs Track 4 (Wan2.2-TI2V-5B)",
    )
    build_viewer_assets()


if __name__ == "__main__":
    main()
