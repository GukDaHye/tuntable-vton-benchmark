# 360° Turntable Virtual Try-On Benchmark (`turntable-vton-benchmark`)

동일한 **사용자 전신 2D 사진 1장**을 기준으로 ① 사용자가 입은 모습을 **360° 한 바퀴 돌리며 구경하는 품질**과, ② 같은 사용자에게 **단독 상의 3벌(스트라이프 긴팔 · 차콜 오버핏 맨투맨 · 딥 버건디 버튼 니트 가디건)**을 연속으로 갈아입힐 때의 **속도 · 인물 일관성 · 의상 앞/뒤 정확도 · 상용 라이선스**를 **4가지 아키텍처 트랙(2D→고화질 영상 `A14B` vs 3DGS `LHM-1B` vs `GNM 3D` vs 2D→경량 영상 `TI2V-5B`)**으로 NVIDIA H200 NVL (141 GB)에서 공정 비교한 End-to-End 벤치마크 저장소입니다.

> - 상세 최종 비교 리포트 (4트랙 + `A14B vs 5B` 대조표 포함): [`reports/final_turntable_comparison.md`](reports/final_turntable_comparison.md)
> - 상용 라이선스 전수 감사 (코드 vs 가중치/바디 프라이어 분리): [`reports/license_audit.md`](reports/license_audit.md)
> - 4트랙 인터랙티브 360° 웹 드래그 스크럽 뷰어: [`deliverables/turntable_viewer/index.html`](deliverables/turntable_viewer/index.html)
> - 누적 시행착오 및 재발 방지 규칙: [`CLAUDE.md`](CLAUDE.md)

---

## 1. 한눈에 보는 4트랙 비교 결과

![Cross-Track 4-Track Front & Back Comparison](reports/sheets/cross_track_front_back_comparison.png)

### 1.1 Neon 독립 시각 채점 · 속도 · VRAM · 라이선스 총괄표

| 평가 항목 | **Track 1**<br>(`Wan2.2-I2V-A14B`, 720×1280) | **Track 2**<br>(`LHM-1B 3DGS`, 720×1280) | **Track 3**<br>(`GNM 3D + Warp + Cycles`, 720×1280) | **Track 4**<br>(`Wan2.2-TI2V-5B`, 704×1280·24fps) |
|---|---:|---:|---:|---:|
| **공용 Phase 0 VTON 입력 SHA-256** | **일치 (4/4)** | **일치 (4/4)** | N/A *(원본+Mode 2 앞/뒤)* | **일치 (4/4)** |
| **Neon 독립 시각 총점 (100점)** | **90 / 100 (PASS · 2위)** | **87 / 100 (PASS · 3위)** | **92 / 100 (PASS · 1위)** | **81 / 100 (PASS · 4위)** |
| ① 인물·헤어 실사감 & 회전 (25) | **23 / 25** *(1위)* | 22 / 25 | 19 / 25 *(CG 격차)* | 20 / 25 *(3/4측면 코·입·시선 변화)* |
| ② 의상 3종 디테일 & 앞/뒤 (25) | 22 / 25 *(앞면 추론·B 슬릿)* | 20 / 25 *(40K 흐림·번짐)* | **24 / 25** *(Mode 2 실측·3D 단추 8개)* | 20 / 25 *(B 어깨 줄무늬·C 소매 팽창)* |
| ③ 다중 착장 일관성 A→D (25) | 22 / 25 | 23 / 25 | **25 / 25** *(100% 결정론적 고정)* | 20 / 25 *(후면 발 스탠스 편차)* |
| ④ 360° 완성도 & 아티팩트 (25) | 23 / 25 *(루프 오차 1.8~2.2)* | 22 / 25 | **24 / 25** *(뚫림 ≤0.003%)* | 21 / 25 *(루프 MAE 2.7~6.3)* |
| **Visual Veto (즉시 불합격 사유)** | **0건** | **0건** | **0건** | **0건** |
| **최초 1회 준비 / 아바타** | `1,122.7 s` *(18.7분)* | **`50.1 s`** *(0.8분)* | `169.5 s` *(2.8분)* | `146.6 s` *(2.4분)* |
| **옷 1벌 추가 교체 (Warm 평균)** | `1,072.8 s` *(17.9분)* | **`15.9 s`** *(반복 `10.4s`)* | `247.4 s` *(웹R3F ~61s)* | **`141.5 s`** *(2.4분 · T1 대비 7.6×)* |
| **피크 자체 VRAM (own)** | `95.04 GB` | `20.99 GB` | **`4.48 GB`** | `54.27 GB` *(alloc `43.8 GB` · -42.9%)* |
| **3벌 / 10벌 갈아입기 누적 예상** | `72.4분` / `197.5분` | **`1.6분` / `3.5분`** | `15.2분` / `44.1분` | `9.5분` / `26.0분` |
| **상용 라이선스 상태** | **조건부 가능** *(Parser 분리 시 Clean)* | **상용 불가** *(NC 8종)* | **100% 상용 Clean** *(NC 0건)* | **조건부 가능** *(Parser 분리 시 Clean)* |

### 1.2 Track 1 (`Wan2.2-I2V-A14B`) vs Track 4 (`Wan2.2-TI2V-5B`) 직접 대조

![Head-to-Head Track 1 A14B vs Track 4 5B](reports/sheets/head_to_head_a14b_vs_5b.png)

| 항목 | Track 1 (`A14B`) | Track 4 (`TI2V-5B`) | 변화 / 핵심 차이 |
|---|---:|---:|---|
| **Warm Swap 평균 / 10벌 누적** | `1,072.8 s` / `197.5분` | **`141.5 s` / `26.0분`** | **7.58배 고속 (`-86.8%` 시간 단축)** |
| **피크 자체 VRAM** | `95.04 GB` *(여유 <75GB 시 FP8/오프로드)* | **`54.27 GB`** *(alloc `43.8 GB`)* | **`-40.77 GB` (`-42.9%` 절감)** |
| **시각 점수 / 얼굴·의상·루프** | **90 / 100** · seed 0 단발 4/4 성공 · MAE `1.8~2.2` | **81 / 100** (`-9점`) · 3/4 얼굴 변화·C 소매 팽창·seed 2 선별 · MAE `2.7~6.3` | 속도·VRAM 이득이 크나 단발 성공률과 3/4·측면 품질에서 A14B가 뚜렷이 우위 |

<details>
<summary>4트랙 6각도 상세 비교 시트 펼치기 (스트라이프·가디건 & 원본·맨투맨)</summary>

![Cross-Track 6-Angle Stripe & Cardigan](reports/sheets/cross_track_6angle_stripe_cardigan.png)
![Cross-Track 6-Angle Original & Sweatshirt](reports/sheets/cross_track_6angle_orig_sweatshirt.png)

</details>

---

## 2. 왜 이런 결과가 나왔는가? (4트랙 원인 분석)

1. **Track 1 (`Wan2.2-I2V-A14B`, `90/100`) — "가장 사진 같지만, 17.9분·95GB의 연산 장벽":**
   - 2개 14B MoE Expert(`bfloat16`, 40-step)와 공식 `last_image` 0° 루프 고정 덕분에 seed 0 단발로 4벌 모두 안정적인 360° 회전(`MAE 1.8~2.2`)과 4트랙 중 최고 첫인상 실사감(`23/25`)을 냈습니다. 단, 옷 교체마다 81프레임 전체를 재생성하므로 10벌 누적 3.3시간이 소요되고, 뒷면 `.png`를 보지 않으므로 B 후면 하단에 미세 슬릿이 생겼습니다.
2. **Track 2 (`LHM-1B 3DGS`, `87/100`) — "10~16초의 압도적 속도 vs 40K 해상도 한계 & 비상업 8종":**
   - 피드포워드 3DGS + `gsplat`으로 단독 GPU 기준 평균 **`15.9초`(반복 `10.4초`)** 만에 360° 아바타를 뽑고 A의 체형/포즈를 고정해 일관성(`23/25`)도 높았지만, 40K 가우시안 한계로 원본 글자·치마 뒷주름이 뭉개지고 옆면 밑단이 번졌습니다. 결정적으로 런타임 감사에서 `SMPL-X`, `FLAME`, `Multi-HMR`, `Sapiens-1B`, `VGGHeads`, `GFPGAN`, `ArcFace` 등 **8종 비상업 프라이어**가 필수 로드되어 현 상태 상용 배포가 불가합니다.
3. **Track 3 (`GNM 3D + Mode 2 + Warp XPBD + Cycles`, `92/100`) — "의상 정확도·일관성·VRAM·상용성 1위, 유일한 과제는 얼굴/헤어 CG 격차":**
   - 아바타·헤어·스커트·신발을 1회 고정하고 상의만 앞+뒤 2장(Mode 2)으로 물리 드레이프해 **가디건 3D 단추 8개 vs 무지 뒷면**, **스트라이프 옆선 `ΔE2000 0.241`**, **뚫림 `≤0.003%`**, **`4.48 GB` VRAM**, **비상업 0건**으로 1위를 차지했습니다. 단, 3D 얼굴/헤어의 CG 격차(`19/25`)와 서버 Cycles 비중(`184s/벌`, 웹 R3F 전환 시 `~61s`)이 남습니다.
4. **Track 4 (`Wan2.2-TI2V-5B`, `81/100`) — "7.6배 고속·VRAM 43% 절감, 그러나 360° 제어 난이도 상승":**
   - 5B 고압축 VAE(`704×1280` · 24fps)로 `A14B` 대비 **7.58배 빠르고(`141.5s`) VRAM을 42.9% 절감(`54.3 GB`)**했습니다. 그러나 `diffusers`가 5B에서 `last_image`를 무음 무시하는 버그를 우회해 마지막 레이턴트를 수동 고정하고 8프레임 밝기 플래시를 절단한 뒤 역회전(CCW→CW)해야 했으며, seed 0에서 C/D 모핑·한 시도에서 세 다리 결함이 나와 seed 2를 선별해야 했습니다. 3/4 측면 얼굴 변화, 어깨 줄무늬 불규칙, 맨투맨 소매 팽창, 루프 점프(`MAE 2.7~6.3`) 때문에 A14B 대비 `-9점`이 기록되었습니다.

---

## 3. 왜 이렇게 구성했는가? (공정성·격리·감사 설계 배경)

- **공용 `FASHN VTON v1.5` 입력 통일:** Track 1·2·4가 서로 다른 2D 착장 결과를 쓰면 360° 생성기 성능과 2D VTON 편차가 섞이므로, Phase 0에서 검증한 4장(`assets/preprocessed/vton_shared/`, SHA-256 매니페스트)을 3개 트랙이 바이트 단위로 동일하게 재사용하도록 강제했습니다.
- **공유 H200 순차 락(`/tmp/gpu_turntable.lock`) & 75 GB VRAM 가드:** 타 프로젝트 공존 환경에서 `sudo`/`apt`/dotfiles 변경 없이 `/home/higgs/turntable-vton-bench` 단일 폴더에 격리하고, 본 프로젝트 내부 트랙 간 병렬 GPU 점유를 금지했습니다. Track 1(`A14B`)은 여유 VRAM 75 GB 미만 시 FP8/오프로드 전환 규칙을 명시했습니다(실행 시 130+ GB 여유로 순정 `bf16` 완주).
- **역할 분리 & 런타임 파일 감사:** Neon(계약·독립 시각 채점·라이선스 감사) vs Claude Code(4개 전용 Git worktree 구현)로 셀프 합격을 원천 차단하고, 저장소 라이선스 배지가 아닌 **실제 열린 체크포인트 파일 단위**로 `fashn-human-parser`·`SMPL-X`·`Sapiens-1B` 등의 비상업 의존성을 적발했습니다.
- **오프라인 4트랙 360° 드래그 스크럽 뷰어:** 576장 경량 WebP + 16개 MP4로 구성된 단일 HTML 뷰어에 **`A14B vs 5B` 2분할 비교**와 **`4트랙 동시 비교`** 모드를 넣고 Headless Chromium으로 실제 마우스 드래그(`0° → 180°`)와 0-오류를 검증했습니다.

---

## 4. 웹 360° 드래그 스크럽 뷰어 실행 방법

```bash
cd deliverables/turntable_viewer
python3 -m http.server 8000
# 브라우저에서 http://localhost:8000 접속
```

![Headless Chromium 4-Track Compare Mode Verification](outputs/phase2_viewer_verify/viewer_compare_4tracks_stripe_180deg.png)

---

## 5. 저장소 및 브랜치 구성

- **`main`:** `README.md`, `CLAUDE.md`, `specs/`, `assets/preprocessed/vton_shared/`, `scripts/`, `reports/` (4트랙 리포트·라이선스 감사·통합 시트), `deliverables/turntable_viewer/` (WebP 576장 + MP4 16종), `outputs/track_{1,2,3,4}/{metrics.json,videos/}`
- **트랙별 구현 브랜치:**
  - `track-1-2d-video`: `FASHN VTON v1.5` + `Wan2.2-I2V-A14B` (`720×1280`)
  - `track-2-3dgs-lhm`: 공용 VTON + `LHM-1B` + `gsplat 1.4.0` (`720×1280`)
  - `track-3-gnm-3d`: `GNM Head/Body` + Mode 2 + `NVIDIA Warp XPBD` + Cycles CUDA (`720×1280`)
  - `track-4-wan5b`: 공용 VTON + `Wan2.2-TI2V-5B` (`704×1280` · `24fps`, `LoopPipeline` + DWPose 각도 보정)
