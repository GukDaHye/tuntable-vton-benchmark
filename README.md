# 360° Turntable Virtual Try-On Benchmark (`turntable-vton-benchmark`)

동일한 **사용자 전신 2D 사진 1장**을 기준으로 ① 사용자가 입은 모습을 **360° 한 바퀴 돌리며 구경하는 품질**과, ② 같은 사용자에게 **단독 상의 3벌(스트라이프 긴팔 · 차콜 오버핏 맨투맨 · 딥 버건디 버튼 니트 가디건)**을 연속으로 갈아입힐 때의 **속도 · 인물 일관성 · 의상 앞/뒤 정확도 · 상용 라이선스**를 3가지 아키텍처 트랙으로 NVIDIA H200 NVL (141 GB)에서 공정 비교한 End-to-End 벤치마크 저장소입니다.

> - 상세 최종 비교 리포트: [`reports/final_turntable_comparison.md`](reports/final_turntable_comparison.md)
> - 상용 라이선스 전수 감사(코드 vs 가중치/바디 프라이어 분리): [`reports/license_audit.md`](reports/license_audit.md)
> - 360° 인터랙티브 웹 드래그 스크럽 뷰어: [`deliverables/turntable_viewer/index.html`](deliverables/turntable_viewer/index.html)
> - 누적 시행착오 및 재발 방지 규칙: [`CLAUDE.md`](CLAUDE.md)

---

## 1. 한눈에 보는 3트랙 비교 결과

![Cross-Track Front & Back Comparison](reports/sheets/cross_track_front_back_comparison.png)

### 1.1 Neon 독립 시각 채점 & 상용 라이선스 비교

| 평가 항목 | **Track 1**<br>(`FASHN v1.5 → Wan2.2-I2V-A14B`) | **Track 2**<br>(`FASHN v1.5 → LHM-1B 3DGS`) | **Track 3**<br>(`GNM 3D → Warp XPBD → Cycles`) |
|---|---:|---:|---:|
| **Neon 독립 시각 총점 (100점)** | **90 / 100 (PASS)** | **87 / 100 (PASS)** | **92 / 100 (PASS · 1위)** |
| ① 인물·헤어 실사감 & 회전 일관성 (25) | **23 / 25** *(최고 실사감)* | 22 / 25 *(정면 우수·후면 흐림)* | 19 / 25 *(3D CG 얼굴/헤어 격차)* |
| ② 의상 3종 디테일 & 앞/뒤 충실도 (25) | 22 / 25 *(앞면 추론·B 후면 미세 슬릿)* | 20 / 25 *(40K 흐림·밑단 번짐)* | **24 / 25** *(Mode 2 앞+뒤 실측·3D 단추 8개)* |
| ③ 다중 착장 일관성 A→D (25) | 22 / 25 *(뒷면 주름/헤어 미세 변동)* | 23 / 25 *(정면 고정·후면 치마 주름 손실)* | **25 / 25** *(얼굴·헤어·하의·신발 100% 고정)* |
| ④ 360° 회전 완성도 & 아티팩트 부재 (25) | 23 / 25 *(루프 오차 1.8~2.2/255)* | 22 / 25 *(옆면 밑단 노란 번짐)* | **24 / 25** *(뚫림 ≤0.003%·옆선 ΔE2000 ≤0.84)* |
| **Visual Veto (즉시 불합격 사유)** | **0건** *(글자 잔상 0 · 가디건 뒷단추 0)* | **0건** *(글자 잔상 0 · 가디건 뒷단추 0)* | **0건** *(글자 잔상 0 · 가디건 뒷단추 0)* |
| **의상 뒷면 `.png` 실측 반영** | 미반영 *(프롬프트 추론)* | 미반영 *(단일 사진 3DGS 추론)* | **반영 (Mode 2 앞+뒤 2장)** |
| **상용 라이선스 상태** | **조건부 가능** *(Parser 상수 분리 시 Clean)* | **현 상태 상용 불가** *(NC 8종 로드)* | **100% 상용 Clean** *(비상업 0건)* |

### 1.2 속도 · VRAM · 다중 갈아입기(3벌 / 10벌) 누적 비용 비교 (H200 NVL 실측)

| 지표 | **Track 1**<br>(`FASHN + Wan2.2-14B`) | **Track 2**<br>(`FASHN + LHM-1B 3DGS`) | **Track 3 (서버 Cycles)**<br>(`GNM + Warp + Cycles 36f`) | *(참고)* **Track 3 (웹 R3F 전환 시)**<br>(`GNM + Warp → GLB`) |
|---|---:|---:|---:|---:|
| **최초 1회 준비 / 아바타 생성** | `1,122.7 s` *(18.7분)* | **`49.9 s`** *(0.8분)* | `169.5 s` *(2.8분)* | `92.8 s` *(1.5분)* |
| **옷 1벌 추가 교체 (Warm Swap 평균)** | `1,072.8 s` *(17.9분)* | **`24.0 s`** *(C/D 17.7~18.0s)* | `247.4 s` *(4.1분)* | **`~61.1 s`** *(사전 변환 시 <0.1s)* |
| **피크 자체 VRAM (own)** | `95.04 GB` *(H200/B200 필수)* | `21.02 GB` *(24GB L4/4090 가능)* | **`4.48 GB`** *(8~16GB GPU 가능)* | **`≤ 2.5 GB`** |
| **3벌 갈아입기 누적 예상** | `4,341.0 s` (**72.4분**) | **`121.9 s` (2.0분)** | `911.7 s` (**15.2분**) | **`~276 s` (4.6분)** |
| **10벌 갈아입기 누적 예상** | `11,850.4 s` (**197.5분 / 3.3시간**) | **`289.6 s` (4.8분)** | `2,643.3 s` (**44.1분**) | **`~704 s` (11.7분)** |

<details>
<summary>고난도 의상 2종(스트라이프 긴팔 · 버건디 가디건) 및 원본/맨투맨 6각도 비교 시트 펼치기</summary>

![Cross-Track 6-Angle Stripe & Cardigan](reports/sheets/cross_track_6angle_stripe_cardigan.png)
![Cross-Track 6-Angle Original & Sweatshirt](reports/sheets/cross_track_6angle_orig_sweatshirt.png)

</details>

---

## 2. 왜 이런 결과가 나왔는가? (아키텍처별 원인 분석)

3개 트랙 모두 1차 통과(`Visual Veto 0건`)했지만, **품질 · 속도 · 상용성에서 극명한 3파전 트레이드오프**가 드러났습니다.

### ① Track 1 (`FASHN VTON v1.5 → Wan2.2-I2V-A14B`): "가장 사진 같지만, 너무 무겁고 뒷면이 비결정론적"
- **왜 실사감 1위(`23/25`)인가:** 2D 픽셀 공간 MMDiT(`FASHN v1.5`)가 원본 인물·배경·하의를 그대로 유지한 채 상의만 교체하고, 14B MoE 비디오 확산 모델(`Wan2.2`)이 머리카락 윤기·피부 질감·치마 뒷면 주름까지 사진급 텍스처로 생성했습니다. 첫 프레임과 끝 프레임 모두 0° 이미지를 고정해 360° 루프 닫힘(`MAE 1.8~2.2/255`)을 확보했고, DWPose 어깨 각도 기반으로 36개 균일 각도 프레임을 보정해 회전 일관성을 끌어올렸습니다.
- **왜 벌당 17.9분 · 95 GB VRAM인가:** 공식 `Wan2.2-I2V-A14B`(High/Low 2개 14B Expert + UMT5-XXL + VAE, 40-step, `bfloat16`, `720×1280`)를 오프로드 없이 상주 실행했기 때문입니다. `FASHN VTON` 자체는 `5.3~6.1초`지만, 옷을 1벌 바꿀 때마다 81프레임 전체 영상을 새로 생성해야 해서 10벌 갈아입기에 **3.3시간**이 걸립니다.
- **왜 스트라이프 후면 미세 슬릿과 뒷면 미세 변동이 생겼는가:** 단안 2D I2V 모델은 `back.png`를 직접 참조하지 않고 텍스트 프롬프트로 뒷면을 추론합니다. 덕분에 버건디 가디건은 네거티브 프롬프트로 뒷면 단추 환각을 막았으나, 시나리오 B 스트라이프 하단 뒷면(170~240°)에 미세한 세로 슬릿 끊김이 발생했고, 4개 시나리오를 독립 생성하므로 뒷면 치마 주름·머리카락 가닥이 매번 미세하게 달라집니다.

### ② Track 2 (`FASHN VTON v1.5 → LHM-1B 3DGS`): "속도와 360° UX는 압도적 1위지만, 40K 해상도 한계와 비상업 라이선스 장벽"
- **왜 옷 교체당 18~24초로 가장 빠른가:** `LHM-1B`는 피드포워드(단일 전방 패스)로 1장의 이미지에서 40,000개의 3D Gaussian(`2.72 MB` PLY)을 약 6~14초 만에 복원하고 `gsplat`이 144뷰를 `0.67초`에 래스터화합니다. 게다가 시나리오 A에서 추정한 체형(`betas`)과 직립 포즈(`--pose upright`)를 B·C·D에 그대로 고정해 신장(`83~84%`)과 포즈 일관성(`23/25`)을 유지했습니다.
- **왜 원본 글자가 뭉개지고 뒷면 치마 주름·옆면 밑단이 번졌는가:** `LHM-1B`는 `40,000`개 쿼리 포인트로 학습되어 있어 얇은 필기체 레터링이나 촘촘한 네이비 스트라이프를 표현할 공간 해상도가 부족합니다. 실제로 80,000개 가우시안으로 늘리는 실험을 진행했으나 학습 분포 이탈로 얼굴 정체성이 변해 기각했습니다. 또한 단일 정면 이미지만 입력받으므로 보이지 않는 뒷면 치마 주름이 평평하게 뭉개지고 옆면(120°/240°)에서 노란 치마 색상이 상의 밑단으로 번졌습니다.
- **왜 현 상태로 상용 서비스가 불가능한가:** 저장소 최상위 배지는 `Apache-2.0`(가중치 `CC-BY-4.0`)이지만, 실제 추론 파일 감사 결과 **`SMPL-X`, `FLAME`, `MANO`(MPI 비상업), `Multi-HMR`(NAVER 비상업), `Sapiens-1B`(CC-BY-NC-4.0), `VGGHeads`(CC-BY-NC-4.0), `GFPGAN`(StyleGAN2/DFDNet NC), `ArcFace`(라이선스 미명시)** 등 **8종 비상업 프라이어·백본**이 필수 로드됨을 적발했습니다 *(래스터라이저는 Inria 비상업 대신 `gsplat 1.4.0` Apache-2.0으로 이미 대체함)*.

### ③ Track 3 (`GNM Head/Body → Mode 2 의상 → NVIDIA Warp XPBD → Cycles`): "의상 정확도·일관성·VRAM·상용성 모두 1위, 유일한 과제는 얼굴/헤어 실사감"
- **왜 총점 1위(`92/100`)와 의상/일관성 최고점을 받았는가:** `GNM Head + Body` 아바타 + 단발 헤어 + 노란 플리츠 스커트 + 양말/운동화를 **최초 1회만 복원해 100% 고정**하고, 상의 3벌만 앞+뒤 `.png` 2장(Mode 2)을 패턴 UV에 매핑해 `NVIDIA Warp` GPU XPBD로 원단별 물리 물성(면 긴팔 / 두꺼운 오버핏 맨투맨 / 부드러운 니트 가디건)에 맞춰 드레이프했기 때문입니다. 그 결과 원본 필기체 레터링, 스트라이프 옆선 정합(`ΔE2000 0.241`), 오버핏 공기층(`p50 20.7 mm`), 가디건 **실제 3D 단추 8개 + 100% 무지 뒷면(`ΔE2000 0.668`)**, 뚫림 `≤0.003%`, 다중 착장 일관성 `25/25`, 피크 VRAM **`4.48 GB`**, 비상업 의존성 **0건**을 달성했습니다.
- **왜 인물 실사감(`19/25`)에 격차가 있고 Warm Swap이 247초 걸렸는가:** 정면 사진 1장에서 복원한 3D 메쉬 + 절차적 스트랜드 헤어는 2D 사진 기반 모델 대비 CG 인형 느낌의 실사감 격차가 존재합니다. 또한 `247.4초` 중 **74%(`184.1초`)가 서버 Cycles 36프레임 오프라인 렌더링** 시간으로, 실제 의상 생성(`4.7초`) + Warp 시뮬레이션(`56.4초`)만 마치고 클라이언트 WebGL(R3F)로 렌더링하면 1분 이내(카탈로그 의상 사전 변환 시 **0.1초 미만**)로 단축됩니다.

---

## 3. 왜 이렇게 구성했는가? (벤치마크 설계 및 아키텍처 의도)

1. **공정 비교를 위한 입력·출력 정규화 (`Phase 0`):**
   - 원본 전신 사진(`user_fullbody.jpg`, 832×1248 WebP)의 우측 하단 4각 별표 워터마크를 배경 2차 평면 피팅 인페인팅으로 100% 제거해 [`user_fullbody_clean.png`](assets/preprocessed/user_fullbody_clean.png)와 스튜디오 여백이 통일된 `720×1280` 캔버스(`#D8D6D0`)를 생성해 3개 트랙 모두 동일한 클린 입력을 사용하게 했습니다.
   - 의상 3종(앞·뒤 6장, 1790×2240 PNG) 역시 `SAM 2.1 Hiera-Large`(`Apache-2.0`)로 세그멘테이션하고 우측 하단 워터마크 구역(`x>84%, y>84%`)을 0픽셀로 차단했습니다. 버건디 가디건 단추·넥라인에 마스크 구멍이 뚫리는 결함을 시각 검수에서 즉시 발견해 `RETR_EXTERNAL` 윤곽선 내부 채우기로 보완했습니다.
   - 3개 트랙의 최종 출력을 모두 **`720×1280` · 36 canonical frames (`0°~350°`, 10° 간격) · H.264 MP4 · 동일 스튜디오 톤(`#D8D6D0`)**으로 통일해 공정 비교와 3트랙 동시 스크럽이 가능하게 구성했습니다.
2. **역할 분리와 셀프 합격 금지 (`Neon` vs `Claude Code`):**
   - Orchestrator/Verifier(**Neon**)가 계약(`specs/contract.json`), 루브릭(`specs/eval_rubric.md`), 독립 시각 채점(100점 + Visual Veto < 50), 라이선스 감사를 전담하고, Builder(**Claude Code**) 3명이 각 트랙 전용 Git worktree(`track-1-2d-video`, `track-2-3dgs-lhm`, `track-3-gnm-3d`)에서 병렬로 구현·추론·렌더만 수행해 평가 편향을 원천 차단했습니다.
3. **공유 H200 격리 및 비파괴 보존 운영:**
   - 동일 H200 서버에서 타 프로젝트(`hair-bench-v2`, `garment-tee-bench`)가 병렬 실행 중이었으므로 `sudo`/`apt`/전역 dotfiles 수정을 전면 금지하고 `/home/higgs/turntable-vton-bench` 단일 폴더에 `micromamba`·`uv`·`bpy 5.2.6`·`ffmpeg`·모든 캐시를 격리했습니다.
   - `/tmp/gpu_turntable.lock`으로 본 프로젝트 GPU 작업을 직렬화하고 `vram_monitor_turntable.py`로 프로세스 트리 자체 피크 VRAM(`peak_vram_own_gb`)과 외부 부하를 분리 측정했습니다. 종료 시 원격 폴더/키 삭제 없이 자체 프로세스와 VRAM(`0 MiB`)만 반환했습니다.
4. **런타임 파일 기반 라이선스 전수 감사:**
   - `FASHN VTON v1.5`가 내부적으로 `fashn-human-parser`(NVIDIA SegFormer 비상업)를 끌어오는 문제와 `LHM-1B`가 `SMPL-X`/`Sapiens-1B` 등 8종 비상업 프라이어를 로드하는 문제를 코드·체크포인트 단위로 분리 감사해 [`reports/license_audit.md`](reports/license_audit.md)에 상용 전환 경로와 함께 기록했습니다.
5. **체험형 360° 드래그 스크럽 뷰어 및 Headless Chromium 자동 검증 (`Phase 2`):**
   - 정적 비교 시트만으로 판단하기 어려운 회전 끊김·줄무늬 깜빡임·트랙 간 차이를 직접 체험할 수 있도록 외부 CDN 없는 단일 HTML/JS + 432장 경량 WebP(`6.20 MB`) + 12개 MP4 패키지를 구성하고, **3트랙 동시 비교 드래그 모드**를 추가한 뒤 Headless Chromium으로 실제 마우스 드래그(`0° → 180°`) 및 콘솔/네트워크 무오류를 자동 검증했습니다.

---

## 4. 서비스 목표별 최종 추천안

| 서비스 전략 | 1순위 추천안 | 핵심 이유 및 필수 보완 |
|---|---|---|
| **첫인상 실사감 최우선**<br>*(룩북 · SNS 공유)* | **Track 1 (`FASHN v1.5 + Wan2.2`)** | 최고 인물/헤어 실사감(`23/25`). `fashn-human-parser` 상수 분리로 즉시 Apache-2.0 상용화 가능. 단, `lightx2v` 4-step Distill 가속 또는 비동기 생성 UX 필수 |
| **의상 앞/뒤·패턴 정확도·다중 갈아입기 최우선**<br>*(이커머스 공식 피팅룸)* | **Track 3 (`GNM + Mode 2 + Warp XPBD`)** | 최고 총점(`92/100`), 앞/뒤 실측 정확도(`24/25`), 다중 착장 일관성 `25/25`, `4.48 GB` VRAM, 100% Apache-2.0 Clean. 웹 R3F 렌더 + 포토리얼 헤어/피부 고도화 결합 권장 |
| **현 시점 최적 상용 하이브리드**<br>*(높은 전환율 + GPU 비용 80~90% 절감)* | **1단계(5초):** `FASHN VTON v1.5` *(Parser 제거)*<br>**2단계(클릭 시 360°):** 단기 Track 1(Distill) / Track 3 → 중기 **상용 Clean 3DGS** (`GNM/Anny + DINOv2`) | 옷 탐색은 5초 2D VTON으로 즉석 확인하고, 구매 의사가 높은 1~2벌만 360° 생성. 중기적으로는 Track 2가 입증한 20초대 3DGS UX를 비상업 프라이어 없이 내재화 |

---

## 5. 웹 360° 드래그 스크럽 뷰어 실행 방법

```bash
cd deliverables/turntable_viewer
python3 -m http.server 8000
# 브라우저에서 http://localhost:8000 접속
```

![Headless Chromium 3-Track Compare Mode Verification](outputs/phase2_viewer_verify/viewer_compare_3tracks_stripe_180deg.png)

---

## 6. 저장소 및 브랜치 구성

- **`main` 브랜치:**
  - `README.md`, `CLAUDE.md` (전 트랙 누적 결함·방지 규칙)
  - `specs/`: [`contract.json`](specs/contract.json), [`eval_rubric.md`](specs/eval_rubric.md)
  - `assets/samples/` & `assets/preprocessed/`: 원본 및 Phase 0 클린 입력 · `SAM 2.1` 의상 마스크 6종
  - `scripts/`: H200 격리 부트스트랩, GPU 락, 자체 PID VRAM 모니터, Phase 0 전처리, 통합 시트·뷰어 빌드 및 Chromium 검증 스크립트
  - `reports/`: [`final_turntable_comparison.md`](reports/final_turntable_comparison.md), [`license_audit.md`](reports/license_audit.md), 통합 비교 시트(`reports/sheets/`)
  - `deliverables/turntable_viewer/`: 오프라인 실행 가능한 360° 드래그 스크럽 뷰어(`index.html`, `data.json`, WebP 432장, MP4 12종)
  - `outputs/`: Phase 0·Phase 2 검증 결과 및 Track 1/2/3 `metrics.json` · 최종 MP4 영상 12종
- **트랙별 구현 브랜치 (원본 구현 코드 및 실험 스크립트 보존):**
  - `track-1-2d-video`: `FASHN VTON v1.5` + 공식 `Wan2.2-I2V-A14B` + DWPose 각도 보정 파이프라인
  - `track-2-3dgs-lhm`: `FASHN VTON v1.5` + `LHM-1B` + `gsplat 1.4.0` 3DGS 파이프라인 및 런타임 파일 감사 코드
  - `track-3-gnm-3d`: `GNM Head/Body` + 절차적 헤어/하의 + Mode 2 의상 패턴 + `NVIDIA Warp XPBD` + Cycles CUDA 렌더 파이프라인
