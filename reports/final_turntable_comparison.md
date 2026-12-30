# 360° Turntable Virtual Try-On Benchmark — Final Comparison Report

> **프로젝트:** `turntable-vton-benchmark`  
> **하드웨어:** Remote NVIDIA H200 NVL (141 GB VRAM, Driver 580.196.07, CUDA 12.8/13.0, `/home/higgs/turntable-vton-bench` 단일 폴더 격리)  
> **고정 입력:** 워터마크 제거 완료 전신 사진 [`user_fullbody_clean.png`](../assets/preprocessed/user_fullbody_clean.png) (`720×1280` 캔버스 통일) × 단독 상의 3종 앞·뒤 페어 (`SAM 2.1` 마스크, 워터마크 영역 픽셀 `0`)  
> **역할 분리:** Orchestrator & Verifier (**Neon** · 계약/루브릭 고정·독립 시각 채점·라이선스 감사) vs Builder (**Claude Code** · Track 1/2/3 독립 worktree 구현·추론·렌더, 셀프 합격 금지)

---

## 1. Executive Summary — 3개 트랙 독립 채점 및 핵심 결론

모든 트랙이 4개 시나리오(**A 원본 / B 스트라이프 긴팔 / C 차콜 맨투맨 / D 버건디 니트 가디건**) × `720×1280` 360° 턴테이블(`≥36`프레임 + MP4)을 **1차 완주(Visual Veto 0건)**했습니다. 그러나 각 트랙이 압도하는 축이 완전히 갈렸습니다:

| 평가 축 | **Track 1**<br>(`FASHN v1.5 + Wan2.2-I2V-A14B`) | **Track 2**<br>(`FASHN v1.5 + LHM-1B 3DGS`) | **Track 3**<br>(`GNM 3D + Warp XPBD + Cycles`) |
|---|---:|---:|---:|
| **Neon 독립 시각 총점 (100점)** | **90 / 100 (PASS)** | **87 / 100 (PASS)** | **92 / 100 (PASS — 최고점)** |
| ① 인물·헤어 실사감 & 회전 일관성 (25) | **23 / 25** *(최고 첫인상 실사감)* | 22 / 25 *(정면 실사·뒷면 약간 흐림)* | 19 / 25 *(3D CG 얼굴/헤어 격차)* |
| ② 의상 3종 디테일 & 앞/뒤 충실도 (25) | 22 / 25 *(앞면 기반 추론·B 후면 미세 슬릿)* | 20 / 25 *(40K 가우시안 흐림·치마 번짐)* | **24 / 25** *(Mode 2 앞+뒤 실측·3D 단추 8개)* |
| ③ 다중 착장 일관성 A→D (25) | 22 / 25 *(뒷면 주름/헤어 미세 변동)* | 23 / 25 *(정면 고정·뒷면 치마 주름 손실)* | **25 / 25** *(얼굴·헤어·치마·신발 100% 고정)* |
| ④ 360° 회전 완성도 & 아티팩트 부재 (25) | 23 / 25 *(루프 오차 1.8~2.2/255)* | 22 / 25 *(옆면 밑단 노란 번짐)* | **24 / 25** *(뚫림 ≤0.003%·옆선 ΔE2000 ≤0.84)* |
| **Visual Veto (즉시 불합격 사유)** | **0건** *(글자 잔상 0 · 가디건 뒷단추 0)* | **0건** *(글자 잔상 0 · 가디건 뒷단추 0)* | **0건** *(글자 잔상 0 · 가디건 뒷단추 0)* |
| **뒷면 `.png` 실측 사진 반영 여부** | 미반영 *(텍스트 프롬프트 추론)* | 미반영 *(단일 이미지 3DGS 추론)* | **반영 완료 (Mode 2 앞+뒤 2장)** |
| **상용 라이선스 상태** ([상세 감사](license_audit.md)) | **조건부 가능** *(FASHN Parser 상수 분리 시 Clean)* | **현 상태 상용 불가** *(SMPL-X·Sapiens 등 NC 8종)* | **100% 상용 Clean** *(비상업 0건, Apache-2.0)* |

---

## 2. 통합 시각 비교 시트 (Neon 독립 검수 근거)

### 2.1 전 트랙 × 4개 시나리오 정면(0°) · 후면(180°) 일관성 통합 비교
![Cross-Track Front & Back Comparison](sheets/cross_track_front_back_comparison.png)

### 2.2 고난도 의상 2종(스트라이프 긴팔 · 버건디 가디건) 6각도(`0°·60°·120°·180°·240°·300°`) 비교
![Cross-Track 6-Angle Stripe & Cardigan](sheets/cross_track_6angle_stripe_cardigan.png)

### 2.3 원본(A) & 차콜 오버핏 맨투맨(C) 6각도 비교
![Cross-Track 6-Angle Original & Sweatshirt](sheets/cross_track_6angle_orig_sweatshirt.png)

<details>
<summary>개별 트랙별 4-시나리오 정면/후면 시트 및 Phase 0 전처리 검증 시트 링크</summary>

- Phase 0 워터마크 제거 + `SAM 2.1` 의상 6장 마스크 검증: [`outputs/phase0/preprocess_verification_sheet.png`](../outputs/phase0/preprocess_verification_sheet.png)
- Track 1 정면/후면 시트: [`reports/sheets/track_1_4scenario_front_back.png`](sheets/track_1_4scenario_front_back.png)
- Track 2 정면/후면 시트: [`reports/sheets/track_2_4scenario_front_back.png`](sheets/track_2_4scenario_front_back.png)
- Track 3 정면/후면 시트: [`reports/sheets/track_3_4scenario_front_back.png`](sheets/track_3_4scenario_front_back.png)

</details>

---

## 3. 의사결정 표 ① — 속도 · VRAM · 다중 갈아입기(3벌 / 10벌) 누적 비용 비교

> **측정 기준:** 모든 수치는 H200 NVL에서 `vram_monitor_turntable.py`로 프로세스 트리 자체 피크 VRAM(`peak_vram_own_gb`, 타 프로젝트 부하 분리)과 실측 벽시계 시간(GPU 락 대기 제외)을 기록했습니다.  
> **누적 공식:** `N벌 누적 = 최초 1회 준비/아바타 시간 + N × 옷 1벌 추가 교체 평균 시간(Warm Swap)`.

| 지표 | **Track 1**<br>(`FASHN v1.5 + Wan2.2-14B`) | **Track 2**<br>(`FASHN v1.5 + LHM-1B 3DGS`) | **Track 3 (서버 Cycles)**<br>(`GNM + Warp + Cycles 36f`) | *(참고)* **Track 3 (웹 R3F 전환 시)**<br>(`GNM + Warp → GLB 실시간`) |
|---|---:|---:|---:|---:|
| **최초 1회 준비 / 아바타 생성 (초)** | `1,122.65 s` *(18.7분)*<br>*(모델 로드 56.4s + A 생성 1,066.2s)* | **`49.94 s`** *(0.8분)*<br>*(VTON 로드 10.9s + LHM 로드 27.4s + A 11.6s)* | `169.54 s` *(2.8분)*<br>*(GNM 아바타 92.8s + 원복 티 76.7s; +A렌더 369.6s)* | `92.83 s` *(1.5분)*<br>*(GNM 아바타 1회 생성)* |
| **옷 1벌 추가 교체 시간 — 평균 (초)** | `1,072.77 s` *(17.9분)*<br>*(VTON 5.6s + Wan 1,067.2s)* | **`23.97 s`** *(0.4분)*<br>*(VTON 8.8s + LHM 15.1s; C/D 17.7~18.0s)* | `247.38 s` *(4.1분)*<br>*(의상 4.7s + Warp 56.4s + Cycles 184.1s)* | **`~61.1 s`** *(1.0분)*<br>*(의상 4.7s + Warp 56.4s, 렌더는 클라이언트 60fps)* |
| ↳ 의상 B (스트라이프 긴팔) | `1,071.87 s` | `36.29 s` *(타 잡 공유 구간)* | `305.86 s` *(Warp 69.2s + Cycles 228.1s)* | `75.6 s` |
| ↳ 의상 C (차콜 맨투맨) | `1,073.37 s` | **`17.65 s`** | `223.44 s` *(Warp 66.0s + Cycles 151.6s)* | `69.7 s` |
| ↳ 의상 D (버건디 가디건) | `1,073.06 s` | **`17.97 s`** | `212.83 s` *(Warp 34.1s + Cycles 172.7s)* | `38.0 s` |
| **피크 자체 VRAM (own)** | `95.04 GB` *(H200/B200 필수)* | `21.02 GB` *(24GB L4/4090 가능)* | **`4.48 GB`** *(8~16GB GPU 가능)* | **`≤ 2.5 GB`** *(Warp ~0.7 GB)* |
| **잔류 자체 VRAM (종료 후)** | `0 MiB` | `0 MiB` | `0 MiB` | `0 MiB` |
| **3벌 갈아입기 누적 예상 시간** | `4,341.0 s` (**72.4분**) | **`121.9 s` (2.0분)** *(실측 A→D)* | `911.7 s` (**15.2분**) *(A렌더 포함 실측 1,281.2s)* | **`~276 s` (4.6분)** |
| **10벌 갈아입기 누적 예상 시간** | `11,850.4 s` (**197.5분 / 3.3시간**) | **`289.6 s` (4.8분)** *(C/D 기준 ~3.8분)* | `2,643.3 s` (**44.1분**) | **`~704 s` (11.7분)** |
| **최종 산출물 포맷 & 용량 (시나리오당)** | 720p MP4 `1.0~1.4 MB` (80f) | 720p MP4 `0.6~0.7 MB` + **PLY `2.72 MB`** | 720p MP4 `0.4~0.5 MB` (36f) | GLB `2~4 MB` (Draco) |

### 핵심 정량 인사이트
1. **Track 1의 속도 장벽:** 공식 `Wan2.2-I2V-A14B` 40-step(`720×1280`)은 `FASHN VTON`은 `5.3~6.1초`에 끝나지만 **360° 영상 생성에 벌당 `1,066~1,068초(17.8분)`와 `95 GB` VRAM**이 소요됩니다. 사용자가 10벌을 갈아입으면 3.3시간이 걸리므로 실시간 다중 피팅 UX에는 그대로 투입할 수 없습니다 *(4-step Distill LoRA 적용 시 10배 가속 가능하나 화질·일관성 재검증 필요)*.
2. **Track 2의 압도적 속도 vs 법적 벽:** `LHM-1B`는 `C/D` 기준 **옷 교체 1벌당 `17.7~18.0초`**, 10벌 누적 **`4.8분`**, VRAM **`21.0 GB`**로 인터랙티브 360° 턴테이블 UX에 가장 이상적인 속도 프로필을 보였습니다. 그러나 `40K` 가우시안 해상도 한계(원본 글자 뭉개짐, 뒷면 치마 주름 소실, 옆면 밑단 색번짐)와 **8개 비상업 프라이어(SMPL-X·Sapiens 등)** 때문에 현 상태로는 상용 서비스 출시가 불가능합니다.
3. **Track 3의 VRAM·정합성 우위와 렌더 병목 해소 경로:** Track 3는 **`4.48 GB` VRAM**과 **100% Apache-2.0 상용 Clean**, **뚫림 `≤0.003%`**, **옆선 색차 `ΔE2000 ≤0.84`**로 기하·의상·라이선스 모든 면에서 1위입니다. `Warm Swap 247.4초`의 **74%(`184.1초`)가 오프라인 Cycles 36프레임 렌더링**이므로, 실시간 3D 뷰어(R3F/Three.js)로 전환하거나 Cycles SPP를 최적화하면 벌당 `~60초`(의상 사전 변환 캐싱 시 **0.1초 즉시 교체!**)까지 단축됩니다.

---

## 4. 의사결정 표 ② — 서비스 목표별 아키텍처 추천안

| 서비스 전략 / 우선순위 | 1순위 추천 아키텍처 | 기대 UX & 핵심 근거 | 필수 해결 과제 / 주의사항 |
|---|---|---|---|
| **① "첫인상 실사감 최우선"**<br>*(SNS 공유 · 룩북 · 마케팅 화보형 360°)* | **Track 1 (`FASHN VTON v1.5` + `Wan2.2-I2V-A14B`)**<br>*(장기 대안: 상용 라이선스 확보된 3DGS)* | - 3개 트랙 중 최고 인물·시스루 단발·피부 실사감(`23/25`)과 자연스러운 뒷면 스커트 주름<br>- `fashn-human-parser` 상수만 분리하면 **100% Apache-2.0 상용 가능** | - 벌당 `17.9분 / 95 GB VRAM` 비용이 치명적 → **4-step Distill LoRA(`lightx2v`, Apache-2.0)** + 다중 GPU 배치 또는 비동기 "내 룩북 생성 완료 알림" UX로 설계<br>- 의상 뒷면 실측 사진(`back.png`) 반영 필요 시 앞/뒤 2-키프레임 조건화 추가 |
| **② "의상 앞/뒤·패턴 정확도·다중 갈아입기 최우선"**<br>*(이커머스 사이즈/핏 검수 · 브랜드 공식 피팅룸)* | **Track 3 (`GNM Head/Body` + Mode 2 + `NVIDIA Warp XPBD`)** | - **최고 총점 `92/100`**, 의상 앞/뒤 실측 정확도(`24/25`: 스트라이프 옆선 정합, 가디건 3D 단추 8개 vs 뒷면 완전 무지, 원본 글자 선명)<br>- **다중 착장 일관성 `25/25`** (10벌을 바꿔도 얼굴·체형·하의 100% 불변)<br>- **피크 `4.48 GB` VRAM + 100% Apache-2.0 상용 Clean**<br>- 카탈로그 의상을 사전에 Mode 2 + Warp 변환해 두면 사용자 교체 시 **지연 0초대** | - **얼굴/헤어 CG 격차(`19/25`) 개선**이 핵심 UX 과제 → 고밀도 스트랜드 헤어/포토리얼 4K 피부·헤어카드 파이프라인(`hair-conversion-benchmark`) 결합 권장<br>- 서버 Cycles 36프레임(`184s`) 대신 클라이언트 WebGL(R3F) 렌더러를 기본으로 쓰고, 고화질 다운로드 요청 시에만 서버 Cycles 실행 |
| **③ "하이브리드 (2D VTON 5초 선노출 → 클릭 시 360° 생성)"**<br>*(현 시점 최고 전환율 상용 이커머스 권장안)* | **1단계(즉시 5초):** `FASHN VTON v1.5` *(Parser 제거 Apache-2.0, `5.3~6.1s`, `6.8 GB VRAM`)*<br>**2단계(클릭 시 360°):**<br>- **단기 상용:** `Track 1` *(Distill 가속)* 또는 `Track 3` *(정확한 앞/뒤 3D 확인)*<br>- **중기 목표:** **상용 Clean 3DGS** *(GNM/Anny + DINOv2 기반 LHM 재학습, `~20s` & `21 GB`)* | - 사용자가 옷을 고르면 **5초 만에 실사 2D 착장 결과를 즉시 확인**해 이탈률 최소화 (10벌 갈아입기도 2D 기준 `~55초`)<br>- 마음에 드는 1~2벌만 **"360° 돌려보기"** 버튼을 눌러 생성하므로 H200/L40S GPU 비용을 **80~90% 절감**<br>- Track 2가 증명한 **20초대 3DGS 360° UX**는 중기적으로 `SMPL-X/Sapiens`를 제거한 자체 Apache-2.0 3DGS 아바타 모델로 내재화할 가치가 가장 높음 | - 1단계 2D VTON(`FASHN v1.5`)에서 반드시 `fashn-human-parser` 의존성을 제거하고 `SAM 2.1` + `segmentation_free=True` 상용 경로로 고정<br>- 1단계 2D와 2단계 360° 간 인물·배경 톤 통일(`#D8D6D0`) 유지 |

---

## 5. 트랙별 상세 시각 검수 및 발견 결함 기록

1. **Track 1 (`90/100`, PASS):**
   - **강점:** 4개 시나리오 모두 단조 증가하는 완전한 360° 루프 완성(`loop_closure_mae 1.78~2.18/255`, 최대 각도 오차 `≤2.82°`). 0°/60°/120°/180°/240°/300° 전 각도에서 가장 실사적인 머리카락·피부 질감. 원본 흰 티 글자 잔상 0건, 버건디 가디건 뒷면 단추 환각 0건.
   - **결함:** 시나리오 B(스트라이프) 170°~240° 후면 밑단 부근에 세로 슬릿 형태의 미세 줄무늬 끊김 존재. 40°~60° 구간에서 시선이 살짝 아래로 내려가고 3/4 측면 코·입술이 미세하게 변형. 시나리오별 독립 생성으로 뒷면 스커트 주름 배치·머리 가닥이 미세하게 다름.
2. **Track 2 (`87/100`, PASS — 단 상용 라이선스 FAIL):**
   - **강점:** 옷 1벌 교체 `17.7~24.0초`의 압도적 반응 속도, 시나리오 A의 체형·포즈를 B~D에 재사용해 신장(`83~84%`)·포즈·얼굴 일관성이 매우 높음(`23/25`). 버건디 가디건 앞면 단추·뒷면 무지 모두 깔끔함.
   - **결함:** 40K 가우시안 해상도 한계로 시나리오 A 흰 티 레터링 판독 불가, 스트라이프 네이비 톤이 연하고 흐릿함, 120°/240° 옆면에서 노란 치마 색상이 상의 밑단으로 번지고 180° 뒷면 스커트 주름이 뭉개짐. 무엇보다 `SMPL-X`/`FLAME`/`Multi-HMR`/`Sapiens-1B`/`VGGHeads`/`GFPGAN` 등 8종 비상업 컴포넌트 의존.
3. **Track 3 (`92/100`, PASS — 상용 Clean 1위):**
   - **강점:** 원본 흰 티 레터링부터 스트라이프 옆선 정합(`ΔE2000 0.241`), 차콜 맨투맨 드롭숄더 공기층(`p50 20.7 mm`), 버건디 가디건 실제 3D 단추 8개 및 완전 무지 뒷면(`ΔE2000 0.668`)까지 의상 정확도 1위(`24/25`). 다중 착장 일관성 완벽(`25/25`, 180° 뒷면 치마 주름까지 4벌 100% 일치). 뚫림 `0.000~0.003%`, VRAM `4.48 GB`, 비상업 컴포넌트 `0건`.
   - **결함:** 얼굴과 시스루 단발 헤어가 2D 사진/3DGS 대비 CG 인형 느낌의 실사감 격차 존재(`19/25`), 목 카라가 목에서 미세하게 떠 60° 가디건에서 얇은 어두운 틈 노출.

---

## 6. Phase 2 UX 검증 — 웹 360° 드래그 스크럽 프리뷰 뷰어

- **패키지 경로:** [`deliverables/turntable_viewer/index.html`](../deliverables/turntable_viewer/index.html) (단일 HTML/JS + `data.json` + `720×1280` 경량 WebP 432장 + MP4 12종, 외부 CDN 0건)
- **기능:** 트랙 전환(`Track 1` / `Track 2` / `Track 3` / `3트랙 동시 비교`), 의상 전환(`원본` / `스트라이프 긴팔` / `차콜 맨투맨` / `버건디 가디건`), 마우스·터치 좌우 드래그 360° 스크럽, 자동 회전, 6개 각도 점프 버튼, 실측 속도·VRAM·Neon 채점·라이선스 배지 실시간 표시.
- **Headless Chromium 자동 검증 결과 (`outputs/phase2_viewer_verify/viewer_verify_metrics.json`):**
  - Console Error `0건`, Page Error `0건`, HTTP 4xx/5xx `0건`
  - 실제 마우스 가로 드래그(`#stage`)로 각도 및 프레임 이미지 실시간 변경 검증 완료
  - 3트랙 동시 비교 모드 3개 패널 모두 `720×1280` 정상 로드 검증 완료
  - 검증 스크린샷:
    - [`viewer_t1_cardigan_0deg.png`](../outputs/phase2_viewer_verify/viewer_t1_cardigan_0deg.png)
    - [`viewer_t1_cardigan_dragged.png`](../outputs/phase2_viewer_verify/viewer_t1_cardigan_dragged.png)
    - [`viewer_t3_sweatshirt_60deg.png`](../outputs/phase2_viewer_verify/viewer_t3_sweatshirt_60deg.png)
    - [`viewer_compare_3tracks_stripe_180deg.png`](../outputs/phase2_viewer_verify/viewer_compare_3tracks_stripe_180deg.png)

---

## 7. 로컬 동기화 산출물 목록

- 최종 비교 리포트: [`reports/final_turntable_comparison.md`](final_turntable_comparison.md)
- 상용 라이선스 감사: [`reports/license_audit.md`](license_audit.md)
- 통합 비교 시트: [`reports/sheets/`](sheets/) (`cross_track_front_back_comparison.png`, `cross_track_6angle_stripe_cardigan.png`, `cross_track_6angle_orig_sweatshirt.png` 및 트랙별 6각도 스트립 12종 + 정면/후면 시트 3종)
- 각 트랙 360° MP4 영상 (총 12종): [`outputs/track_1/videos/`](../outputs/track_1/videos/), [`outputs/track_2/videos/`](../outputs/track_2/videos/), [`outputs/track_3/videos/`](../outputs/track_3/videos/)
- 웹 360° 드래그 스크럽 뷰어: [`deliverables/turntable_viewer/index.html`](../deliverables/turntable_viewer/index.html)

---

## 8. 원격 H200 상태 보존 마감 및 추후 수동 정리 안내

> **원격 자동 원복 미수행 확인:** 다중 프로젝트 공존 보호 규칙에 따라 `/home/higgs/turntable-vton-bench`, `.env`, `~/.ssh/authorized_keys` 및 타 프로젝트 폴더·프로세스를 일체 삭제·수정하지 않았으며, 본 프로젝트 소속 잔여 프로세스 종료 및 `/tmp/gpu_turntable.lock` 해제 후 자체 GPU 점유 `0 MiB` 반환만 완료했습니다.

- **원격 폴더 현재 사용 용량 (`du -sh /home/higgs/turntable-vton-bench`):** **`209G`** *(자체 GPU VRAM `0 MiB`, 잔여 프로세스 `0건`, `/tmp/gpu_turntable.lock` 해제, `.env` 및 `~/.ssh/authorized_keys` 원형 보존 확인)*
- **추후 모든 프로젝트 완료 후 수동 정리 명령어 (1줄):**
  ```bash
  ssh -o BatchMode=yes higgs@172.30.1.212 "rm -rf /home/higgs/turntable-vton-bench /tmp/gpu_turntable.lock"
  ```
