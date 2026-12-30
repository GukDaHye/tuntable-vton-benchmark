# Commercial License & Dependency Audit (`turntable-vton-benchmark`)

> **감사 원칙:** 저장소 최상위 `LICENSE` 배지만 믿지 않고, H200 실제 추론 런타임에서 열린 **모든 체크포인트 파일·바디 프라이어·서브모듈**을 전수 감사하여 **코드 라이선스(Code License)**와 **모델 가중치/바디 프라이어 라이선스(Model Weights / Body Prior License)**를 엄격히 분리 표기했습니다.

---

## 1. 트랙별 상용 적합성 총괄 요약

| 트랙 | 핵심 스택 | 상용 즉시 배포 가능 여부 | 비상업(NC) / 차단 컴포넌트 수 | 핵심 리스크 및 상용 전환 난이도 |
|---|---|---|---:|---|
| **Phase 0 (공통 전처리)** | `SAM 2.1 Hiera-Large` + OpenCV/PIL | **즉시 가능 (PASS)** | **0건** | 코드·가중치 모두 `Apache-2.0` |
| **Track 1 (2D→영상)** | `FASHN VTON v1.5` + `Wan2.2-I2V-A14B` | **조건부 가능 (쉬움)** | **1건** *(미로드 import)* | `fashn-human-parser`(NVIDIA SegFormer NC)가 패키지에 포함되어 있으나 `segmentation_free=True` + `flat-lay`에서 가중치 **미로드 실증** → 라벨 상수만 벤더링·패키지 제거 시 **100% 상용 Clean** |
| **Track 2 (2D→3DGS)** | `FASHN VTON v1.5` + `LHM-1B` + `gsplat` | **상용 불가 (현 상태 FAIL)** | **8건** *(런타임 필수 로드)* | `aigc3d/LHM` 저장소는 `Apache-2.0`이지만 실제 런타임에 `SMPL-X`, `FLAME`, `MANO`, `Multi-HMR`, `Sapiens-1B`, `VGGHeads`, `GFPGAN`, `ArcFace` + `fashn-human-parser` 등 다수 비상업 바디 프라이어·백본이 필수 로드됨 (**재학습 또는 대규모 교체 필요**) |
| **Track 3 (2D→GNM 3D)** | `GNM Head/Body` + `NVIDIA Warp XPBD` + `Cycles` | **즉시 가능 (PASS — 최적)** | **0건** | `GNM`, `Warp`, `SAM 2.1`, `JAX` 모두 `Apache-2.0` (`SMPL/FLAME` 완전 배제). Blender/FFmpeg는 서버 별도 프로세스 실행(렌더 산출물은 GPL 비대상) |

---

## 2. 트랙별 상세 감사표 (Code License vs Model Weights / Body Prior License)

### 2.1 Phase 0 공통 전처리

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 비고 |
|---|---|---|---|---|---|---|
| `facebook/sam2.1-hiera-large` (`transformers`) | 의상 앞/뒤 6장 세그멘테이션 | Apache-2.0 | Apache-2.0 | 예 | **가능** | `RMBG-2.0` (CC BY-NC-4.0) 완전 배제 |
| `opencv-python-headless` / `Pillow` / `NumPy` / `SciPy` | 워터마크 인페인팅·마스크 후처리 | Apache-2.0 / MIT-CMU / BSD-3 | 해당 없음 | 예 | **가능** | `libGL` 불필요 |

---

### 2.2 Track 1 — `FASHN VTON v1.5` → `Wan2.2-I2V-A14B`

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 상용 전환 조치 |
|---|---|---|---|---|---|---|
| **`fashn-AI/fashn-vton-1.5`** | 2D 단독 상의 교체 (MMDiT) | **Apache-2.0** | **Apache-2.0** (`fashn-ai/fashn-vton-1.5`) | 예 | **가능** | — |
| **`DWPose + YOLOX` (ONNX)** | 인물 키포인트 & 회전각 보정 | **Apache-2.0** | **Apache-2.0** (`fashn-ai/DWPose`) | 예 | **가능** | — |
| **`fashn-human-parser` 0.1.1** | FASHN 기본 인체 파서 | **NVIDIA Source Code License for SegFormer (비상업)** | **NVIDIA SegFormer License (연구·평가 전용, §3.3)** | **가중치 미로드** *(상수 import만)* | **불가 (제거 필수)** | `segmentation_free=True` + `flat-lay`에서 파서 출력 미사용을 실증함. 소수 라벨 상수만 자체 파일로 옮기고 `fashn-human-parser` 의존성·가중치 다운로드 제거 시 **즉시 상용 가능** *(단, `model` 착용 의상 입력 모드 사용 시 상용 허용 파서 별도 교체 필요)* |
| **`Wan-AI/Wan2.2-I2V-A14B`** | 360° 턴테이블 영상 생성 (MoE 14B×2 + VAE) | **Apache-2.0** | **Apache-2.0** | 예 | **가능** | — |
| **`UMT5-XXL`** (Wan 내장) | 텍스트 인코더 | **Apache-2.0** | **Apache-2.0** | 예 | **가능** | — |
| `lightx2v/Wan2.2-Distill-Loras` | 개발 중 480p 프리뷰 전용 *(최종 미사용)* | 해당 없음 | Apache-2.0 | 최종 미로드 | **가능** | 최종 720p 산출물은 공식 40-step 모델만 사용 |
| `diffusers` / `transformers` / `accelerate` / `peft` / `torch` | 추론 프레임워크 | Apache-2.0 / BSD-3-Clause | 해당 없음 | 예 | **가능** | CUDA 런타임 휠은 NVIDIA CUDA EULA 준수 |
| `FFmpeg 9.1 + libx264` | MP4 인코딩 (별도 CLI 프로세스) | **GPL-2.0+** (비링크 CLI) | 해당 없음 | 예 | **조건부** | 서버 내부 CLI 실행은 소스 공개 의무 비발생. 바이너리 재배포 시 LGPL 빌드 + NVENC/OpenH264 또는 x264 상용 라이선스 전환 |

---

### 2.3 Track 2 — `FASHN VTON v1.5` → `LHM-1B` (3DGS)

> [!WARNING]
> **`aigc3d/LHM`은 저장소 `LICENSE`가 `Apache-2.0`, 가중치 카드가 `CC-BY-4.0`으로 표기되어 있으나, 실제 추론 시 아래 8종의 비상업 바디 프라이어·백본·보조 모델을 필수 로드합니다.** 상용 서비스 투입 전 반드시 라이선스 구매 또는 아키텍처 교체가 필요합니다.

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 상용 전환 대체 경로 |
|---|---|---|---|---|---|---|
| **`aigc3d/LHM` + `3DAIGC/LHM-1B`** | 단일 이미지 → 3DGS 아바타 | **Apache-2.0** *(단, 내부에 MPI `smplx` 코드 벤더링)* | **CC-BY-4.0** (저작자 표시 필수) | 예 | **불가 (프라이어 종속)** | 아래 SMPL-X·Sapiens·Multi-HMR 등 7종 교체/재학습 없이는 단독 상용 구동 불가 |
| **`SMPL-X` (`SMPLX_*.npz` + 벤더링 코드)** | 3DGS 쿼리 포인트·스키닝·포즈 | **MPI 비상업 연구 라이선스** | **MPI 비상업 연구 라이선스** | **예 (필수)** | **불가** | ① Meshcapade/MPI 상용 SMPL-X 라이선스 별도 계약 *(단, LHM 학습 데이터/Sapiens 제약은 별개)*, ② **근본 대체:** `GNM` (`Apache-2.0`)·`MHR`·`Anny` 기반으로 쿼리 포인트·스키닝 재학습 |
| **`MANO_SMPLX_vertex_ids.pkl`** | 손 정점 인덱스 매핑 | 해당 없음 | **MPI 비상업 연구 라이선스** | 예 | **불가** | SMPL-X 제거 시 함께 해소 |
| **`FLAME 2019` (`generic_model.pkl`, `FLAME_NEUTRAL.pkl`)** | 얼굴 표정 기저 | 해당 없음 | **MPI 비상업 연구 라이선스** | **예** | **불가** | `GNM Head` (`Apache-2.0`)로 대체 |
| **`Multi-HMR 896-L`** | 사진→SMPL-X 체형·포즈 추정 | **NAVER 비상업 라이선스** | **NAVER 비상업 라이선스** | **예** | **불가** | `DWPose`(`Apache-2.0`) 2D 키포인트 기반 `GNM Body` 정적 포즈 피팅으로 대체 |
| **`Sapiens-1B`** | 전신 이미지 특징 인코더 | **CC-BY-NC-4.0** | **CC-BY-NC-4.0** | **예 (4.68 GB)** | **불가** | 고해상도 **`DINOv2` (`Apache-2.0`)** 백본으로 교체 후 LHM 재학습 |
| **`VGGHeads-L`** (`GAGAvatar_track`) | 머리 영역 크롭 검출 | MIT | **CC-BY-NC-4.0** | **예** | **불가** | `YOLOX/DWPose` 얼굴 키포인트(`Apache-2.0`) 크롭으로 즉시 대체 가능 |
| **`GFPGAN v1.3`** | 얼굴 초해상화 전처리 | Apache-2.0 *(단, StyleGAN2 NVIDIA NC + DFDNet CC BY-NC-SA 4.0 혼재)* | 저장소 동일 (비상업 조항 포함) | **예** | **불가** | 얼굴 보정 비활성화 또는 순수 `Real-ESRGAN` (`BSD-3-Clause`) 단독 사용 |
| **`ArcFace ResNet18`** | 학습용 ID 손실 네트워크 *(추론 미사용이나 생성자에서 로드)* | **라이선스 미명시** | **라이선스 미명시** | 예 | **불가** | 추론 코드에서 생성자 로드 제거 |
| **`fashn-human-parser` 0.1.1** | FASHN VTON 단계 내부 파서 | **NVIDIA SegFormer (비상업)** | **NVIDIA SegFormer (비상업)** | 예 | **불가** | Track 1과 동일하게 `segmentation_free=True` 스텁 + 상수 벤더링으로 제거 |
| **`gsplat 1.4.0`** | **실제 사용한 3DGS 래스터라이저** | **Apache-2.0** | 해당 없음 | **예** | **가능** | Inria `diff-gaussian-rasterization`(비상업)을 **이미 완전 배제·대체 실증 완료** |
| `diff-gaussian-rasterization` (Inria) | LHM 기본 래스터라이저 | Inria/MPII 비상업 | 해당 없음 | **미로드 (미설치)** | 차단 완료 | `gsplat 1.4.0` (`Apache-2.0`)로 대체 완료 |
| `DINOv2 ViT-L/14` / `SAM 2.1` / `BiRefNet` / `PyTorch3D` | 헤드 인코더·마스크·유틸 | Apache-2.0 / MIT / BSD-3 | Apache-2.0 / MIT | 예 | **가능** | — |

---

### 2.4 Track 3 — `GNM Head + Body` → Mode 2 의상 → `NVIDIA Warp XPBD` → `Cycles CUDA`

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 비고 |
|---|---|---|---|---|---|---|
| **`google/gnm`** (`gnm-v4`, `glr-v4`, `gmr-v4`) | 3D 얼굴·체형 아바타 복원 | **Apache-2.0** | **Apache-2.0** | 예 | **가능** | `SMPL`/`SMPL-X`/`FLAME` **전혀 미사용** |
| **`NVIDIA Warp` 1.20.1 (`warp-lang`)** | GPU XPBD 직물 드레이프·뚫림 검사 | **Apache-2.0** | 해당 없음 | 예 | **가능** | — |
| **`SAM 2.1 Hiera-Large`** | Phase 0 의상 앞/뒤 마스크 | **Apache-2.0** | **Apache-2.0** | 예 | **가능** | — |
| **`JAX` 0.12.2** | GNM 피팅 최적화기 | **Apache-2.0** | 해당 없음 | 예 | **가능** | CUDA 휠 NVIDIA EULA 준수 |
| **`Blender bpy 5.2.6 / Cycles`** | 서버 360° 오프라인 렌더 프로세스 | **GPL-3.0-or-later** *(렌더 프로세스 분리)* | 해당 없음 | 예 | **가능 (서버 렌더)** | Blender 공식 FAQ상 렌더링된 이미지·영상·3D 산출물은 GPL 비대상. 아바타/의상/Warp 프로세스는 `bpy` 비링크 분리 유지 |
| **`FFmpeg 9.1 + libx264`** | MP4 인코딩 (별도 CLI) | GPL-2.0+ (비링크 CLI) | 해당 없음 | 예 | **조건부** | 재배포 시 NVENC/OpenH264 전환 |
| 절차적 헤어·스커트·신발·패턴 코드 | 본 프로젝트 자체 구현 | 프로젝트 코드 | 해당 없음 | 예 | **가능** | `sentfromspacevr`(GPL-3.0), `CGAL`(GPL-3.0), `nvdiffrast`/`cuBVH`(NVIDIA NC) **0건 사용** |

---

## 3. 상용 전환 아키텍처 권고 요약

1. **즉시 상용 투입 가능한 100% Clean 스택:** **Track 3 (`GNM + NVIDIA Warp XPBD + SAM 2.1`)** — 비상업 컴포넌트 **0건**.
2. **최소 수정(1일 이내)으로 상용 가능한 스택:** **Track 1 (`FASHN VTON v1.5 + Wan2.2`)** — `fashn-human-parser`의 라벨 상수만 벤더링하고 패키지·가중치 다운로드를 제거하면 **100% Apache-2.0** 확보 *(단, `flat-lay` + `segmentation_free=True` 경로 한정)*.
3. **상용 전환에 대규모 투자가 필요한 스택:** **Track 2 (`LHM-1B`)** — 오픈소스 3DGS 코드만 Apache-2.0일 뿐, 핵심 바디 프라이어(`SMPL-X`, `FLAME`), 포즈 추정기(`Multi-HMR`), 전신 백본(`Sapiens-1B`)이 모두 비상업 라이선스이므로, 상용화하려면 **① 상용 아바타 모델 라이선스 계약 + Sapiens→DINOv2 재학습** 또는 **② Apache-2.0 `GNM/Anny` 기반 3DGS 피드포워드 모델 자체 학습**이 필요합니다.
