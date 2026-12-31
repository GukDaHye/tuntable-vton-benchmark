# Commercial License & Dependency Audit (`turntable-vton-benchmark`, 4 Tracks)

> **감사 원칙:** 저장소 최상위 `LICENSE` 배지만 믿지 않고, H200 실제 추론 런타임에서 열린 **모든 체크포인트 파일·바디 프라이어·서브모듈**을 전수 감사하여 **코드 라이선스(Code License)**와 **모델 가중치/바디 프라이어 라이선스(Model Weights / Body Prior License)**를 엄격히 분리 표기했습니다.

---

## 1. 4트랙 상용 적합성 총괄 요약

| 트랙 | 핵심 스택 | 상용 즉시 배포 가능 여부 | 비상업(NC) / 차단 컴포넌트 수 | 핵심 리스크 및 상용 전환 난이도 |
|---|---|---|---:|---|
| **Phase 0 (공통 전처리 · 공용 VTON)** | `SAM 2.1 Hiera-Large` + `FASHN VTON v1.5` | **조건부 가능 (쉬움)** | **1건** *(미로드 import)* | `SAM 2.1`·`FASHN v1.5`·`DWPose`는 `Apache-2.0`. 단, `fashn-human-parser`(NVIDIA SegFormer NC)는 `segmentation_free=True` + `flat-lay`에서 가중치 **미로드 실증** → 라벨 상수 벤더링·패키지 제거 시 **100% Clean** |
| **Track 1 (고화질 영상)** | 공용 `FASHN v1.5` + `Wan2.2-I2V-A14B` | **조건부 가능 (쉬움)** | **1건** *(Phase 0 파서 상속)* | `Wan2.2-I2V-A14B` + `UMT5-XXL` 모두 `Apache-2.0`. Phase 0의 `fashn-human-parser`만 제거하면 **100% 상용 Clean** |
| **Track 2 (3DGS 아바타)** | 공용 `FASHN v1.5` + `LHM-1B` + `gsplat` | **상용 불가 (현 상태 FAIL)** | **8건** *(런타임 필수 로드)* | `aigc3d/LHM` 저장소는 `Apache-2.0`이지만 실제 런타임에 `SMPL-X`, `FLAME`, `MANO`, `Multi-HMR`, `Sapiens-1B`, `VGGHeads`, `GFPGAN`, `ArcFace` 등 비상업 바디 프라이어·백본 필수 로드 (**재학습 또는 대규모 교체 필요**) |
| **Track 3 (GNM 3D + Warp)** | `GNM Head/Body` + `NVIDIA Warp XPBD` + `Cycles` | **즉시 가능 (PASS — 최적)** | **0건** | `GNM`, `Warp`, `SAM 2.1`, `JAX` 모두 `Apache-2.0` (`SMPL/FLAME` 완전 배제). Blender/FFmpeg는 별도 서버 프로세스 실행(렌더 산출물은 GPL 비대상) |
| **Track 4 (경량·고속 영상)** | 공용 `FASHN v1.5` + `Wan2.2-TI2V-5B` | **조건부 가능 (쉬움)** | **1건** *(Phase 0 파서 상속)* | `Wan2.2-TI2V-5B` + `UMT5-XXL` 모두 `Apache-2.0`. Phase 0의 `fashn-human-parser`만 제거하면 **100% 상용 Clean** |

---

## 2. 트랙별 상세 감사표 (Code License vs Model Weights / Body Prior License)

### 2.1 Phase 0 공통 전처리 & 공용 2D VTON (Track 1 · 2 · 4 공용)

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 상용 전환 조치 |
|---|---|---|---|---|---|---|
| `facebook/sam2.1-hiera-large` | 의상 앞/뒤 6장 마스크 | **Apache-2.0** | **Apache-2.0** | 예 | **가능** | `RMBG-2.0` (CC BY-NC-4.0) 완전 배제 |
| `fashn-AI/fashn-vton-1.5` | 공용 2D 단독 상의 교체 (MMDiT) | **Apache-2.0** | **Apache-2.0** (`fashn-ai/fashn-vton-1.5`) | 예 | **가능** | — |
| `DWPose + YOLOX` (ONNX) | 인물 키포인트 & 회전각 보정 | **Apache-2.0** | **Apache-2.0** (`fashn-ai/DWPose`) | 예 | **가능** | — |
| `fashn-human-parser` 0.1.1 | FASHN 기본 인체 파서 | **NVIDIA Source Code License for SegFormer (비상업)** | **NVIDIA SegFormer License (연구·평가 전용, §3.3)** | **가중치 미로드** *(상수 import만)* | **불가 (제거 필수)** | `segmentation_free=True` + `flat-lay`에서 미사용 실증. 라벨 상수만 벤더링하고 패키지·가중치 다운로드 제거 시 **즉시 100% Apache-2.0 확보** |

### 2.2 Track 1 (`Wan2.2-I2V-A14B`) & Track 4 (`Wan2.2-TI2V-5B`)

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 비고 |
|---|---|---|---|---|---|---|
| **`Wan-AI/Wan2.2-I2V-A14B-Diffusers`** | Track 1 360° 영상 (MoE 14B×2 + VAE) | **Apache-2.0** | **Apache-2.0** | 예 (Track 1) | **가능** | 공식 40-step, LoRA 미사용 |
| **`Wan-AI/Wan2.2-TI2V-5B-Diffusers`** | Track 4 360° 영상 (5B + 고압축 VAE, 704×1280 · 24fps) | **Apache-2.0** | **Apache-2.0** | 예 (Track 4) | **가능** | 공식 50-step, LoRA 미사용 |
| **`UMT5-XXL`** (Wan 내장) | 텍스트 인코더 | **Apache-2.0** | **Apache-2.0** | 예 (T1, T4) | **가능** | — |
| `diffusers` / `transformers` / `accelerate` / `torch` | 추론 프레임워크 | Apache-2.0 / BSD-3 | 해당 없음 | 예 | **가능** | CUDA 휠은 NVIDIA CUDA EULA 준수 |
| `FFmpeg 9.1 + libx264` | MP4 인코딩 (별도 CLI) | GPL-2.0+ (비링크 CLI) | 해당 없음 | 예 | **조건부** | 서버 CLI 실행 비링크. 재배포 시 LGPL + NVENC/OpenH264 전환 |

### 2.3 Track 2 — `LHM-1B` (3DGS)

> [!WARNING]
> **`aigc3d/LHM`은 저장소 `LICENSE`가 `Apache-2.0`, 가중치 카드가 `CC-BY-4.0`이나, 실제 추론 시 아래 8종 비상업 바디 프라이어·백본·보조 모델을 필수 로드합니다.**

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 상용 전환 대체 경로 |
|---|---|---|---|---|---|---|
| `aigc3d/LHM` + `3DAIGC/LHM-1B` | 단일 이미지 → 3DGS 아바타 | Apache-2.0 *(MPI `smplx` 코드 벤더링)* | CC-BY-4.0 | 예 | **불가** | 아래 7종 교체·재학습 필수 |
| `SMPL-X` (`SMPLX_*.npz`) + `MANO` | 쿼리 포인트·스키닝·포즈 | **MPI 비상업** | **MPI 비상업** | **예 (필수)** | **불가** | ① Meshcapade 상용 라이선스 계약, ② `GNM`(`Apache-2.0`)/`MHR`/`Anny` 기반 재학습 |
| `FLAME 2019` (`FLAME_NEUTRAL.pkl`) | 얼굴 표정 기저 | 해당 없음 | **MPI 비상업** | **예** | **불가** | `GNM Head` (`Apache-2.0`)로 대체 |
| `Multi-HMR 896-L` | 체형·포즈 추정 | **NAVER 비상업** | **NAVER 비상업** | **예** | **불가** | `DWPose`(`Apache-2.0`) + `GNM Body` 정적 포즈 피팅으로 대체 |
| `Sapiens-1B` | 전신 이미지 인코더 (4.68 GB) | **CC-BY-NC-4.0** | **CC-BY-NC-4.0** | **예** | **불가** | 고해상도 `DINOv2` (`Apache-2.0`)로 교체 후 LHM 재학습 |
| `VGGHeads-L` | 머리 크롭 검출 | MIT | **CC-BY-NC-4.0** | **예** | **불가** | `YOLOX/DWPose` (`Apache-2.0`) 크롭으로 즉시 대체 |
| `GFPGAN v1.3` | 얼굴 초해상화 | Apache-2.0 *(StyleGAN2 NVIDIA NC + DFDNet CC BY-NC-SA 4.0)* | 동일 | **예** | **불가** | 비활성화 또는 순수 `Real-ESRGAN` (`BSD-3`) 단독 사용 |
| `ArcFace ResNet18` | 학습용 ID 손실 *(생성자 로드)* | **라이선스 미명시** | **라이선스 미명시** | 예 | **불가** | 추론 생성자에서 제거 |
| **`gsplat 1.4.0`** | **실제 사용한 3DGS 래스터라이저** | **Apache-2.0** | 해당 없음 | **예** | **가능** | Inria `diff-gaussian-rasterization`(비상업)은 **미설치·완전 배제 완료** |
| `DINOv2 ViT-L/14` / `SAM 2.1` / `BiRefNet` / `PyTorch3D` | 헤드 인코더·마스크·유틸 | Apache-2.0 / MIT / BSD-3 | Apache-2.0 / MIT | 예 | **가능** | — |

### 2.4 Track 3 — `GNM Head + Body` → Mode 2 의상 → `NVIDIA Warp XPBD` → `Cycles CUDA`

| 컴포넌트 | 역할 | 코드 라이선스 | 가중치 / 프라이어 라이선스 | 런타임 로드 | 상용 허용 | 비고 |
|---|---|---|---|---|---|---|
| `google/gnm` (`gnm-v4`, `glr-v4`, `gmr-v4`) | 3D 얼굴·체형 아바타 복원 | **Apache-2.0** | **Apache-2.0** | 예 | **가능** | `SMPL`/`SMPL-X`/`FLAME` **전혀 미사용** |
| `NVIDIA Warp` 1.20.1 (`warp-lang`) | GPU XPBD 직물 드레이프·뚫림 검사 | **Apache-2.0** | 해당 없음 | 예 | **가능** | — |
| `SAM 2.1 Hiera-Large` / `JAX 0.12.2` | 마스크·최적화기 | **Apache-2.0** | **Apache-2.0** | 예 | **가능** | — |
| `Blender bpy 5.2.6 / Cycles` | 별도 서버 렌더 프로세스 | GPL-3.0-or-later | 해당 없음 | 예 | **가능 (서버 렌더)** | 렌더 산출물(이미지/영상)은 GPL 비대상; 아바타/Warp 프로세스 분리 유지 |
| 절차적 헤어·스커트·신발·패턴 코드 | 본 프로젝트 자체 구현 | 프로젝트 코드 | 해당 없음 | 예 | **가능** | `sentfromspacevr`/`CGAL`(GPL), `nvdiffrast`/`cuBVH`(NC) **0건** |
