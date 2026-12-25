# 04. 클라우드 GPU (RunPod) + DDP 멀티 GPU & 운영 철칙

> **목적:** v2.5 클라우드 학습에서 겪은 실전 교훈을 문서화해, **1B 말리 v3 학습 시 크레딧 낭비 0원 · 중단/유실 0%**를 보장합니다.

---

## 1. 과금 누수 0원 4대 철칙
1. **GPU Pod 켜기 전(비용 0원) — HuggingFace 비공개 레포에 먼저 100% 업로드 완료:**
   - 절대로 H100을 켜둔 채 집 PC에서 `scp` / `runpodctl send`로 수 GB를 올리지 않는다!
   - 집 PC에서 `huggingface_hub`로 비공개 레포(`<HF_USER>/...`)에 업로드 완료 및 검증(100%) 확인 후에만 Pod 생성.
   - Pod 켠 직후 `HF_XET_HIGH_PERFORMANCE=1`로 데이터센터 광랜 다운로드 → 30초~2분 컷!
2. **Pod 생성 체크리스트:**
   - 리전: 가급적 미국(`US`) / 유럽(`EU`) / 일본(`JP`) — 고속 HF 다운로드.
   - 템플릿: `PyTorch 2.8+ (CUDA 12.x)`, **`On-Demand`** (Spot 금지), **`Volume Disk`** 넉넉히 확보 (1B `pretrain_stage1/train.bin` ≈ 35 GB + **`annealing/train.bin` ≈ 4 GB** + 체크포인트 ≈ 25 GB → **최소 120~140 GB**).
   - HuggingFace 비공개 레포 선업로드 시 **`pretrain_stage1/` + `annealing/` + `tokenizer.json` + N-gram 사이징 설정**을 한 번에 업로드.
3. **환경 호환 주의 (v2.5 실전 버그 교훈):**
   - Ubuntu 24.04 + Python 3.12 컨테이너에서는 `pip install --break-system-packages` 필요.
   - **`tokenizers<1.0`** 고정 설치 (`tokenizers 1.0.0`은 `trainers` API 변경으로 ImportError 발생).
4. **자동 중간 백업 + 완료/오류 시 즉시 자동 `Stop`:**
   - 비대화형 SSH 셸에는 `RUNPOD_POD_ID`가 비어 있으므로 스크립트 맨 위에 반드시:
     ```bash
     [ -f /etc/rp_environment ] && source /etc/rp_environment
     ```
   - `trap`으로 성공·실패 무관하게 종료 시 `train.log` 백업 + **`runpodctl stop pod "$RUNPOD_POD_ID"`** 실행!
   - **중간 체크포인트(예: 50억 / 100억 / 150억 / 200억 토큰마다) 가중치 전용 파일(`weights_only.pt`, Optimizer 제외 ~2.1 GB)**을 HuggingFace 비공개 레포에 자동 백업 → 크레딧 소진이나 예기치 않은 중단에도 100% 안전!
   - 다운로드 완료 후 RunPod 대시보드에서 반드시 **`Terminate`(완전 삭제)**.

---

## 2. 1B 멀티 GPU DDP (`torchrun`) 필수 구현 사항
- 1B × 150~200억 토큰은 H100 1장으로 3~4일 걸리므로, **`pretrain_v3_ddp.py`에 `torch.distributed` (DDP) 지원** 필수:
  - 실행: `torchrun --standalone --nproc_per_node=4 scripts/pretrain_v3_ddp.py ...` (H100 4장 → **약 12~18시간 컷**, 8장 → **6~9시간 컷**)
  - 각 rank가 서로 다른 시드(`seed + rank`)로 `train.bin` 배치 샘플링, `rank == 0`에서만 평가·체크포인트 저장·HF 중간 백업 수행.
  - `--compile` (`torch.compile`) + `BF16` + `Fused AdamW` + `TF32` 활성화.

---

## 3. 체크포인트 관리 원칙 (`Base` vs `SFT/DPO` 영구 분리)
- **사전학습 계보:** `mali_1b_stage1` (본 사전학습) → `mali_1b_anneal` (**Annealing 담금질, LR → 0 감쇠**) → `mali_1b_base` (**4k 확장 완료 원본**).
- **`checkpoints/mali_1b_base/`**: 사전학습 + Annealing + 4k 확장 완료 원본. **절대 덮어쓰지 않고 영구 보존.** *(경량 N-gram 기본 테이블 동봉)*
- **`checkpoints/mali_1b_sft_<버전>/`**, **`checkpoints/mali_1b_dpo_<버전>/`**: 항상 `mali_1b_base/`에서 새로 분기해 실험. *(1차 SFT 위에 2차 SFT 덧칠 지양!)*
- 새 지식 추가 시(`Continued Pre-training` 또는 `Delta N-gram`): 본체 가중치를 유지한 채 `extra_ngram.pt`를 덧붙이거나, `mali_1b_base/`에서 **새 지식 70~80% + 기존 일반 데이터 20~30% 리플레이**로 새 `mali_1b_base_v2/` 생성 후 SFT 재적용.
- **보안:** 채팅에 공유된 임시 `HF_TOKEN`은 작업 완료 후 HuggingFace Settings에서 폐기·재발급.
