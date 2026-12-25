# 🐾 말리 v3 (Mali-1B) 착수 전 마스터 청사진 (`mali_1b_blueprint`)

> **사용법:** 1B 말리 개발을 시작할 때 이 폴더의 `01`~`05` 문서를 모두 읽고, 체크리스트를 빠짐없이 반영해 토크나이저 → 데이터 빌더(`stage1` / `annealing` / `sft` / `dpo` 분리 추출 + **Hard-Stop 품질 Gate**) → DDP 본 사전학습 → **Annealing(담금질)** → 4k 확장 → 듀얼 모드 SFT → DPO → 추론 샘플러 순으로 구현합니다.

---

## 문서 목차

| 파일 | 핵심 내용 |
| :--- | :--- |
| [01_architecture_and_tokenizer.md](./01_architecture_and_tokenizer.md) | **1B Muse Glimmer + Engram 하이브리드 스펙** (`Dense + SwiGLU + Gated Attention + QK-Norm` + 자동 사이징 경량 N-gram 메모리 테이블) & **v3 특수 토큰 70개** |
| [02_data_recipe_and_filtering.md](./02_data_recipe_and_filtering.md) | **4단계 학습 파이프라인** (`본 사전학습 → Annealing → SFT → DPO`), `raw data` 단계별 분리 추출 설계, 공개 레시피 기반 비율, **원천 데이터 엄격 분리 전략**, 정제·삭제 목록 |
| [03_anti_slop_natural_dialog.md](./03_anti_slop_natural_dialog.md) | **14대 자연스러운 대화체(탈쇠맛) 규칙** (`Show, Don't Tell`, 쇠맛 7대 금지, `Anti-Sycophancy`, DPO, `Min-P + DRY + 조건부 XTC`, `Prompt Dropout`, 자연어 한 문장 감정 추적) |
| [04_cloud_ddp_and_ops_lessons.md](./04_cloud_ddp_and_ops_lessons.md) | **RunPod + DDP 멀티 GPU 운영 철칙** (과금 누수 0원, `stage1 + annealing` HF 선업로드, `tokenizers<1.0`, 자동 백업/Stop, `Base` vs `SFT/DPO` 분리 관리) |
| [05_data_extraction_and_cleaning_spec.md](./05_data_extraction_and_cleaning_spec.md) | **칼같은 데이터 추출·정제 실행 규격** (정규식 정본, `Exact + MinHash 5-gram` 중복 제거, 단계별 통과 기준표, **규모 미달 시 Hard-Stop 학습 중단 원칙**, 무작위 50줄 육안 검수) |

---

## 착수 전 최종 체크리스트
- [ ] v3 아키텍처에 **`Gated Attention` + `QK-Norm` + 데이터 기반 자동 사이징 경량 N-gram 메모리 테이블** 반영
- [ ] v3 토크나이저에 **모드 토큰 2종 + VTS `<|rx_...|>` 20종 + 예비 32종** 반영
- [ ] `raw data` 추출 시 **`pretrain_stage1` / `annealing` / `sft` / `dpo` 4개 산출물을 별도 폴더로 분리 생성**
- [ ] **4단계 학습 순서 준수:** Stage 1 본 사전학습(`~85~90%`) → **Stage 2 Annealing(`~10~15%`, LR Decay + 초고순도 + Replay `20%`)** → 4k 확장 → Stage 3 듀얼 모드 SFT → Stage 4 탈쇠맛 DPO(Tool 보호 포함)
- [ ] **`005` · `134` 등 저품질/STT 노이즈 데이터는 Annealing 및 SFT 직접 투입 금지**
- [ ] **`05` 정제 규격 및 Hard-Stop Gate 통과:** 정규식 정제 + MinHash 중복 제거 + 무작위 50줄 육안 검수(오염 `≤ 4%`) + **목표 규모 미달 시 학습 중단 후 추가 수집**
- [ ] SFT에서 **`Show, Don't Tell` + `Prompt Dropout` + 쇠맛 7대 금지 + 12자 미만 극단문 필터링** 적용 (`<mood>` 태그 미사용)
- [ ] `Base`(Stage 1+2+4k 확장) 체크포인트 영구 보존 후, `SFT` / `DPO`는 항상 `Base`에서 새로 분기
- [ ] 추론기(`chat` / 런타임)에 **`Min-P + DRY(이전 턴 포함)` + (1B 이상 조건부) `XTC`** 샘플러 및 `skip_special_tokens=True` TTS 분리 적용
