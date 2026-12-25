# 🐾 말리 프로젝트 (Mali Project — v0.2 / 0.34B)

개인 단위로 처음부터 직접 설계·사전학습·컨텍스트 확장·SFT·DPO·평가·웹 UI까지 구축한 **스트리머 컨셉의 한국어 실험용 LLM (`342M`)** 프로젝트입니다.

> 외부 대형 모델을 파인튜닝하지 않고 **토크나이저·아키텍처·학습 파이프라인·샘플러·테스트 UI를 처음부터 직접 구현**하며 진행한 개인 연구·실험 기록과, 차기 **말리 v3 (1B) 설계 청사진**을 정리한 저장소입니다.

> **안내:** 개인 연구·기록용 프로젝트입니다. 작성자 허가 없이 본 저장소의 코드·문서·모델 파일을 **다른 곳에 복제·재배포·활용하지 말아 주세요.** (`All Rights Reserved`, [LICENSE](./LICENSE))

---

## 1. 프로젝트 개요

- **형태:** 개인 단위(1인) 독립 프로젝트
- **목표:** 로컬 환경(`RTX 3090 24GB`)에서 구동 가능한 **스트리머 컨셉의 실험용 LLM** 구축 (자연스러운 반말 티키타카, Tool Calling, RAG 기억 연결, `ON_AIR / OFF_AIR` 듀얼 모드)
- **현재 버전:** `Mali v0.2` (`342.28M` Dense Llama, `4,096` 컨텍스트)
- **다음 목표:** `0.34B` 실전 검증에서 확인한 한계와 교훈을 반영한 **`Mali v3 (1B)`** (`Muse Glimmer` + `Engram N-gram` 하이브리드 + 4단계 학습 파이프라인)

---

## 2. 모델 아키텍처 (`342.28M`)

- **구조:** Dense Causal Transformer (`RoPE`, `RMSNorm`, `SwiGLU`, `GQA`, `Weight Tying`) — `src/model.py`
- **하이퍼파라미터:**
  - `dim = 1024`, `n_layers = 26`, `n_heads = 16`, `n_kv_heads = 4` (GQA 4:1)
  - `hidden_dim = 2816` (`SwiGLU`)
  - `vocab_size = 48,000` (커스텀 Byte-level BPE — `src/tokenizer.py`)
  - `max_seq_len = 1,024 → 4,096` (`rope_theta = 200,000` 컨텍스트 확장)
- **학습 환경:**
  - 로컬: `RTX 3090 24GB` (`BF16`, `Gradient Checkpointing`, GPU 78°C 쿨링 보호)
  - 클라우드: `RunPod H100 80GB` (HuggingFace 비공개 레포 선업로드 + 자동 백업/중지)

---

## 3. 버전 계보 및 학습·평가 결과

### 체크포인트 진화 요약 (`Base`와 `SFT/DPO` 분리 관리)

| 단계 | 체크포인트 | 핵심 변경 내용 | 주요 지표 |
| :--- | :--- | :--- | :--- |
| **v2 Base (1K)** | `v2_pretrain` | ~15억 토큰 사전학습 (로컬 RTX 3090, ~27h) | `val_loss = 2.5678` |
| **v2 Base (4K)** | `v2_pretrain_4k` | `1K → 4K` 컨텍스트 확장 (1,200 steps) | `val_loss = 2.5478` |
| **v2 SFT 1·2차** | `v2_sft` → `v2_sft_r2` | 정체성·Tool·RAG·안전성·누출 방어 SFT | `23/31 (74.2%)` → **`34/37 (91.9%)`** (`unseen 4/6`) |
| **v2.5 Base (1K)** | `v25_pretrain` | **RunPod H100** Continued Pre-training (+30억 토큰, 한 69.4% + 영 11.9% + 일 8.5% + 코드 10.2%) | `val_loss = 2.3468` |
| **v2.5 Base (4K)** | **`v25_pretrain_4k`** | `4K` 확장 완료 **(영구 보존 Base)** | **`val_loss = 2.3346`** (`-0.213` vs v2) |
| **v2.5 SFT v3 r2** | `v25_sft_v3_r2` | 기능 벤치마크 특화 SFT (16,086건) | **`35/37 (94.6%)`**, **`unseen 5/6 (83.3%)`** |
| **듀얼 모드 실험** | `v25_sft_dual` | `ON_AIR` / `OFF_AIR` + 표정/모션 태그 실험 | `val_loss = 2.0742` *(상태 설명 문구 다수 발생)* |
| **자연화 v1** | `v25_sft_natural_dpo` | 탈쇠맛 1~13번 규칙 + DPO (`XTC=0.3`) | SFT `3.2801` / DPO `win 84.3%` *(상태설명·쇠맛 0%)* |
| **자연화 v2** | `v25_sft_natural_v2_dpo` | `<mood>` 태그 제거, 12자 미만 단답 필터, `XTC=0` | SFT `3.2518` / DPO `win 86.2%` *(Tool 0/2 풀림)* |
| **자연화 v3 (최신)** | **`v25_sft_natural_v3_dpo`** | **데이터 고순도 재정제 + Tool 보호 DPO** | SFT **`2.4674`** / DPO **`win 86.0%` (`+1.3032`)**, **Tool `2/2` 복구** |

### 자연화 개선 전(`v2`) vs 후(`v3`) 비교

| 항목 | `v25_sft_natural_v2_dpo` | `v25_sft_natural_v3_dpo` |
| :--- | :---: | :---: |
| SFT `val_loss` | `3.2518` | **`2.4674` (`-0.7844`)** |
| DPO `win_rate` / `margin` | `86.2%` / `+1.2099` | **`86.0%` / `+1.3032`** |
| 상태 설명 문구 (`방송 중이니까/꺼졌으니까`) | `0%` | **`0%`** |
| AI 쇠맛 금지어 (`둘 다 장단점` 등) | `0%` | **`0%`** |
| Tool Calling 유지 (`search_web`, `switch_obs_scene`) | `0 / 2` | **`2 / 2` (100%)** |
| 평균 응답 길이 | `31.5자` | **`35.1자`** |

### 공식 69문항 벤치마크 실측 결과 (`mali_v0.2_bf16.pt`, `107회` 실행)

| 지표 | 결과 | 비고 |
| :--- | :---: | :--- |
| **전체 자동 통과 (`69문항`)** | **`36 / 69` (52.2%)** | `0.34B` 핵심(`core`) **`32 / 46` (69.6%)** |
| **`P-CHAT` 반복 루프 (`[LOOP]`)** | **`0 / 68` (0.0%)** | `DRY(window=256 이전 턴 포함)` 통과 |
| **상태 설명 (`[STATE-NARR]`) / 누출 (`[LEAK]`)** | **`0건` / `0건`** | 전 실행 `107회` 기준 |
| **Tool Calling 8종 / `OFF_AIR` 친구 모드** | **`8/8 (100%)` / `4/4 (100%)`** | 3턴 연속 멀티턴 3/3 문맥 유지 |
| **RAG + `<\|think\|>` / 범용 추론 `D`** | `1/4 (25.0%)` / `0/7 (0.0%)` | `0.34B` 체급 한계 (수동 검수 메모 참조) |

- **벤치마크 문서:** [docs/MALI_EVAL_BENCHMARK.md](./docs/MALI_EVAL_BENCHMARK.md) · [테스트 목록 JSONL](./docs/mali_eval_suite.jsonl) · [실측 리포트](./docs/MALI_V02_EVAL_REPORT.md) · [실행 스크립트](./scripts/eval_mali_benchmark.py)

---

## 4. 특수 토큰 16종 및 지원 기능

| 분류 | 특수 토큰 | 역할 |
| :--- | :--- | :--- |
| **제어 (4)** | `<\|pad\|>`, `<\|bos\|>`, `<\|eos\|>`, `<\|unk\|>` | 패딩, 시작, 사전학습 문서 구분, 미등록 토큰 |
| **대화 턴 (4)** | `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|end\|>` | 역할 구분 및 발화 종료 (`assistant` 구간만 Loss 계산) |
| **도구 호출 (4)** | `<\|tool_call\|>`, `<\|/tool_call\|>`, `<\|tool_response\|>`, `<\|/tool_response\|>` | JSON 기반 8종 도구 호출 및 결과 주입 |
| **RAG / 사고 (4)** | `<\|rag_context\|>`, `<\|/rag_context\|>`, `<\|think\|>`, `<\|/think\|>` | 외부 기억 주입 → 관련성 판단 → 답변 |

- **지원 도구 8종:** `search_web`, `set_avatar_props`, `switch_obs_scene`, `update_viewer_notes`, `update_acquaintance_notes`, `update_internal_goal`, `sleep_after_speech`, `set_vts_layout`
- **듀얼 모드:** `ON_AIR` (스트리머 컨셉) / `OFF_AIR` (허물없는 친구·시청자 컨셉)
- **안전 정책:** 특정 대상 욕설·패드립·혐오·비방·범죄·자해·타 스트리머 명단 및 크루 차단

---

## 5. 사용 데이터 목록

원본 데이터 및 학습용 빌드 산출물은 용량·라이선스 문제로 본 저장소에 포함되지 않으며, 아래 공개·자체 데이터셋을 조합해 사용했습니다.

- **사전학습 (한국어 웹·지식·구어체):**
  - AI-Hub `030` 웹데이터, `001 / 030` 방송 콘텐츠 대화체, `023` 방송 대본
  - AI-Hub `009 / 010 / 011 / 141` 멀티세션 대화, `020` 주제별 일상 대화, `012 / 024 / 297` SNS 대화, `160` 문화·게임 용어, `일반상식 (SQuAD)`
  - HuggingFace `KOREAN-WEBTEXT`, 한국어 위키피디아, 나무위키 정제 데이터 및 메타 허브(`게임`, `모에`, `인터넷`, `인터넷 창작물`)
- **사전학습 (다국어·코드):**
  - 영어 위키피디아, `TinyStories`, 일본어 위키피디아
  - AI-Hub `027` 한↔일 구어체, `12` 한↔영 말뭉치, 한국어-일본어 번역 말뭉치
  - `codeparrot-clean` 소스코드
- **추론·질의응답 참고:**
  - `KULLM v2`, `KoAlpaca v1.1a`, `OpenOrca-KO`, `KOpen-platypus`, `Ko-Safe-Conv`, `Ko-UltraFeedback-DPO`
- **SFT / DPO (페르소나·기능):**
  - 정제된 AI-Hub 반말 멀티턴 대화 (`012`, `020`, `024`, `297`)
  - 자체 제작 말리 캐릭터 페르소나 대화 및 선호도(DPO) 데이터, Tool Calling 8종·RAG·안전 거절·모드 대비 예시

---

## 6. 탈쇠맛 대화 품질 개선 & 현대식 샘플러

- **적용 규칙 (`docs/mali_1b_blueprint/03_anti_slop_natural_dialog.md`):** `Show, Don't Tell`, 쇠맛 7대 금지 패턴 필터, 문장 길이 다양화(12자 미만 극단문 필터), 멀티턴 50%+, `Anti-Sycophancy`, `Prompt Dropout (25%)`, 탈쇠맛 DPO 1 Epoch
- **현대식 샘플러:** `Temperature (0.55) + Min-P (0.08) + DRY (이전 턴 256토큰 포함 n-gram 반복 억제)` *(0.34B에서는 `XTC`가 문장 붕괴를 유발해 기본값 `0.0` 적용, 1B+ 조건부 사용)*
- **자동 쇠맛 프로파일러:** 상태 설명 문구율·금지어 출현율·응답 길이 다양성·2/3-gram 반복률 자동 집계

---

## 7. 모델 다운로드 & 로컬 대화 테스트 웹 UI 실행

### ① 모델 파일 받기 (`GitHub Releases`)
GitHub 일반 저장소 파일 크기 제한(`100 MB`)을 피하기 위해, 최종 추론용 모델 파일은 우측 **`Releases` (`v0.2`)**에 첨부되어 있습니다.

1. 저장소 우측 **Releases → `v0.2`**에서 아래 2개 파일을 다운로드합니다.
   - `mali_v0.2_bf16.pt` (`746.7 MiB`, `bfloat16` 추론용 가중치)
   - `tokenizer.json` (`3.65 MiB`, 커스텀 48K BPE 토크나이저)
2. 프로젝트 폴더에 아래 위치로 배치합니다.
   ```text
   checkpoints/v25_sft_natural_v3_dpo/best.pt   ← mali_v0.2_bf16.pt 이름 변경 후 배치
   data/v2/tokenizer.json                       ← tokenizer.json 배치
   ```
   *(또는 실행 시 `--ckpt <경로> --tokenizer <경로>` 인자로 직접 지정 가능)*

### ② 웹 UI 실행
별도 웹 프레임워크 설치 없이 Python 표준 라이브러리 + PyTorch만으로 실행됩니다.

```powershell
# 원클릭 실행 (Windows)
start_mali_chat.bat

# 또는 직접 실행
python scripts/mali_chat_ui.py --open
```

- **지원 기능:** 체크포인트 실시간 전환, `ON_AIR / OFF_AIR` 토글, 이전 턴 기분 한 문장 입력, RAG 기억 주입, `Temperature / Min-P / DRY / XTC` 슬라이더, `<|tool_call|>` / `<|think|>` 배지 표시, 다시 생성 / 대화 초기화

---

## 8. 프로젝트 폴더 구조

```text
├── src/
│   ├── env_setup.py
│   ├── model.py                  # Dense Llama (RoPE, RMSNorm, SwiGLU, GQA)
│   └── tokenizer.py              # 커스텀 48K BPE 토크나이저 (특수 토큰 16종)
├── scripts/
│   ├── train_tokenizer_v2.py     # 커스텀 BPE 토크나이저 학습
│   ├── pretrain_v2.py            # 사전학습 / Continued Pre-training (--compile, 온도 보호)
│   ├── extend_context_v2.py      # 1K -> 4K 컨텍스트 확장
│   ├── sft_v2.py                 # Assistant 마스킹 SFT 학습
│   ├── mali_chat_ui.py           # 로컬 웹 채팅 테스트 UI
│   └── eval_mali_benchmark.py    # 69문항 공식 벤치마크 실행·자동 채점기
├── docs/
│   ├── MALI_EVAL_BENCHMARK.md    # 공식 평가 양식 및 기준 (69문항)
│   ├── mali_eval_suite.jsonl     # 자동 실행용 테스트 목록 (JSONL)
│   ├── MALI_V02_EVAL_REPORT.md   # v0.2 BF16 공식 벤치마크 실측 리포트
│   ├── mali_v02_eval_results.json # 벤치마크 원본 JSON 결과
│   └── mali_1b_blueprint/        # 차기 말리 v3 (1B) 설계 청사진 (00~05)
└── start_mali_chat.bat           # 웹 UI 원클릭 실행 배치
```

---

## 9. 0.34B 실전 한계 및 차기 말리 v3 (1B) 청사진

### 확인된 0.34B 체급 한계
- 학습 패턴 내 질문·Tool·RAG·정체성은 안정적으로 수행하지만, 자유 멀티턴 대화에서 기초 추론·어휘력 한계(환각 단어, 문맥 이탈)가 존재함
- `XTC`는 0.34B에서 문장 붕괴를 유발하며, `<mood>` 태그는 소량 투입 시 단어 에코 현상이 발생함

### 말리 v3 (1B) 설계 확정안 (`docs/mali_1b_blueprint/`)
- **아키텍처 (`01`):** `~1.05B` **`Muse Glimmer` + `Engram` 하이브리드** (`dim=2048`, `18층`, `GQA 16/4`, `SwiGLU`, **`Gated Attention`**, **`QK-Norm`**, 데이터 빈도 기반 자동 사이징 **경량 N-gram 메모리 테이블 `0.25~0.5B`**) + 특수 토큰 `70개`(표정·모션 제어 20종 + 예비 32슬롯)
- **4단계 학습 파이프라인 (`02`):** `Stage 1 본 사전학습 (130~170억 tok)` → **`Stage 2 Annealing (15~20억 tok, LR→0, Replay 20%)`** → `4K 확장 (Base 영구 보존)` → `Stage 3 듀얼 모드 SFT` → `Stage 4 탈쇠맛 + Tool 보호 DPO`
- **데이터 정제 실행 규격 (`05`):** 정규식 정본, `Exact + MinHash 5-gram` 중복 제거, `FineWeb-Edu` / `AlpaGasus` / `Tülu 3` 품질 채점 게이트, **규모 미달 시 `Hard-Stop` 학습 중단 원칙**, 무작위 50줄 육안 검수

---

## 10. 보안 및 사용 제한 (`All Rights Reserved`)
- 본 저장소는 **개인 단위 연구·실험 기록용**이며, 오픈소스 라이선스가 아닙니다. ([LICENSE](./LICENSE))
- 작성자의 사전 허가 없이 본 저장소의 **코드·문서·설계 청사진 및 Release 모델 파일(`mali_v0.2_bf16.pt`, `tokenizer.json`)을 다른 프로젝트나 외부 서비스·재학습·상업적/비상업적 용도로 무단 복제·수정·재배포·사용하지 말아 주세요.**
- 본 저장소에는 작업 코드·문서·청사진만 포함되며, 학습 데이터(`data/`), 인증 파일(`.env`), 대용량 아카이브(`.tar`)는 포함되지 않습니다.
- 원천 데이터셋의 개별 권리 및 라이선스는 각 원천 제공처에 귀속됩니다.
