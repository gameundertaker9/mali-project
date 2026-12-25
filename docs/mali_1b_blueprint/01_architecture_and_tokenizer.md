# 01. 말리 v3 (1B) 아키텍처 & 특수 토큰 설계

## 1. 모델 아키텍처 목표 (`~1.05B` Muse Glimmer + Engram 하이브리드 스타일)
- **구조:** Dense Causal Transformer (`RoPE`, `RMSNorm`, `SwiGLU`, `GQA`, **`Gated Attention`**, **`QK-Norm`**, **Weight Tying** + **경량 N-gram 메모리 테이블**)
  - **Muse Glimmer 핵심 도입:** 모든 어텐션 출력에 **시그모이드 게이트(`Gated Attention`)** + **`QK-Norm`**을 적용해 대화 톤의 부드러움과 멀티턴 안정성 확보 *(4K 컨텍스트이므로 SWA/NoPE 대신 전층 Global GQA 유지)*
  - **Qwen4 / Engram 핵심 도입:** 앞단 레이어(1~2층)에 데이터 기반 자동 사이징 **경량 N-gram 메모리 테이블** 부착 *(3번 섹션 참조)*
- **권장 하이퍼파라미터:**
  - `dim = 2048` (0.34B의 `1024` 대비 2배 → 지식 서랍 간섭 대폭 감소)
  - `n_layers = 18` (Aspect Ratio `2048 / 18 ≈ 114`, Meta `Llama-3.2-1B`의 16층과 유사한 검증된 비율)
  - `n_heads = 16`, `n_kv_heads = 4` (GQA 4:1 — 4k 컨텍스트 KV Cache 메모리 절감)
  - `ffn_dim = 5632` (`SwiGLU`, 약 `2.75 × dim`)
  - `vocab_size = 48,000` (한국어·영/일·코드 균형 Byte-level BPE, **Weight Tying**으로 임베딩/LM Head 공유)
  - `max_seq_len = 2,048 → 4,096` (사전학습 2k, 마지막 컨텍스트 확장 4k, `rope_theta = 200,000`)
- **집 RTX 3090 추론 예상:** BF16 기준 VRAM **`~2.2 GB`**, 속도 **`80~120 tok/s`** (OBS·Live2D·TTS·게임 동시 실행 가능)

---

## 2. v3 토크나이저 특수 토큰 전체 설계 (총 70개)

> **핵심 원칙:** 표정·행동 제어와 `on_air`/`off_air` 모드를 일반 텍스트(`[Joy]`)가 아닌 **전용 1토큰 특수 토큰**으로 분리합니다.
> - **장점 1:** 대괄호 깨짐(`[Jo`) 오류 **0%**
> - **장점 2:** TTS 전송 시 `tok.decode(ids, skip_special_tokens=True)` 한 줄로 감정 태그가 **100% 자동 증발** (TTS 오독 0%)
> - **장점 3:** 모델 내부에서 대사 문체와 제어 신호가 깔끔히 분리되어 쇠맛 감소

### ① 기본 제어 & 대화 · 도구 · RAG (기존 16개 유지)
```text
<|pad|>, <|bos|>, <|eos|>, <|unk|>
<|system|>, <|user|>, <|assistant|>, <|end|>
<|tool_call|>, <|/tool_call|>, <|tool_response|>, <|/tool_response|>
<|rag_context|>, <|/rag_context|>, <|think|>, <|/think|>
```

### ② 듀얼 모드 스위치 토큰 (신규 2개)
```text
<|mode:on_air|>    # 방송 중 스트리머 모드 (레시피 A)
<|mode:off_air|>   # 방송 종료 거침없는 친구·시청자 모드 (레시피 C)
```

### ③ 표정 · 행동 제어 전용 토큰 (신규 20개 — 외부 표정·모션 연동 규격)
- **표정 8종:**
  ```text
  <|rx_neutral|>, <|rx_joy|>, <|rx_sparkle|>, <|rx_blush|>,
  <|rx_heart_eyes|>, <|rx_sweat|>, <|rx_tears|>, <|rx_disdain|>
  ```
- **행동(모션) 12종:**
  ```text
  <|rx_head_nod_yes|>, <|rx_head_shake_no|>, <|rx_look_around|>, <|rx_body_sway|>,
  <|rx_shy_away|>, <|rx_fear_freeze|>, <|rx_happy_squint|>, <|rx_wink|>,
  <|rx_smiling_eyes|>, <|rx_skeptical_half_lid|>, <|rx_yawn|>, <|rx_center_pose|>
  ```
- **출력 규칙:** 감정이 유지되는 1~2문장은 한 토큰으로 묶고, **감정/행동이 바뀔 때만** 새 `<|rx_...|>` 토큰을 열어 호흡을 자연스럽게 유지.
  - 예: `<|assistant|><|rx_disdain|>뭐래ㅋㅋ 자뻑 심한 거 봐라!<|rx_blush|>근데 가끔 센스 있게 말할 땐 살짝 설렐 뻔하긴 했어!<|end|>`

### ④ 미래 확장용 예비 슬롯 (신규 32개 — Llama 3 방식)
```text
<|reserved_0|> ~ <|reserved_31|>
```
- 나중에 새 기능(예: 화면 관찰 `<|vision|>`, 음악/효과음 트리거 등)이 생겨도 **모델 임베딩을 뜯어고치지 않고 즉시 할당** 가능.

---

## 3. 조건부 N-gram 메모리 테이블 (경량 Engram / Qwen4 방식)

> **핵심 원리:** 암기(고유명사·관용어·게임/인방 밈·고정 표현)는 **N-gram 메모리 표**에 맡기고, 본체 트랜스포머(1B)는 **대화 맥락 파악과 심화 추론**에만 집중하게 분리하는 검증된 아키텍처.

### ① 동작 방식 (모든 토큰 위치에서 슬라이딩 조회 → 초반 레이어 주입)
- **조회 위치:** 문장의 처음·중간·끝 상관없이 **모든 토큰 위치 `t`**에서 직전 `2-gram (t-1, t)`과 `3-gram (t-2, t-1, t)`을 `O(1)` 속도로 조회.
- **게이팅(Gated Fusion):** 조회된 N-gram 벡터를 무조건 더하지 않고, 현재 문맥(`hidden_state`)과 비교하는 시그모이드 게이트를 통과시켜 **맥락에 맞으면 반영, 안 맞으면 0으로 무시**.
- **주입 층(Layer 1~2):** 신경망의 **초반 레이어(1~2층)**에서 잔차(Residual)로 주입해, 상위 레이어(3~18층)가 이미 단어/숙어의 의미를 파악한 상태에서 추론에 집중하도록 설계.

### ② 사전학습 데이터 기반 자동 사이징 (과적합 방지)
- 사전학습 토큰(`train.bin`)을 1회 스캔해 **최소 `k`회(예: 10회 이상) 반복 등장한 유의미한 2-gram / 3-gram 고유 개수(`N_freq`)**를 자동 산출.
- **테이블 규모 결정 공식:**
  - 권장 행 수 `M = min(N_freq × 1.3 (가장 가까운 소수), 본체 파라미터의 25~50% 상한)`
  - *(예: 1B 본체 기준 `0.25B ~ 0.5B` 규모, 벡터 차원 `d_ng = 256~512` → `dim=2048` 투영)*
  - 1B 소형 규모에서는 해시 테이블 대신 빈도 상위 `M`개만 정확 매핑하는 **충돌 0% Top-K Exact Table**도 선택 가능.
- **런타임/학습 효율:**
  - **학습(H100 80GB):** 1B 본체 + 0.3~0.5B N-gram 테이블은 80GB VRAM에 여유롭게 수용.
  - **로컬 추론(RTX 3090):** 단순 인덱스 조회이므로 필요 시 테이블만 **시스템 RAM으로 오프로딩** 가능하며 연산 속도(FLOPs) 손실이 거의 없음.
