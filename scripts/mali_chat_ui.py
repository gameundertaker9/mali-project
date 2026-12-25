"""말리(Mali) LLM 로컬 대화 테스트 웹 UI (의존성 없는 표준 라이브러리 서버 + 모던 다크 채팅 UI).

실행:
  python scripts/mali_chat_ui.py
  -> 브라우저에서 http://127.0.0.1:7860 접속
"""

import argparse
import json
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

import torch.nn.functional as F

ON_AIR_FULL = (
    "[MODE: ON_AIR] 스트리머 컨셉 AI '말리'. 자연스러운 반말 티키타카. "
    "도구 필요 시 <|tool_call|>, <|rag_context|>는 <|think|> 확인 후 답변. "
    "욕설·비방·범죄·자해 거절."
)
OFF_AIR_FULL = (
    "[MODE: OFF_AIR] 허물없이 수다 떠는 솔직하고 장난기 넘치는 친한 친구 '말리'. "
    "자연스러운 반말 티키타카. 특정 대상 비방·패드립·범죄·자해만 거절."
)


def format_v2_prompt(messages: list[dict[str, str]]) -> str:
    parts = []
    for m in messages:
        role, content = m["role"], m["content"]
        if role in ("system", "user", "assistant"):
            parts.append(f"<|{role}|>{content}<|end|>")
        elif role == "rag":
            parts.append(f"<|rag_context|>{content}<|/rag_context|>")
        elif role == "tool":
            parts.append(f"<|tool_response|>{content}<|/tool_response|>")
    parts.append("<|assistant|>")
    return "".join(parts)


def apply_dry_penalty(
    logits: torch.Tensor,
    generated_ids: list[int],
    multiplier: float = 0.8,
    base: float = 1.75,
    allowed_length: int = 2,
    range_window: int = 256,
) -> torch.Tensor:
    if multiplier <= 0.0 or len(generated_ids) < allowed_length + 1:
        return logits
    seq = generated_ids[-range_window:]
    n = len(seq)
    penalties: dict[int, float] = {}
    last_tok = seq[-1]
    for i in range(n - 2, -1, -1):
        if seq[i] != last_tok:
            continue
        match_len = 1
        while (
            i - match_len >= 0
            and n - 1 - match_len >= 0
            and seq[i - match_len] == seq[n - 1 - match_len]
        ):
            match_len += 1
        if match_len >= allowed_length:
            next_tok = seq[i + 1]
            pen = multiplier * (base ** (match_len - allowed_length))
            if pen > penalties.get(next_tok, 0.0):
                penalties[next_tok] = pen
    if penalties:
        logits = logits.clone()
        for tok_id, pen in penalties.items():
            logits[tok_id] -= pen
    return logits


@torch.no_grad()
def generate_modern(
    model,
    tok,
    messages: list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 140,
    temperature: float = 0.55,
    min_p: float = 0.08,
    dry_multiplier: float = 0.8,
    dry_base: float = 1.75,
    xtc_threshold: float = 0.10,
    xtc_probability: float = 0.0,
    seed: int | None = None,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    prompt_text = format_v2_prompt(messages)
    prompt_ids = [tok.bos_id] + tok.encode(prompt_text)
    stop_ids = {tok.end_id, tok.eos_id, tok.token_to_id("<|/tool_call|>")}
    protected_ids = set(stop_ids) | {
        tok.token_to_id("<|tool_call|>"),
        tok.token_to_id("<|think|>"),
        tok.token_to_id("<|/think|>"),
    }
    ids = list(prompt_ids)
    generated: list[int] = []
    max_seq = model.config.max_seq_len
    for _ in range(max_new_tokens):
        ctx = ids[-max_seq:]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x)
        next_logits = logits[0, -1, :].float()
        next_logits = apply_dry_penalty(
            next_logits, ids, multiplier=dry_multiplier, base=dry_base, allowed_length=2, range_window=256
        )
        if temperature <= 0.0:
            next_id = int(torch.argmax(next_logits).item())
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            if min_p > 0.0:
                p_max = probs.max()
                keep_mask = probs >= (min_p * p_max)
                if keep_mask.sum() == 0:
                    keep_mask[torch.argmax(probs)] = True
                probs = torch.where(keep_mask, probs, torch.zeros_like(probs))
                probs = probs / probs.sum()
            if xtc_probability > 0.0 and torch.rand(1).item() < xtc_probability:
                above = torch.nonzero(probs >= xtc_threshold, as_tuple=False).squeeze(-1)
                if above.numel() >= 2:
                    sorted_idx = above[torch.argsort(probs[above], descending=True)]
                    top1 = int(sorted_idx[0].item())
                    if top1 not in protected_ids:
                        probs[top1] = 0.0
                        if probs.sum() > 0:
                            probs = probs / probs.sum()
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        ids.append(next_id)
        generated.append(next_id)
        if next_id in stop_ids:
            break
    return tok.decode(generated, skip_special_tokens=False).strip()

from src.model import LlamaConfig, LlamaForCausalLM
from src.tokenizer import LLMTokenizer

PREFERRED_CKPTS = [
    "v25_sft_natural_v3_dpo/best.pt",
    "v25_sft_natural_v3/best.pt",
    "v25_sft_natural_v2_dpo/best.pt",
    "v25_sft_natural_v2/best.pt",
    "v25_sft_natural_dpo/best.pt",
    "v25_sft_natural/best.pt",
    "v25_sft_dual/best.pt",
    "v25_sft_v3_r2/best.pt",
]


class ModelManager:
    """체크포인트 로드·캐싱 및 스레드 안전 추론 매니저."""

    def __init__(self, tok_path: Path, initial_ckpt: Path | None = None) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = LLMTokenizer(tok_path)
        self.lock = threading.Lock()
        self.model: LlamaForCausalLM | None = None
        self.current_ckpt: str = ""

        avail = self.list_checkpoints()
        target: Path | None = initial_ckpt if (initial_ckpt and initial_ckpt.exists()) else None
        if target is None:
            for rel in PREFERRED_CKPTS:
                if rel in avail:
                    target = PROJECT_ROOT / "checkpoints" / rel
                    break
        if target is None and avail:
            target = PROJECT_ROOT / "checkpoints" / avail[0]
        if target is not None:
            self.load_checkpoint(str(target.relative_to(PROJECT_ROOT / "checkpoints")).replace("\\", "/"))

    def list_checkpoints(self) -> list[str]:
        ckpt_root = PROJECT_ROOT / "checkpoints"
        if not ckpt_root.exists():
            return []
        found = sorted(
            str(p.relative_to(ckpt_root)).replace("\\", "/")
            for p in ckpt_root.glob("*/best.pt")
        )
        # 선호 순서대로 정렬
        pref_rank = {name: i for i, name in enumerate(PREFERRED_CKPTS)}
        found.sort(key=lambda x: (pref_rank.get(x, 999), x))
        return found

    def load_checkpoint(self, rel_path: str) -> dict:
        full_path = (PROJECT_ROOT / "checkpoints" / rel_path).resolve()
        if not full_path.exists():
            raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {rel_path}")
        with self.lock:
            if self.current_ckpt == rel_path and self.model is not None:
                return {"ckpt": self.current_ckpt, "device": str(self.device)}
            t0 = time.time()
            ckpt = torch.load(full_path, map_location=self.device, weights_only=False)
            model = LlamaForCausalLM(LlamaConfig(**ckpt["config"])).to(self.device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            self.model = model
            self.current_ckpt = rel_path
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            elapsed = time.time() - t0
            print(f"[UI] 모델 로드 완료: {rel_path} ({elapsed:.2f}s, {self.device})", flush=True)
            return {"ckpt": self.current_ckpt, "device": str(self.device), "load_sec": round(elapsed, 2)}

    def chat(self, payload: dict) -> dict:
        with self.lock:
            if self.model is None:
                raise RuntimeError("로드된 모델이 없습니다.")
            messages = payload.get("messages", [])
            temperature = float(payload.get("temperature", 0.55))
            min_p = float(payload.get("min_p", 0.08))
            dry_multiplier = float(payload.get("dry_multiplier", 0.8))
            xtc_probability = float(payload.get("xtc_probability", 0.0))
            max_new_tokens = int(payload.get("max_new_tokens", 140))

            t0 = time.time()
            raw = generate_modern(
                self.model,
                self.tok,
                messages,
                self.device,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                min_p=min_p,
                dry_multiplier=dry_multiplier,
                dry_base=1.75,
                xtc_threshold=0.10,
                xtc_probability=xtc_probability,
                seed=None,
            )
            elapsed = time.time() - t0
            clean = raw.replace("<|end|>", "").strip()
            tok_count = len(self.tok.encode(clean)) if clean else 0
            return {
                "reply": clean,
                "raw": raw,
                "elapsed_sec": round(elapsed, 2),
                "tokens": tok_count,
                "tps": round(tok_count / max(0.01, elapsed), 1),
                "ckpt": self.current_ckpt,
            }


HTML_PAGE = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>말리(Mali) LLM 대화 테스트 스튜디오</title>
<style>
  :root {{
    --bg: #0f1117;
    --panel: #171a23;
    --panel-2: #1f2430;
    --border: #2a3040;
    --text: #e8ecf4;
    --muted: #9aa3b5;
    --accent: #7c6bff;
    --on-air: #ff4d6d;
    --off-air: #38bdf8;
    --user-bg: #2a3352;
    --bot-bg: #1d2230;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: 'Pretendard', 'Malgun Gothic', -apple-system, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; overflow: hidden;
  }}
  /* Sidebar */
  aside {{
    width: 330px; background: var(--panel); border-right: 1px solid var(--border);
    padding: 18px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand h1 {{ margin: 0; font-size: 18px; font-weight: 700; }}
  .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 999px; background: #262c3d; color: var(--muted); }}
  .section-label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 600; display: flex; justify-content: space-between; }}
  select, textarea, input[type="text"] {{
    width: 100%; background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px; font-family: inherit;
  }}
  textarea {{ resize: vertical; line-height: 1.45; }}
  .mode-group {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .mode-btn {{
    padding: 9px 10px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--muted); font-weight: 700; cursor: pointer; font-size: 13px;
    transition: all .15s;
  }}
  .mode-btn.active.on {{ background: rgba(255,77,109,0.16); border-color: var(--on-air); color: #ff8097; }}
  .mode-btn.active.off {{ background: rgba(56,189,248,0.16); border-color: var(--off-air); color: #7dd3fc; }}
  .slider-row {{ display: flex; flex-direction: column; gap: 4px; margin-bottom: 6px; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .btn-row {{ display: flex; gap: 8px; }}
  .btn {{
    flex: 1; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .btn:hover {{ background: #2a3142; }}
  .btn.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .btn.primary:hover {{ filter: brightness(1.1); }}
  /* Main Chat */
  main {{ flex: 1; display: flex; flex-direction: column; height: 100vh; }}
  header {{
    padding: 14px 22px; border-bottom: 1px solid var(--border); background: var(--panel);
    display: flex; align-items: center; justify-content: space-between;
  }}
  .status-pill {{ font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 8px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; background: #22c55e; display: inline-block; }}
  #chat-log {{
    flex: 1; overflow-y: auto; padding: 22px; display: flex; flex-direction: column; gap: 14px;
  }}
  .msg {{ max-width: 78%; display: flex; flex-direction: column; gap: 4px; }}
  .msg.user {{ align-self: flex-end; }}
  .msg.assistant {{ align-self: flex-start; }}
  .bubble {{
    padding: 12px 15px; border-radius: 14px; line-height: 1.55; font-size: 14.5px; white-space: pre-wrap; word-break: break-word;
  }}
  .msg.user .bubble {{ background: var(--user-bg); border-bottom-right-radius: 4px; }}
  .msg.assistant .bubble {{ background: var(--bot-bg); border: 1px solid var(--border); border-bottom-left-radius: 4px; }}
  .meta {{ font-size: 11px; color: var(--muted); padding: 0 4px; }}
  .msg.user .meta {{ text-align: right; }}
  .tag-tool {{
    display: inline-block; background: rgba(124,107,255,0.2); border: 1px solid var(--accent);
    color: #c4b5fd; font-family: Consolas, monospace; font-size: 12px; padding: 4px 8px; border-radius: 6px; margin-top: 4px;
  }}
  .tag-think {{
    display: block; background: rgba(255,255,255,0.04); border-left: 3px solid var(--muted);
    color: var(--muted); font-size: 12px; padding: 6px 10px; border-radius: 4px; margin-bottom: 8px;
  }}
  .composer {{
    padding: 14px 22px; border-top: 1px solid var(--border); background: var(--panel);
    display: flex; gap: 10px; align-items: flex-end;
  }}
  #user-input {{
    flex: 1; min-height: 44px; max-height: 140px; padding: 11px 14px; font-size: 14px;
  }}
  #send-btn {{ height: 44px; padding: 0 22px; flex: 0 0 auto; }}
  .quick-prompts {{ display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 22px 0; background: var(--panel); }}
  .chip {{
    font-size: 12px; padding: 5px 10px; border-radius: 999px; background: var(--panel-2);
    border: 1px solid var(--border); color: var(--muted); cursor: pointer;
  }}
  .chip:hover {{ color: var(--text); border-color: var(--accent); }}
</style>
</head>
<body>
<aside>
  <div class="brand">
    <span style="font-size:22px;">🐾</span>
    <div>
      <h1>말리(Mali) 테스트 UI</h1>
      <span class="badge" id="device-badge">로딩 중...</span>
    </div>
  </div>

  <div>
    <div class="section-label"><span>체크포인트 모델</span><span id="load-state"></span></div>
    <select id="ckpt-select"></select>
  </div>

  <div>
    <div class="section-label"><span>방송 모드</span></div>
    <div class="mode-group">
      <button class="mode-btn active on" id="btn-on-air" onclick="setMode('on_air')">🔴 ON_AIR</button>
      <button class="mode-btn off" id="btn-off-air" onclick="setMode('off_air')">🔵 OFF_AIR</button>
    </div>
  </div>

  <div>
    <div class="section-label"><span>시스템 프롬프트</span></div>
    <textarea id="sys-prompt" rows="3"></textarea>
  </div>

  <div>
    <div class="section-label"><span>이전 턴 기분 / 상황 한 문장 (선택)</span></div>
    <input type="text" id="mood-line" placeholder="예: 방금 게임에서 이겨서 신난 상태야." />
  </div>

  <div>
    <div class="section-label"><span>RAG 기억 주입 (선택)</span></div>
    <input type="text" id="rag-input" placeholder="예: 시청자는 아이스 바닐라라떼를 좋아함." />
  </div>

  <div>
    <div class="section-label"><span>샘플러 설정 (Min-P + DRY)</span></div>
    <div class="slider-row">
      <div class="section-label"><span>Temperature</span><span id="val-temp">0.55</span></div>
      <input type="range" id="sl-temp" min="0.1" max="1.2" step="0.05" value="0.55" oninput="syncSliders()" />
    </div>
    <div class="slider-row">
      <div class="section-label"><span>Min-P</span><span id="val-minp">0.08</span></div>
      <input type="range" id="sl-minp" min="0.0" max="0.25" step="0.01" value="0.08" oninput="syncSliders()" />
    </div>
    <div class="slider-row">
      <div class="section-label"><span>DRY 반복 억제</span><span id="val-dry">0.80</span></div>
      <input type="range" id="sl-dry" min="0.0" max="2.0" step="0.1" value="0.8" oninput="syncSliders()" />
    </div>
    <div class="slider-row">
      <div class="section-label"><span>XTC (0.34B는 0 권장)</span><span id="val-xtc">0.00</span></div>
      <input type="range" id="sl-xtc" min="0.0" max="0.5" step="0.05" value="0.0" oninput="syncSliders()" />
    </div>
    <div class="slider-row">
      <div class="section-label"><span>Max Tokens</span><span id="val-maxtok">140</span></div>
      <input type="range" id="sl-maxtok" min="40" max="300" step="10" value="140" oninput="syncSliders()" />
    </div>
  </div>

  <div class="btn-row">
    <button class="btn" onclick="regenerateLast()">🔄 다시 생성</button>
    <button class="btn" onclick="clearChat()">🗑️ 대화 초기화</button>
  </div>
</aside>

<main>
  <header>
    <div class="status-pill"><span class="dot"></span><span id="header-info">연결 확인 중...</span></div>
    <div class="status-pill" id="turn-count">0턴 대화 중</div>
  </header>

  <div id="chat-log"></div>

  <div class="quick-prompts">
    <span class="chip" onclick="quickSend('말리야 오늘 좀 매운맛 농담 하나 쳐봐')">매운맛 농담</span>
    <span class="chip" onclick="quickSend('솔직히 나한테 반했지? 고백해라')">플러팅 반응</span>
    <span class="chip" onclick="quickSend('민트초코 호 vs 불호, 딱 하나만 골라')">민초 취향</span>
    <span class="chip" onclick="quickSend('오늘 게임 컨트롤 진짜 개못하더라ㅋㅋ')">발컨 놀리기</span>
    <span class="chip" onclick="quickSend('오늘 서울 미세먼지 농도 어떨지 인터넷에서 찾아봐줘')">Tool: 검색</span>
    <span class="chip" onclick="quickSend('다이어트 중인데 밤에 치킨 시킬까 말까')">야식 고민</span>
  </div>

  <div class="composer">
    <textarea id="user-input" rows="1" placeholder="말리에게 말을 걸어보세요... (Enter 전송, Shift+Enter 줄바꿈)"></textarea>
    <button class="btn primary" id="send-btn" onclick="sendMessage()">전송</button>
  </div>
</main>

<script>
const ON_AIR_DEFAULT = {json.dumps(ON_AIR_FULL, ensure_ascii=False)};
const OFF_AIR_DEFAULT = {json.dumps(OFF_AIR_FULL, ensure_ascii=False)};

let currentMode = 'on_air';
let history = [];
let busy = false;

function syncSliders() {{
  document.getElementById('val-temp').textContent = parseFloat(document.getElementById('sl-temp').value).toFixed(2);
  document.getElementById('val-minp').textContent = parseFloat(document.getElementById('sl-minp').value).toFixed(2);
  document.getElementById('val-dry').textContent = parseFloat(document.getElementById('sl-dry').value).toFixed(2);
  document.getElementById('val-xtc').textContent = parseFloat(document.getElementById('sl-xtc').value).toFixed(2);
  document.getElementById('val-maxtok').textContent = document.getElementById('sl-maxtok').value;
}}

function setMode(mode) {{
  currentMode = mode;
  document.getElementById('btn-on-air').classList.toggle('active', mode === 'on_air');
  document.getElementById('btn-off-air').classList.toggle('active', mode === 'off_air');
  document.getElementById('sys-prompt').value = mode === 'on_air' ? ON_AIR_DEFAULT : OFF_AIR_DEFAULT;
}}

function escapeHtml(s) {{
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}}

function formatAssistantHtml(text) {{
  let html = escapeHtml(text);
  html = html.replace(/&lt;\\|think\\|&gt;([\\s\\S]*?)&lt;\\|\\/think\\|&gt;/g, '<span class="tag-think">💭 $1</span>');
  html = html.replace(/&lt;\\|tool_call\\|&gt;([\\s\\S]*?)&lt;\\|\\/tool_call\\|&gt;/g, '<span class="tag-tool">🔧 TOOL: $1</span>');
  return html;
}}

function renderHistory() {{
  const log = document.getElementById('chat-log');
  log.innerHTML = '';
  for (const item of history) {{
    const div = document.createElement('div');
    div.className = 'msg ' + item.role;
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    if (item.role === 'assistant') {{
      bubble.innerHTML = formatAssistantHtml(item.content);
    }} else {{
      bubble.textContent = item.content;
    }}
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = item.meta || (item.role === 'user' ? '나' : '말리');
    div.appendChild(bubble);
    div.appendChild(meta);
    log.appendChild(div);
  }}
  log.scrollTop = log.scrollHeight;
  const turns = history.filter(m => m.role === 'user').length;
  document.getElementById('turn-count').textContent = turns + '턴 대화 중';
}}

async function init() {{
  setMode('on_air');
  syncSliders();
  const res = await fetch('/api/status');
  const data = await res.json();
  document.getElementById('device-badge').textContent = data.device.toUpperCase();
  const sel = document.getElementById('ckpt-select');
  sel.innerHTML = '';
  for (const c of data.checkpoints) {{
    const opt = document.createElement('option');
    opt.value = c;
    opt.textContent = c;
    if (c === data.current_ckpt) opt.selected = true;
    sel.appendChild(opt);
  }}
  document.getElementById('header-info').textContent = '로드됨: ' + (data.current_ckpt || '없음');
  sel.addEventListener('change', async () => {{
    document.getElementById('load-state').textContent = '로딩 중...';
    const r = await fetch('/api/load', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{ ckpt: sel.value }})
    }});
    const d = await r.json();
    document.getElementById('load-state').textContent = d.load_sec ? d.load_sec + 's' : '완료';
    document.getElementById('header-info').textContent = '로드됨: ' + d.ckpt;
  }});
}}

function buildPayloadMessages() {{
  let sys = document.getElementById('sys-prompt').value.trim();
  const moodLine = document.getElementById('mood-line').value.trim();
  if (moodLine) sys += ' ' + moodLine;
  const msgs = [{{ role: 'system', content: sys }}];
  // 최근 6턴(12메시지) 유지
  const recent = history.slice(-12);
  for (const m of recent) {{
    msgs.push({{ role: m.role, content: m.content }});
  }}
  const rag = document.getElementById('rag-input').value.trim();
  if (rag) msgs.push({{ role: 'rag', content: rag }});
  return msgs;
}}

async function requestReply() {{
  if (busy) return;
  busy = true;
  document.getElementById('send-btn').disabled = true;
  document.getElementById('send-btn').textContent = '생성 중...';
  try {{
    const res = await fetch('/api/chat', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{
        messages: buildPayloadMessages(),
        temperature: parseFloat(document.getElementById('sl-temp').value),
        min_p: parseFloat(document.getElementById('sl-minp').value),
        dry_multiplier: parseFloat(document.getElementById('sl-dry').value),
        xtc_probability: parseFloat(document.getElementById('sl-xtc').value),
        max_new_tokens: parseInt(document.getElementById('sl-maxtok').value, 10),
      }})
    }});
    const data = await res.json();
    if (data.error) {{
      history.push({{ role: 'assistant', content: '⚠️ 오류: ' + data.error, meta: '시스템' }});
    }} else {{
      const modeTag = currentMode === 'on_air' ? '🔴 ON_AIR' : '🔵 OFF_AIR';
      history.push({{
        role: 'assistant',
        content: data.reply || '(빈 응답)',
        meta: `말리 · ${{modeTag}} · ${{data.elapsed_sec}}s (${{data.tokens}} tok, ${{data.tps}} tok/s)`
      }});
    }}
    renderHistory();
  }} catch (err) {{
    history.push({{ role: 'assistant', content: '⚠️ 통신 오류: ' + err, meta: '시스템' }});
    renderHistory();
  }} finally {{
    busy = false;
    document.getElementById('send-btn').disabled = false;
    document.getElementById('send-btn').textContent = '전송';
  }}
}}

function sendMessage() {{
  const input = document.getElementById('user-input');
  const text = input.value.trim();
  if (!text || busy) return;
  input.value = '';
  history.push({{ role: 'user', content: text, meta: '나' }});
  renderHistory();
  requestReply();
}}

function quickSend(text) {{
  if (busy) return;
  document.getElementById('user-input').value = text;
  sendMessage();
}}

function regenerateLast() {{
  if (busy || history.length === 0) return;
  if (history[history.length - 1].role === 'assistant') {{
    history.pop();
    renderHistory();
  }}
  if (history.length > 0 && history[history.length - 1].role === 'user') {{
    requestReply();
  }}
}}

function clearChat() {{
  history = [];
  renderHistory();
}}

document.getElementById('user-input').addEventListener('keydown', (e) => {{
  if (e.key === 'Enter' && !e.shiftKey) {{
    e.preventDefault();
    sendMessage();
  }}
}});

init();
</script>
</body>
</html>
"""


def make_handler(manager: ModelManager):
    class ChatHandler(BaseHTTPRequestHandler):
        def _send_json(self, obj: dict, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                self._send_json(
                    {
                        "checkpoints": manager.list_checkpoints(),
                        "current_ckpt": manager.current_ckpt,
                        "device": str(manager.device),
                    }
                )
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                if self.path == "/api/load":
                    res = manager.load_checkpoint(payload["ckpt"])
                    self._send_json(res)
                elif self.path == "/api/chat":
                    res = manager.chat(payload)
                    self._send_json(res)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)

        def log_message(self, format: str, *args) -> None:
            pass

    return ChatHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="말리(Mali) LLM 로컬 대화 테스트 웹 UI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=PROJECT_ROOT / "data" / "v2" / "tokenizer.json")
    parser.add_argument("--open", action="store_true", help="실행 시 기본 브라우저 자동 열기")
    args = parser.parse_args()

    manager = ModelManager(args.tokenizer, args.ckpt)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    url = f"http://{args.host}:{args.port}"
    print(f"\n🐾 말리(Mali) 대화 테스트 UI 실행 중: {url}", flush=True)
    print("   종료하려면 Ctrl+C 를 누르세요.\n", flush=True)
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n서버를 종료합니다.", flush=True)


if __name__ == "__main__":
    main()
