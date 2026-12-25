"""Dense Llama 스타일 언어 모델 구현 (RoPE + RMSNorm + SwiGLU + GQA)."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LlamaConfig:
    """Llama 스타일 모델 하이퍼파라미터 설정."""

    vocab_size: int = 48000
    dim: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 4
    hidden_dim: int = 2048
    max_seq_len: int = 1024
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    gradient_checkpointing: bool = False

    @classmethod
    def v2_350m(cls, vocab_size: int = 48000, max_seq_len: int = 1024) -> "LlamaConfig":
        """v2용 약 342M 파라미터 Dense Llama 설정 프리셋."""
        return cls(
            vocab_size=vocab_size,
            dim=1024,
            n_layers=26,
            n_heads=16,
            n_kv_heads=4,
            hidden_dim=2816,
            max_seq_len=max_seq_len,
        )

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim({self.dim})은 n_heads({self.n_heads})로 나누어떨어져야 합니다.")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads({self.n_heads})는 n_kv_heads({self.n_kv_heads})의 배수여야 합니다.")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


class RMSNorm(nn.Module):
    """평균 계산 없이 제곱평균제곱근(RMS)으로 정규화하는 계층."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE 회전 변환에 사용할 cos, sin 테이블을 미리 계산한다."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Query 또는 Key 텐서 (B, n_heads, T, head_dim)에 RoPE 회전을 적용한다."""
    cos = cos.unsqueeze(0).unsqueeze(0).type_as(x)
    sin = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    return (x * cos) + (_rotate_half(x) * sin)


class CausalSelfAttention(nn.Module):
    """GQA(Grouped-Query Attention) + RoPE + Flash/SDPA 인과적 어텐션."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_heads // config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    """SwiGLU 게이트 기반 피드포워드 네트워크."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.down_proj = nn.Linear(config.hidden_dim, config.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm + Attention + SwiGLU로 구성된 Llama 블록 1층."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LlamaForCausalLM(nn.Module):
    """Dense Llama 스타일 자기회귀 언어 모델."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope_freqs(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = residual_std if (name.endswith("o_proj") or name.endswith("down_proj")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def extend_context(self, new_max_seq_len: int, new_rope_theta: float = 200000.0) -> None:
        """기존 가중치를 유지한 채 최대 컨텍스트 길이와 RoPE 주파수 테이블을 확장한다."""
        self.config.max_seq_len = new_max_seq_len
        self.config.rope_theta = new_rope_theta
        cos, sin = precompute_rope_freqs(self.config.head_dim, new_max_seq_len, new_rope_theta)
        device = self.tok_embeddings.weight.device
        self.register_buffer("rope_cos", cos.to(device), persistent=False)
        self.register_buffer("rope_sin", sin.to(device), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"입력 길이({seq_len})가 max_seq_len({self.config.max_seq_len})을 초과했습니다.")

        x = self.tok_embeddings(input_ids)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        use_ckpt = self.training and self.config.gradient_checkpointing
        for layer in self.layers:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    def count_parameters(self) -> tuple[int, int]:
        """(총 고유 파라미터 수, 임베딩 제외 파라미터 수)를 반환한다."""
        unique_params = {p.data_ptr(): p.numel() for p in self.parameters()}
        total = sum(unique_params.values())
        non_emb = total - self.tok_embeddings.weight.numel()
        return total, non_emb

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        stop_token_ids: set[int] | None = None,
    ) -> torch.Tensor:
        """Temperature, Top-k, Top-p, Repetition Penalty 샘플링으로 다음 토큰들을 생성한다."""
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                recent = idx[:, -64:]
                for b in range(next_logits.size(0)):
                    uniq = torch.unique(recent[b])
                    scores = next_logits[b, uniq]
                    next_logits[b, uniq] = torch.where(scores > 0, scores / repetition_penalty, scores * repetition_penalty)

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    k = min(top_k, next_logits.size(-1))
                    v, _ = torch.topk(next_logits, k)
                    next_logits[next_logits < v[:, [-1]]] = float("-inf")
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_mask = cumulative_probs > top_p
                    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                    sorted_mask[..., 0] = False
                    indices_to_remove = sorted_mask.scatter(1, sorted_indices, sorted_mask)
                    next_logits[indices_to_remove] = float("-inf")

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_token), dim=1)
            if stop_token_ids and idx.size(0) == 1 and int(next_token.item()) in stop_token_ids:
                break
        return idx
