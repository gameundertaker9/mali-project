"""한/영/일 3개국어 및 챗봇·Tool 호출용 Byte-level BPE 토크나이저 모듈."""

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS: list[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|/tool_response|>",
    "<|rag_context|>",
    "<|/rag_context|>",
    "<|think|>",
    "<|/think|>",
]


def train_bpe_tokenizer(
    files: Iterable[str | Path],
    save_path: str | Path,
    vocab_size: int = 48000,
    min_frequency: int = 2,
) -> Tokenizer:
    """텍스트 파일 목록으로부터 Byte-level BPE 토크나이저를 학습해 JSON으로 저장한다."""
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFC()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    file_list = [str(Path(f)) for f in files]
    tokenizer.train(files=file_list, trainer=trainer)

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


class LLMTokenizer:
    """학습 및 추론에서 일관되게 사용하는 토크나이저 래퍼."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        self._tok = Tokenizer.from_file(str(tokenizer_path))

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def token_to_id(self, token: str) -> int:
        token_id = self._tok.token_to_id(token)
        if token_id is None:
            raise KeyError(f"토크나이저에 없는 토큰입니다: {token}")
        return token_id

    @property
    def pad_id(self) -> int:
        return self.token_to_id("<|pad|>")

    @property
    def bos_id(self) -> int:
        return self.token_to_id("<|bos|>")

    @property
    def eos_id(self) -> int:
        return self.token_to_id("<|eos|>")

    @property
    def end_id(self) -> int:
        return self.token_to_id("<|end|>")

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    @staticmethod
    def format_messages(messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
        """role/content 리스트를 챗봇 특수 토큰 포맷 문자열로 변환한다."""
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role in ("system", "user", "assistant"):
                parts.append(f"<|{role}|>{content}<|end|>")
            elif role == "tool":
                parts.append(f"<|tool_response|>{content}<|/tool_response|>")
            else:
                raise ValueError(f"지원하지 않는 role입니다: {role}")
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "".join(parts)
