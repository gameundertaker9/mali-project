"""v2 토크나이저 학습 스크립트 (한/영/일 + 나무위키 + AI-Hub 구어체 + 소스코드 + RAG/Think 토큰)."""

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import setup_env

setup_env()

from datasets import load_dataset
from tqdm import tqdm

from src.tokenizer import LLMTokenizer, SPECIAL_TOKENS, train_bpe_tokenizer


def collect_aihub_spoken_sample(out_file: Path, target_mb: float = 15.0) -> int:
    """AI-Hub 012 SNS 대화 + 031 온라인 구어체 TS1.zip에서 샘플 텍스트를 추출한다."""
    if out_file.exists() and out_file.stat().st_size >= target_mb * 1024 * 1024 * 0.9:
        print(f"[aihub_spoken] 기존 파일 재사용: {out_file}")
        return out_file.stat().st_size

    out_file.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(target_mb * 1024 * 1024)
    written = 0

    with out_file.open("w", encoding="utf-8") as f:
        # 1) 012 SNS 멀티턴 대화 (TS_*.zip)
        sns_dir = PROJECT_ROOT / "data" / "012.한국어 SNS 멀티턴 대화 데이터"
        for zpath in sorted(sns_dir.rglob("TS_*.zip")):
            with zipfile.ZipFile(zpath, "r") as zf:
                for name in zf.namelist():
                    if not name.endswith(".csv"):
                        continue
                    text_io = io.TextIOWrapper(zf.open(name), encoding="utf-8-sig", errors="ignore")
                    reader = csv.DictReader(text_io)
                    for row in reader:
                        utt = (row.get("발화") or "").strip()
                        if utt:
                            line = utt + "\n"
                            f.write(line)
                            written += len(line.encode("utf-8"))
                        if written >= target_bytes // 2:
                            break
                    if written >= target_bytes // 2:
                        break
            if written >= target_bytes // 2:
                break

        # 2) 031 온라인 구어체 (TS1.zip)
        spoken_zip = (
            PROJECT_ROOT
            / "data"
            / "031.온라인 구어체 말뭉치 데이터"
            / "01.데이터"
            / "1.Training_220728_add"
            / "원천데이터"
            / "TS1.zip"
        )
        if spoken_zip.exists():
            with zipfile.ZipFile(spoken_zip, "r") as zf:
                for name in zf.namelist():
                    if not name.endswith(".json"):
                        continue
                    try:
                        data = json.loads(zf.read(name).decode("utf-8", errors="ignore"))
                        items = data.get("SJML", {}).get("text", [])
                        for item in items:
                            content = (item.get("content") or "").strip()
                            if len(content) >= 20:
                                chunk = content + "\n\n"
                                f.write(chunk)
                                written += len(chunk.encode("utf-8"))
                    except Exception:
                        continue
                    if written >= target_bytes:
                        break

    print(f"[aihub_spoken] 샘플 저장 완료: {written / 1024 / 1024:.1f} MB")
    return written


def collect_code_sample(out_file: Path, target_mb: float = 15.0) -> int:
    """Hugging Face에서 Python 등 오픈소스 코드 샘플을 스트리밍 수집한다."""
    if out_file.exists() and out_file.stat().st_size >= target_mb * 1024 * 1024 * 0.9:
        print(f"[code] 기존 파일 재사용: {out_file}")
        return out_file.stat().st_size

    out_file.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(target_mb * 1024 * 1024)
    written = 0

    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    pbar = tqdm(total=target_bytes, unit="B", unit_scale=True, desc="수집 [code]")
    with out_file.open("w", encoding="utf-8") as f:
        for row in ds:
            code = (row.get("content") or "").strip()
            if len(code) < 100 or len(code) > 15000:
                continue
            chunk = code + "\n\n"
            b = len(chunk.encode("utf-8"))
            f.write(chunk)
            written += b
            pbar.update(b)
            if written >= target_bytes:
                break
    pbar.close()
    return written


def verify_tokenizer(tokenizer_path: Path) -> None:
    tok = LLMTokenizer(tokenizer_path)
    print("\n=== v2 토크나이저 검증 ===")
    print(f"어휘 사전 크기: {tok.vocab_size:,}")
    print("특수 토큰 수:", len(SPECIAL_TOKENS), "| ID:", {t: tok.token_to_id(t) for t in SPECIAL_TOKENS})

    samples = [
        ("한국어", "오늘 보스 패턴 진짜 억까네ㅋㅋㅋ 버튜버 방송 개꿀잼"),
        ("영어", "Hello! What is the weather like in Tokyo today?"),
        ("일본어", "こんにちは！今日の東京の天気はどうですか？"),
        ("코드", "def solve(x):\n    if x > 0:\n        return x * 2\n    return 0"),
        (
            "RAG+Think+Tool",
            '<|user|>어제 게임 뭐였지?<|end|><|rag_context|>별빛 던전<|/rag_context|><|assistant|><|think|>기억 확인<|/think|>별빛 던전!<|end|>',
        ),
    ]
    for label, text in samples:
        ids = tok.encode(text)
        restored = tok.decode(ids, skip_special_tokens=False)
        print(f"[{label}] {len(text)}자 -> {len(ids)} 토큰 | 복원 일치={restored == text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 BPE 토크나이저 학습")
    parser.add_argument("--vocab-size", type=int, default=48000)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "v2" / "tokenizer.json")
    args = parser.parse_args()

    corpus_dir = PROJECT_ROOT / "data" / "tokenizer_corpus"
    aihub_file = corpus_dir / "aihub_spoken.txt"
    code_file = corpus_dir / "code_sample.txt"

    collect_aihub_spoken_sample(aihub_file, target_mb=15.0)
    collect_code_sample(code_file, target_mb=15.0)

    files = [
        corpus_dir / "ko.txt",
        corpus_dir / "en.txt",
        corpus_dir / "ja.txt",
        corpus_dir / "namu_subculture.txt",
        aihub_file,
        code_file,
    ]
    files = [f for f in files if f.exists()]
    print("\n사용할 코퍼스 파일:", [f.name for f in files])
    print(f"v2 BPE 토크나이저 학습 시작 (vocab_size={args.vocab_size:,})...")
    train_bpe_tokenizer(files=files, save_path=args.out, vocab_size=args.vocab_size)
    print(f"저장 완료: {args.out}")
    verify_tokenizer(args.out)


if __name__ == "__main__":
    main()
