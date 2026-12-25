"""v2 342M (4,096 컨텍스트) SFT 파인튜닝 스크립트 — RAG/Think/Tool 토큰 지원 및 온도 보호."""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Dataset

from scripts.pretrain_v2 import get_gpu_temp, wait_for_cooling
from src.model import LlamaConfig, LlamaForCausalLM
from src.tokenizer import LLMTokenizer


def encode_v2_conversation(
    messages: list[dict[str, str]],
    tok: LLMTokenizer,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """assistant 응답 토큰만 Loss 계산하도록 마스킹(-100)한다."""
    input_ids: list[int] = [tok.bos_id]
    labels: list[int] = [-100]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role in ("system", "user"):
            seg_ids = tok.encode(f"<|{role}|>{content}<|end|>")
            input_ids.extend(seg_ids)
            labels.extend([-100] * len(seg_ids))
        elif role == "rag":
            seg_ids = tok.encode(f"<|rag_context|>{content}<|/rag_context|>")
            input_ids.extend(seg_ids)
            labels.extend([-100] * len(seg_ids))
        elif role == "tool":
            seg_ids = tok.encode(f"<|tool_response|>{content}<|/tool_response|>")
            input_ids.extend(seg_ids)
            labels.extend([-100] * len(seg_ids))
        elif role == "assistant":
            prefix_ids = tok.encode("<|assistant|>")
            body_ids = tok.encode(f"{content}<|end|>")
            input_ids.extend(prefix_ids)
            labels.extend([-100] * len(prefix_ids))
            input_ids.extend(body_ids)
            labels.extend(body_ids)

    return input_ids[:max_seq_len], labels[:max_seq_len]


class SFTDatasetV2(Dataset):
    def __init__(self, jsonl_path: Path, tok: LLMTokenizer, max_seq_len: int) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids, lbls = encode_v2_conversation(row["messages"], tok, max_seq_len)
                if len(ids) >= 4 and any(l != -100 for l in lbls):
                    self.samples.append((ids, lbls))
        self.pad_id = tok.pad_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]

    def collate_fn(self, batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(x[0]) for x in batch)
        x_b, y_b = [], []
        for ids, lbls in batch:
            pad_len = max_len - len(ids)
            p_ids = ids + [self.pad_id] * pad_len
            p_lbls = lbls + [-100] * pad_len
            x_b.append(p_ids[:-1])
            y_b.append(p_lbls[1:])
        return torch.tensor(x_b, dtype=torch.long), torch.tensor(y_b, dtype=torch.long)


@torch.no_grad()
def evaluate(model: LlamaForCausalLM, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, targets=y, ignore_index=-100)
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 342M SFT 파인튜닝")
    parser.add_argument("--ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "v2_pretrain_4k" / "best.pt")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "v2" / "sft")
    parser.add_argument("--tokenizer", type=Path, default=PROJECT_ROOT / "data" / "v2" / "tokenizer.json")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "v2_sft")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-temp", type=int, default=78)
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = LLMTokenizer(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["gradient_checkpointing"] = True
    config = LlamaConfig(**cfg_dict)
    model = LlamaForCausalLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"베이스 체크포인트 로드: {args.ckpt} (max_seq_len={config.max_seq_len})", flush=True)

    train_ds = SFTDatasetV2(args.data_dir / "train.jsonl", tok, config.max_seq_len)
    val_ds = SFTDatasetV2(args.data_dir / "val.jsonl", tok, config.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=train_ds.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=val_ds.collate_fn)
    print(f"v2 SFT 데이터셋: train={len(train_ds):,}건, val={len(val_ds):,}건", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=torch.cuda.is_available())
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    global_step = 0

    model.train()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step_idx, (x, y) in enumerate(train_loader):
            if device.type == "cuda" and (step_idx % 100 == 0):
                wait_for_cooling(args.max_temp, 65, gpu_index=0)

            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss = model(x, targets=y, ignore_index=-100)
                (loss / args.grad_accum).backward()
            running_loss += loss.item()

            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(train_loader):
                global_step += 1
                ratio = global_step / max(1, total_steps)
                lr = args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * ratio))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        val_loss = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"[SFT Epoch {epoch}/{args.epochs}] train_loss={avg_loss:.4f} | val_loss={val_loss:.4f} | {time.time() - t0:.1f}s | {get_gpu_temp(0)}°C", flush=True)

        save_cfg = dict(config.__dict__)
        save_cfg["gradient_checkpointing"] = False
        out_ckpt = {"model": model.state_dict(), "config": save_cfg, "val_loss": val_loss, "epoch": epoch}
        torch.save(out_ckpt, args.out_dir / "latest.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(out_ckpt, args.out_dir / "best.pt")
            print(f"  -> SFT 최고 체크포인트 갱신: {args.out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
