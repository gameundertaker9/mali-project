"""v2 342M 모델 1,024 -> 4,096 컨텍스트 확장(Context Extension) 학습 스크립트."""

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.pretrain_v2 import BinDataset, build_optimizer, evaluate_loss, get_gpu_temp, save_checkpoint, wait_for_cooling
from src.model import LlamaConfig, LlamaForCausalLM


def get_lr(step: int, warmup: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 4,096 컨텍스트 확장 학습")
    parser.add_argument("--base-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "v2_pretrain" / "best.pt")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "v2" / "pretrain")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "v2_pretrain_4k")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--rope-theta", type=float, default=200000.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--cool-every-steps", type=int, default=200)
    parser.add_argument("--cool-seconds", type=int, default=45)
    parser.add_argument("--max-temp", type=int, default=78)
    parser.add_argument("--target-temp", type=int, default=65)
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["gradient_checkpointing"] = True
    config = LlamaConfig(**cfg_dict)
    model = LlamaForCausalLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.extend_context(args.seq_len, args.rope_theta)

    train_ds = BinDataset(args.data_dir / "train.bin", args.seq_len)
    val_ds = BinDataset(args.data_dir / "val.bin", args.seq_len)
    optimizer = build_optimizer(model, lr=args.max_lr, weight_decay=0.1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best.pt"
    best_val_loss = float("inf")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"=== 4,096 컨텍스트 확장 학습 시작 (base={args.base_ckpt.name}, tok/step={tokens_per_step:,}) ===", flush=True)

    model.train()
    t0 = time.time()
    running_loss = 0.0

    for step in range(args.max_steps):
        if device.type == "cuda" and (step % 25 == 0):
            wait_for_cooling(args.max_temp, args.target_temp, gpu_index=0)

        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = train_ds.get_batch(args.batch_size, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss = model(x, targets=y)
                (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += step_loss

        if (step + 1) % 25 == 0:
            dt = time.time() - t0
            avg_loss = running_loss / 25
            tok_sec = (tokens_per_step * 25) / max(dt, 1e-6)
            temp = get_gpu_temp(0)
            print(f"[4k] step {step + 1:4d}/{args.max_steps} | loss {avg_loss:.4f} | lr {lr:.2e} | gnorm {grad_norm.item():.2f} | {tok_sec:,.0f} tok/s | {temp}°C", flush=True)
            running_loss = 0.0
            t0 = time.time()

        if (step + 1) % args.eval_interval == 0 or (step + 1) == args.max_steps:
            val_loss = evaluate_loss(model, val_ds, args.batch_size, eval_iters=16, device=device)
            best_val_loss = min(best_val_loss, val_loss)
            print(f"[4k 검증 step {step + 1}] val_loss = {val_loss:.4f} (best = {best_val_loss:.4f})", flush=True)
            save_checkpoint(latest_path, step, model, optimizer, model.config, val_loss, best_val_loss)
            if val_loss <= best_val_loss:
                save_checkpoint(best_path, step, model, optimizer, model.config, val_loss, best_val_loss)
            t0 = time.time()

        if args.cool_every_steps > 0 and ((step + 1) % args.cool_every_steps == 0) and (step + 1) < args.max_steps:
            print(f"[4k 정기 쿨링] {args.cool_seconds}초 휴식... ({get_gpu_temp(0)}°C)", flush=True)
            time.sleep(args.cool_seconds)
            t0 = time.time()

    print("4,096 컨텍스트 확장 학습 완료!", flush=True)


if __name__ == "__main__":
    main()
