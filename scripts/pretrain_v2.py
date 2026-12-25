"""v2 Dense Llama (342M) 사전학습 스크립트 — 세션 시간 제한, 주기적 쿨링, GPU 온도 감시, Ctrl+C 안전 저장 탑재."""

import argparse
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.model import LlamaConfig, LlamaForCausalLM
from src.tokenizer import LLMTokenizer


class BinDataset:
    """uint16 토큰 바이너리 파일에서 랜덤 시퀀스 배치를 추출하는 로더."""

    def __init__(self, bin_path: Path, seq_len: int) -> None:
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"데이터 길이({len(self.data)})가 seq_len({seq_len})보다 작습니다.")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.seq_len - 1
        starts = torch.randint(0, max_start, (batch_size,))
        x_list = [torch.from_numpy(self.data[i : i + self.seq_len].astype(np.int64)) for i in starts]
        y_list = [torch.from_numpy(self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64)) for i in starts]
        x = torch.stack(x_list)
        y = torch.stack(y_list)
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y


def get_gpu_temp(gpu_index: int = 0) -> int | None:
    """nvidia-smi를 통해 현재 GPU 온도(°C)를 조회한다."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def wait_for_cooling(max_temp: int, target_temp: int, gpu_index: int = 0) -> None:
    """GPU 온도가 max_temp를 초과하면 target_temp 이하로 내려갈 때까지 대기한다."""
    temp = get_gpu_temp(gpu_index)
    if temp is None or temp <= max_temp:
        return
    print(f"[온도 보호] GPU {gpu_index} 온도 {temp}°C > 상한 {max_temp}°C -> {target_temp}°C 이하까지 쿨링 대기...", flush=True)
    while True:
        time.sleep(15)
        cur = get_gpu_temp(gpu_index)
        if cur is None or cur <= target_temp:
            print(f"[온도 보호] GPU 온도 {cur}°C 도달 -> 학습 재개", flush=True)
            break
        print(f"  대기 중... 현재 GPU 온도: {cur}°C", flush=True)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_loss(
    model: LlamaForCausalLM,
    val_ds: BinDataset,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = val_ds.get_batch(batch_size, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / len(losses))


def build_optimizer(model: LlamaForCausalLM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params, no_decay_params, seen = [], [], set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay_params if p.dim() >= 2 else no_decay_params).append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())


def save_checkpoint(
    path: Path,
    step: int,
    model: LlamaForCausalLM,
    optimizer: torch.optim.AdamW,
    config: LlamaConfig,
    val_loss: float,
    best_val_loss: float,
) -> None:
    ckpt = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.__dict__,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
    }
    torch.save(ckpt, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 342M Llama 사전학습 (안전/쿨링/시간제한 지원)")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "v2" / "pretrain")
    parser.add_argument("--tokenizer", type=Path, default=PROJECT_ROOT / "data" / "v2" / "tokenizer.json")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "v2_pretrain")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--resume", action="store_true", help="latest.pt에서 이어서 학습")
    parser.add_argument("--init-from", type=Path, default=None, help="이전 단계 체크포인트에서 모델 가중치만 불러와 새 스케줄로 Continued Pre-training 시작")
    parser.add_argument("--compile", action="store_true", help="torch.compile 적용 (Linux 클라우드 GPU 고속 학습용)")

    # 장시간 제어 & 쿨링 안전 옵션
    parser.add_argument("--run-minutes", type=float, default=0.0, help="이번 세션 최대 실행 시간(분), 0이면 무제한")
    parser.add_argument("--run-steps", type=int, default=0, help="이번 세션 최대 스텝 수, 0이면 무제한")
    parser.add_argument("--cool-every-steps", type=int, default=200, help="N 스텝마다 쿨링 휴식 (0이면 비활성)")
    parser.add_argument("--cool-seconds", type=int, default=45, help="쿨링 휴식 시간(초)")
    parser.add_argument("--max-temp", type=int, default=78, help="GPU 상한 온도(°C)")
    parser.add_argument("--target-temp", type=int, default=65, help="쿨링 대기 후 재개 온도(°C)")
    args = parser.parse_args()

    stop_requested = False

    def handle_sigint(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            print("\n[중단 요청] 현재 스텝 완료 후 체크포인트를 안전하게 저장하고 종료합니다...", flush=True)
            stop_requested = True

    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGTERM, handle_sigint)

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = LLMTokenizer(args.tokenizer)
    train_ds = BinDataset(args.data_dir / "train.bin", args.seq_len)
    val_ds = BinDataset(args.data_dir / "val.bin", args.seq_len)

    config = LlamaConfig.v2_350m(vocab_size=tok.vocab_size, max_seq_len=args.seq_len)
    model = LlamaForCausalLM(config).to(device)
    optimizer = build_optimizer(model, lr=args.max_lr, weight_decay=args.weight_decay)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best.pt"

    start_step = 0
    best_val_loss = float("inf")
    last_val_loss = float("inf")

    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        last_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"체크포인트 복구: step {start_step}부터 재개 (best_val_loss={best_val_loss:.4f})", flush=True)
    elif args.init_from is not None and args.init_from.exists():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Continued Pre-training 초기화: {args.init_from} (기존 val_loss={ckpt.get('val_loss', float('inf')):.4f}) -> step 0부터 새 LR 스케줄 시작", flush=True)

    raw_model = model
    if args.compile and device.type == "cuda":
        print("torch.compile 적용 중...", flush=True)
        model = torch.compile(model)

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_params, _ = raw_model.count_parameters()
    print(f"=== v2 사전학습 시작 (params={total_params / 1e6:.2f}M, tok/step={tokens_per_step:,}) ===", flush=True)
    print(f"안전 설정: run_minutes={args.run_minutes}, run_steps={args.run_steps}, cool={args.cool_every_steps}스텝마다 {args.cool_seconds}초, max_temp={args.max_temp}°C", flush=True)

    session_start = time.time()
    t0 = time.time()
    running_loss = 0.0
    steps_done_this_session = 0
    model.train()

    for step in range(start_step, args.max_steps):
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
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            step_loss += loss.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += step_loss
        steps_done_this_session += 1

        if (step + 1) % args.log_interval == 0:
            dt = time.time() - t0
            avg_loss = running_loss / args.log_interval
            tok_sec = (tokens_per_step * args.log_interval) / max(dt, 1e-6)
            temp = get_gpu_temp(0)
            temp_str = f" | {temp}°C" if temp is not None else ""
            print(
                f"step {step + 1:5d}/{args.max_steps} | loss {avg_loss:.4f} | lr {lr:.2e} | "
                f"gnorm {grad_norm.item():.2f} | {tok_sec:,.0f} tok/s{temp_str}",
                flush=True,
            )
            running_loss = 0.0
            t0 = time.time()

        if (step + 1) % args.eval_interval == 0 or (step + 1) == args.max_steps:
            val_loss = evaluate_loss(model, val_ds, args.batch_size, eval_iters=20, device=device)
            last_val_loss = val_loss
            best_val_loss = min(best_val_loss, val_loss)
            print(f"[검증 step {step + 1}] val_loss = {val_loss:.4f} (best = {best_val_loss:.4f})", flush=True)
            save_checkpoint(latest_path, step, raw_model, optimizer, config, val_loss, best_val_loss)
            if val_loss <= best_val_loss:
                save_checkpoint(best_path, step, raw_model, optimizer, config, val_loss, best_val_loss)
                print(f"  -> 최고 체크포인트 갱신: {best_path}", flush=True)
            t0 = time.time()

        elapsed_min = (time.time() - session_start) / 60.0
        time_up = args.run_minutes > 0 and elapsed_min >= args.run_minutes
        steps_up = args.run_steps > 0 and steps_done_this_session >= args.run_steps

        if stop_requested or time_up or steps_up:
            reason = "사용자 중단" if stop_requested else ("세션 시간 도달" if time_up else "세션 스텝 도달")
            print(f"\n[{reason}] step {step + 1} 저장 후 안전 종료합니다...", flush=True)
            save_checkpoint(latest_path, step, raw_model, optimizer, config, last_val_loss, best_val_loss)
            break

        if args.cool_every_steps > 0 and (steps_done_this_session % args.cool_every_steps == 0):
            print(f"[정기 쿨링] {args.cool_seconds}초 휴식 중... (현재 GPU 온도: {get_gpu_temp(0)}°C)", flush=True)
            time.sleep(args.cool_seconds)
            t0 = time.time()


if __name__ == "__main__":
    main()
