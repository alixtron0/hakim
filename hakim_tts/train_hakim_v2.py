"""Train Hakim V2 (600M Qwen3-0.6B Diffusion Speech LLM) on clean Persian audio tokens."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import bitsandbytes as bnb
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from omnivoice.data.collator import PaddingDataCollator
from omnivoice.data.processor import OmniVoiceSampleProcessor
from omnivoice.models.omnivoice import OmniVoice, _resolve_model_path


class HakimTokenDataset(Dataset):
    def __init__(self, pt_path: Path, processor: OmniVoiceSampleProcessor):
        self.items = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        row = self.items[idx]
        sample = {
            "audio_tokens": row["tokens"],
            "label": {
                "text": row["text"],
                "language_id": row.get("language_id", "fa"),
            },
        }
        return self.processor(sample)


@torch.inference_mode()
def evaluate(model: OmniVoice, loader: DataLoader, device: str, max_batches: int = 40) -> float:
    model.eval()
    losses: list[float] = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def train(
    data_dir: Path = Path("data/hakim_v2_tokens"),
    out_dir: Path = Path("checkpoints/hakim_v2"),
    base_model: str = "k2-fsa/OmniVoice",
    steps: int = 1200,
    batch_size: int = 4,
    grad_accum: int = 8,
    lr: float = 1.5e-5,
    eval_every: int = 200,
) -> None:
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved = _resolve_model_path(base_model)
    print(f"Loading base model {base_model} on {device} (bf16 + SDPA + grad ckpt)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(resolved)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = OmniVoice.from_pretrained(
        resolved,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        train=True,
    )
    model.llm.gradient_checkpointing_enable()
    model.to(device)
    model.train()

    processor = OmniVoiceSampleProcessor(
        text_tokenizer=tokenizer,
        num_channels=model.config.num_audio_codebook,
        audio_mask_id=model.config.audio_mask_id,
        prompt_ratio_range=(0.0, 0.35),
        mask_ratio_range=(0.05, 1.0),
        drop_cond_ratio=0.10,
        language_ratio=0.90,
        use_pinyin_ratio=0.0,
        instruct_ratio=0.0,
        only_instruct_ratio=0.0,
    )
    collator = PaddingDataCollator(processor, batch_tokens=4096)

    train_ds = HakimTokenDataset(data_dir / "train_tokens.pt", processor)
    valid_ds = HakimTokenDataset(data_dir / "valid_tokens.pt", processor)
    print(f"Dataset loaded: {len(train_ds)} train, {len(valid_ds)} valid samples.", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collator, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collator)

    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(20, int(steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=steps)

    init_val = evaluate(model, valid_loader, device)
    print(f"Step 0 | initial valid_loss={init_val:.4f}", flush=True)
    best_val = init_val
    history = [{"step": 0, "valid_loss": round(init_val, 4)}]

    train_iter = iter(train_loader)
    t0 = time.perf_counter()
    running_loss = 0.0

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(loss.detach().cpu())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        scheduler.step()
        running_loss += step_loss

        if step % 25 == 0 or step == 1:
            avg_l = running_loss / (25 if step >= 25 else 1)
            running_loss = 0.0
            el = time.perf_counter() - t0
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"Step {step:4d}/{steps} | loss={avg_l:.4f} | grad={grad_norm:.2f} | lr={cur_lr:.2e} | {step/max(el,1e-3):.2f} step/s",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            val_loss = evaluate(model, valid_loader, device)
            history.append({"step": step, "valid_loss": round(val_loss, 4)})
            print(f"Step {step:4d}/{steps} | valid_loss={val_loss:.4f} (best={best_val:.4f})", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                model.save_pretrained(out_dir)
                tokenizer.save_pretrained(out_dir)
                print(f"  -> Saved new best Hakim V2 checkpoint to {out_dir} (valid_loss={best_val:.4f})", flush=True)

    if not (out_dir / "config.json").exists():
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training finished in {(time.perf_counter()-t0)/60:.1f} min. Best valid_loss={best_val:.4f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune Hakim V2 Persian 600M speech LLM.")
    p.add_argument("--data-dir", type=Path, default=Path("data/hakim_v2_tokens"))
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints/hakim_v2"))
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--eval-every", type=int, default=200)
    args = p.parse_args()
    train(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        eval_every=args.eval_every,
    )


if __name__ == "__main__":
    main()
