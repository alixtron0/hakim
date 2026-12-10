"""RTX 5070 / CUDA Fine-Tuning Script for HakimVoca (warm-started from tiny-ava-v2.pt).

Trains new character voices (e.g., deep anime male villain, soft female, deep female,
modern conversational speakers) and style embeddings while keeping the model ~8.5M params.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import HakimVoca, HakimVocaConfig
from .symbols import BASE_VOICES, SAMPLE_RATE, STYLES, SYMBOL_TO_ID


class MultiResSTFTLoss(nn.Module):
    def __init__(self, ffts=(512, 1024, 2048)):
        super().__init__()
        self.ffts = ffts

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_tensor(0.0)
        for n_fft in self.ffts:
            hop = n_fft // 4
            win = torch.hann_window(n_fft, device=pred.device)
            p_mag = torch.stft(pred, n_fft, hop, window=win, return_complex=True).abs().clamp_min(1e-5)
            t_mag = torch.stft(target, n_fft, hop, window=win, return_complex=True).abs().clamp_min(1e-5)
            sc = torch.norm(t_mag - p_mag, p="fro") / torch.norm(t_mag, p="fro").clamp_min(1e-5)
            log_l1 = F.l1_loss(torch.log(p_mag), torch.log(t_mag))
            loss = loss + sc + log_l1
        return loss / len(self.ffts)


class ManifestDataset(Dataset):
    def __init__(self, manifest_path: Path, speakers: list[str], styles: list[str]):
        self.speakers = {s: i for i, s in enumerate(speakers)}
        self.styles = {s: i for i, s in enumerate(styles)}
        self.rows: list[dict] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("phonemes") and Path(row["audio_path"]).exists():
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        audio, sr = sf.read(row["audio_path"], dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sr} Hz in {row['audio_path']}")
        syms = row["phonemes"].split()
        ids = [SYMBOL_TO_ID.get(s, SYMBOL_TO_ID["<unk>"]) for s in syms]
        stress = [0] * len(ids)
        return {
            "tokens": torch.tensor(ids, dtype=torch.long),
            "stress": torch.tensor(stress, dtype=torch.long),
            "speaker": self.speakers[row["speaker"]],
            "style": self.styles.get(row.get("style", "conversational"), 0),
            "audio": torch.tensor(audio, dtype=torch.float32),
        }


def collate_batch(batch: list[dict]) -> dict:
    max_t = max(len(b["tokens"]) for b in batch)
    max_a = max(len(b["audio"]) for b in batch)
    bsz = len(batch)
    tokens = torch.zeros(bsz, max_t, dtype=torch.long)
    stress = torch.zeros(bsz, max_t, dtype=torch.long)
    lengths = torch.zeros(bsz, dtype=torch.long)
    speakers = torch.zeros(bsz, dtype=torch.long)
    styles = torch.zeros(bsz, dtype=torch.long)
    audio = torch.zeros(bsz, max_a, dtype=torch.float32)
    audio_lens = torch.zeros(bsz, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["tokens"])
        m = len(b["audio"])
        tokens[i, :n] = b["tokens"]
        stress[i, :n] = b["stress"]
        lengths[i] = n
        speakers[i] = b["speaker"]
        styles[i] = b["style"]
        audio[i, :m] = b["audio"]
        audio_lens[i] = m
    return {
        "tokens": tokens,
        "stress": stress,
        "lengths": lengths,
        "speakers": speakers,
        "styles": styles,
        "audio": audio,
        "audio_lens": audio_lens,
    }


def train(
    manifest: Path,
    base_ckpt: Path,
    out_dir: Path,
    new_speakers: list[str],
    steps: int = 2000,
    batch_size: int = 8,
    lr: float = 1e-4,
    freeze_backbone_steps: int = 250,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    speakers = list(BASE_VOICES) + [s for s in new_speakers if s not in BASE_VOICES]
    cfg = HakimVocaConfig(speakers=speakers, styles=list(STYLES))
    model = HakimVoca(cfg).to(device)
    loaded, partial = model.load_from_tiny_ava(base_ckpt)
    print(f"Warm-started HakimVoca on {device}: loaded={loaded} tensors, expanded={partial} speaker tables")

    ds = ManifestDataset(manifest, speakers=speakers, styles=list(STYLES))
    if len(ds) == 0:
        raise ValueError(f"No valid transcribed entries found in {manifest}")
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, collate_fn=collate_batch)

    stft_loss = MultiResSTFTLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    out_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    model.train()
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            freeze = step < freeze_backbone_steps
            for name, p in model.named_parameters():
                is_adapter = any(k in name for k in ("voices", "frame_voices", "styles", "frame_styles", "speaker_proj", "vocoder"))
                p.requires_grad_(True if (not freeze or is_adapter) else False)

            tokens = batch["tokens"].to(device)
            stress = batch["stress"].to(device)
            lengths = batch["lengths"].to(device)
            spk = batch["speakers"].to(device)
            sty = batch["styles"].to(device)
            target_audio = batch["audio"].to(device)
            target_frames = (batch["audio_lens"].to(device) // cfg.hop).clamp_min(1)

            # Uniform duration bootstrap when forced alignments are not yet supplied
            durations = torch.zeros_like(tokens)
            for b in range(tokens.shape[0]):
                n_tok = int(lengths[b].item())
                n_fr = int(target_frames[b].item())
                base = max(1, n_fr // n_tok)
                rem = max(0, n_fr - base * n_tok)
                durations[b, :n_tok] = base
                if rem > 0:
                    durations[b, : min(rem, n_tok)] += 1

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                hidden, mask = model.encode(tokens, stress, lengths, spk, styles=sty)
                frames, frame_mask, frame_lens = model.expand(hidden, durations, mask, spk, styles=sty)
                prosody_h, prosody = model.predict_prosody(frames, frame_mask)
                acoustic = model.decode(prosody_h, model.hard_prosody(prosody), frame_mask)
                pred_wave = model.vocoder(acoustic, model.frequency(prosody[..., 0]), frame_lens)
                min_len = min(pred_wave.shape[1], target_audio.shape[1])
                loss = stft_loss(pred_wave[:, :min_len], target_audio[:, :min_len])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step += 1
            if step % 50 == 0 or step == 1:
                print(f"step={step}/{steps} loss={loss.item():.4f} freeze_backbone={freeze}")

    ckpt_path = out_dir / "hakim-voca-finetuned.pt"
    torch.save({"config": cfg.__dict__, "model": model.state_dict()}, ckpt_path)
    print(f"Saved fine-tuned HakimVoca checkpoint -> {ckpt_path}")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune HakimVoca on custom modern Persian / character voices.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--base-ckpt", type=Path, default=Path("assets/models/tiny-ava-v2.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/hakim_v1"))
    parser.add_argument("--speakers", nargs="+", required=True, help="New speaker names from manifest")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train(
        manifest=args.manifest,
        base_ckpt=args.base_ckpt,
        out_dir=args.out_dir,
        new_speakers=args.speakers,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
