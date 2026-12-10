"""Build clean, Whisper-verified Persian 24kHz HiggsAudioV2 token dataset for Hakim V2."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

from hakim_tts.frontend import int_to_persian_words

TARGET_SR = 24000


def normalize_persian_text(text: str) -> str:
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه").replace("ؤ", "و")
    text = text.replace("أ", "ا").replace("إ", "ا").replace("\u200f", "").replace("\ufeff", "")
    text = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    text = re.sub(r"\d+", lambda m: f" {int_to_persian_words(int(m.group(0)))} ", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if text and text[-1] not in ".!؟?؛":
        text += "."
    return text


def collect_clean_rows(min_sim: float = 0.82, max_mana: int = 2400) -> list[dict]:
    sources = [
        "data/hakim_corpus",
        "data/hakim_modern_fa_v3",
        "data/hakim_modern_fa_v2",
        "data/hakim_modern_fa",
    ]
    seen_paths: set[str] = set()
    diverse: list[dict] = []
    mana: list[dict] = []

    for d in sources:
        for fn in ("train.jsonl", "valid.jsonl"):
            p = Path(d) / fn
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                ap = r.get("path") or r.get("audio_path")
                txt = (r.get("text_fa") or r.get("text") or "").strip()
                sim = float(r.get("sim", 1.0))
                dur = float(r.get("duration", 0.0))
                if not ap or not txt or sim < min_sim:
                    continue
                if not (1.5 <= dur <= 12.0) or not re.search(r"[\u0600-\u06FF]", txt):
                    continue
                resolved = Path(ap).resolve()
                if not resolved.exists():
                    continue
                key = str(resolved)
                if key in seen_paths:
                    continue
                seen_paths.add(key)

                clean_txt = normalize_persian_text(txt)
                if len(clean_txt) < 8 or len(clean_txt) > 220:
                    continue

                item = {
                    "audio_path": str(resolved),
                    "text": clean_txt,
                    "duration": round(dur, 3),
                    "source": r.get("source", Path(d).name),
                    "speaker": r.get("speaker", "unknown"),
                    "sim": round(sim, 3),
                    "language_id": "fa",
                }
                if item["source"] == "mana" or item["speaker"] == "mana_studio":
                    mana.append(item)
                else:
                    diverse.append(item)

    rng = np.random.default_rng(42)
    if len(mana) > max_mana:
        idx = rng.choice(len(mana), size=max_mana, replace=False)
        mana = [mana[int(i)] for i in idx]

    rows = diverse + mana
    perm = rng.permutation(len(rows))
    return [rows[int(i)] for i in perm]


def load_24k_mono(path: str) -> np.ndarray | None:
    try:
        wav, sr = sf.read(path, dtype="float32")
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != TARGET_SR:
        wav = resample_poly(wav, TARGET_SR, sr).astype(np.float32)
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if wav.size else 0.0
    if rms < 0.005 or len(wav) < int(1.2 * TARGET_SR):
        return None
    peak = float(np.max(np.abs(wav)))
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    return wav


def extract_tokens(
    out_dir: Path = Path("data/hakim_v2_tokens"),
    min_sim: float = 0.82,
    max_mana: int = 2400,
    tokenizer_id: str = "eustlb/higgs-audio-v2-tokenizer",
    valid_count: int = 240,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_clean_rows(min_sim=min_sim, max_mana=max_mana)
    counts = Counter(r["source"] for r in rows)
    total_h = sum(r["duration"] for r in rows) / 3600.0
    print(f"Collected {len(rows)} clean Persian clips ({total_h:.2f}h): {dict(counts)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading HiggsAudioV2 tokenizer on {device}...", flush=True)
    fe = AutoFeatureExtractor.from_pretrained(tokenizer_id)
    tok = HiggsAudioV2TokenizerModel.from_pretrained(tokenizer_id).to(device)
    tok.eval()

    samples: list[dict] = []
    t0 = time.perf_counter()
    skipped = 0

    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            wav = load_24k_mono(r["audio_path"])
            if wav is None:
                skipped += 1
                continue
            inputs = fe(raw_audio=wav, sampling_rate=TARGET_SR, return_tensors="pt")
            enc = tok.encode(inputs["input_values"].to(device))
            codes = enc.audio_codes.squeeze(0).detach().cpu().to(torch.int16)
            if codes.ndim != 2 or codes.shape[1] < 12:
                skipped += 1
                continue
            samples.append({
                "tokens": codes,
                "text": r["text"],
                "language_id": "fa",
                "source": r["source"],
                "speaker": r["speaker"],
                "duration": r["duration"],
            })
            if i % 500 == 0 or i == len(rows):
                el = time.perf_counter() - t0
                print(f"  tokenized {i}/{len(rows)} ({len(samples)} ok, {skipped} skipped, {i/max(el,1e-3):.1f} clips/s)", flush=True)

    valid_samples = samples[:valid_count]
    train_samples = samples[valid_count:]
    torch.save(train_samples, out_dir / "train_tokens.pt")
    torch.save(valid_samples, out_dir / "valid_tokens.pt")
    meta = {
        "train_count": len(train_samples),
        "valid_count": len(valid_samples),
        "train_hours": round(sum(s["duration"] for s in train_samples) / 3600.0, 3),
        "valid_hours": round(sum(s["duration"] for s in valid_samples) / 3600.0, 3),
        "sources": dict(Counter(s["source"] for s in samples)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved dataset to {out_dir}: {meta}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build Hakim V2 HiggsAudioV2 Persian token dataset.")
    p.add_argument("--out-dir", type=Path, default=Path("data/hakim_v2_tokens"))
    p.add_argument("--min-sim", type=float, default=0.82)
    p.add_argument("--max-mana", type=int, default=2400)
    args = p.parse_args()
    extract_tokens(out_dir=args.out_dir, min_sim=args.min_sim, max_mana=args.max_mana)


if __name__ == "__main__":
    main()
