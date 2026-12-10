"""Incrementally scale up Hakim's unified clean Persian corpus (data/hakim_corpus/).

1. Reuses all already-verified clips from data/hakim_modern_fa_v3/ (zero wasted work).
2. Adds 3,000+ 44.1 kHz studio-grade Mana-TTS clips (parts 003, 004, 005) to elevate broadcast mic clarity.
3. Adds 600+ Whisper-verified modern Persian YouTube clips (shard 2) for natural conversational variety.
4. Writes unified train.jsonl & valid.jsonl for resuming checkpoints/hakim_model/.
"""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
import tarfile

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

from hakim_data.build_clean_v3 import denoise_and_trim_24k, norm_for_cmp
from hakim_data.gather_modern_persian import _load_persets_transcripts
from hakim_tts.frontend import HakimFrontend
from hakim_tts.symbols import SAMPLE_RATE


def expand(
    base_dir: Path = Path("data/hakim_modern_fa_v3"),
    out_dir: Path = Path("data/hakim_corpus"),
    extra_mana: int = 3000,
    extra_youtube: int = 600,
    min_whisper_sim: float = 0.75,
    models_dir: Path = Path("assets/models"),
    update_skill_corpus: Path = Path("skills/hakim-farsi/references/live-corpus.json"),
) -> None:
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen_paths: set[str] = set()
    all_texts: list[str] = []

    # 1. Reuse all existing clean v3 rows
    for mf in (base_dir / "train.jsonl", base_dir / "valid.jsonl"):
        if not mf.exists():
            continue
        for line in mf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["path"] not in seen_paths and Path(r["path"]).exists():
                rows.append(r)
                seen_paths.add(r["path"])
                if r.get("text_fa"):
                    all_texts.append(r["text_fa"])
    print(f"Reused {len(rows)} existing Whisper-verified/studio clips from {base_dir}.", flush=True)

    frontend = HakimFrontend(models_dir)

    # 2. Add 3,000 more 44.1 kHz studio Mana-TTS clips (parts 003, 004, 005)
    kept_mana = 0
    for shard in ["dataset/dataset_part_003.parquet", "dataset/dataset_part_004.parquet", "dataset/dataset_part_005.parquet"]:
        if kept_mana >= extra_mana:
            break
        print(f"[mana+] Processing {shard} ...", flush=True)
        pq_path = Path(hf_hub_download(repo_id="MahtaFetrat/Mana-TTS", filename=shard, repo_type="dataset"))
        table = pq.read_table(pq_path)
        cols = set(table.column_names)
        text_col = "transcript" if "transcript" in cols else "text"
        sr_col = "samplerate" if "samplerate" in cols else ("sampling_rate" if "sampling_rate" in cols else None)
        for i in range(table.num_rows):
            if kept_mana >= extra_mana:
                break
            text = str(table[text_col][i].as_py() or "").strip()
            if len(text) < 12 or len(text) > 140 or not re.search(r"[\u0600-\u06FF]", text):
                continue
            arr = np.asarray(table["audio"][i].as_py(), dtype=np.float32)
            orig_sr = int(table[sr_col][i].as_py()) if sr_col else 44100
            wav = denoise_and_trim_24k(wav=arr, orig_sr=orig_sr)
            if wav is None:
                continue
            dur = len(wav) / SAMPLE_RATE
            if not (2.2 <= dur <= 9.5):
                continue
            ph = frontend.phonemize(text.replace("؟", "").replace("?", ""))
            if ph is None:
                continue
            ph_text = re.sub(r"-(ye|e)\b", r"\1", ph.repr1).replace("-", "").strip()
            if not ph_text:
                continue
            wav_path = clips_dir / f"mana_ext_{kept_mana:05d}.wav"
            sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")
            rows.append(
                {
                    "path": str(wav_path.resolve().as_posix()),
                    "duration": round(dur, 3),
                    "transcript": ph_text,
                    "text_fa": text,
                    "source": "mana",
                    "speaker": "mana_studio",
                    "sim": 1.0,
                }
            )
            all_texts.append(text)
            kept_mana += 1
            if kept_mana % 300 == 0:
                print(f"  [mana+] collected {kept_mana}/{extra_mana}", flush=True)
    print(f"[mana+] Added {kept_mana} studio clips.", flush=True)

    # 3. Add Whisper-verified modern Persian YouTube clips (shard 2)
    if extra_youtube > 0:
        import torch
        _ = torch.cuda.is_available()
        from faster_whisper import WhisperModel

        print("Loading faster-whisper large-v3-turbo on CUDA for YouTube shard 2...", flush=True)
        asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
        transcripts = _load_persets_transcripts("PerSets/youtube-persian-asr")
        local_tar = Path(hf_hub_download(repo_id="PerSets/youtube-persian-asr", filename="data/unvalidated_2.tar", repo_type="dataset"))
        kept_yt = 0
        checked = 0
        with tarfile.open(local_tar, "r:*") as tf:
            for m in tf.getmembers():
                if kept_yt >= extra_youtube:
                    break
                if not m.isfile():
                    continue
                fname = Path(m.name).name
                if Path(fname).suffix.lower() not in {".mp3", ".wav", ".flac", ".ogg", ".opus"}:
                    continue
                text = transcripts.get(fname, "").strip()
                if len(text) < 12 or len(text) > 140 or not re.search(r"[\u0600-\u06FF]", text):
                    continue
                aud_f = tf.extractfile(m)
                if not aud_f:
                    continue
                wav = denoise_and_trim_24k(raw_bytes=aud_f.read())
                if wav is None:
                    continue
                dur = len(wav) / SAMPLE_RATE
                if not (2.2 <= dur <= 9.5):
                    continue
                checked += 1
                wav16 = resample_poly(wav, 2, 3).astype(np.float32)
                segs, _ = asr.transcribe(wav16, language="fa", beam_size=1, vad_filter=False)
                heard = " ".join(s.text.strip() for s in segs).strip()
                sim = SequenceMatcher(None, norm_for_cmp(text), norm_for_cmp(heard)).ratio()
                if sim < min_whisper_sim:
                    continue
                ph = frontend.phonemize(text.replace("؟", "").replace("?", ""))
                if ph is None:
                    continue
                ph_text = re.sub(r"-(ye|e)\b", r"\1", ph.repr1).replace("-", "").strip()
                if not ph_text:
                    continue
                wav_path = clips_dir / f"yt2_{kept_yt:05d}.wav"
                sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")
                rows.append(
                    {
                        "path": str(wav_path.resolve().as_posix()),
                        "duration": round(dur, 3),
                        "transcript": ph_text,
                        "text_fa": text,
                        "source": "youtube",
                        "speaker": f"youtube_{fname[:5]}",
                        "sim": round(sim, 3),
                    }
                )
                all_texts.append(text)
                kept_yt += 1
                if kept_yt % 100 == 0:
                    print(f"  [yt2] verified {kept_yt}/{extra_youtube} (checked {checked})", flush=True)
        print(f"[yt2] Added {kept_yt} Whisper-verified clips.", flush=True)

    # Keep only multi-utterance speakers so prompt != target is 100% guaranteed
    spk_counts = Counter(r["speaker"] for r in rows)
    clean_rows = [r for r in rows if spk_counts[r["speaker"]] >= 2]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(clean_rows))
    shuffled = [clean_rows[int(i)] for i in perm]
    n_valid = max(100, min(250, int(len(shuffled) * 0.05)))
    valid_rows = shuffled[:n_valid]
    train_rows = shuffled[n_valid:]

    for name, subset in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        p = out_dir / name
        with p.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(subset)} rows ({sum(r['duration'] for r in subset)/60:.1f} min) -> {p}", flush=True)

    sys.path.insert(0, str(Path("skills/hakim-farsi/scripts").resolve()))
    from extract_style_corpus import analyze_corpus  # type: ignore

    report = analyze_corpus(all_texts, top_k=400)
    update_skill_corpus.parent.mkdir(parents=True, exist_ok=True)
    update_skill_corpus.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated Hakim Farsi Skill corpus ({report['total_tokens']} tokens, {report['unique_tokens']} unique).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand unified Hakim clean Persian corpus.")
    parser.add_argument("--extra-mana", type=int, default=3000)
    parser.add_argument("--extra-youtube", type=int, default=600)
    args = parser.parse_args()
    expand(extra_mana=args.extra_mana, extra_youtube=args.extra_youtube)


if __name__ == "__main__":
    main()
