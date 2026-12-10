"""Scale up Hakim's unified corpus with SPEAKER-BALANCED diverse Persian film & YouTube actors.

Caps single-speaker mana_studio at ~30% of the training set so the model sharpens
multi-speaker zero-shot voice cloning across hundreds of distinct voices instead of
drifting toward one narrator.
"""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import tarfile

from huggingface_hub import hf_hub_download
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from hakim_data.build_clean_v3 import denoise_and_trim_24k, norm_for_cmp
from hakim_data.gather_modern_persian import _load_persets_transcripts
from hakim_tts.frontend import HakimFrontend
from hakim_tts.symbols import SAMPLE_RATE


def scale_balanced(
    corpus_dir: Path = Path("data/hakim_corpus"),
    extra_filimo: int = 900,
    extra_youtube: int = 900,
    min_whisper_sim: float = 0.76,
    mana_cap_ratio: float = 0.32,
    models_dir: Path = Path("assets/models"),
) -> None:
    import torch
    _ = torch.cuda.is_available()
    from faster_whisper import WhisperModel

    clips_dir = corpus_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen_paths: set[str] = set()
    for mf in (corpus_dir / "train.jsonl", corpus_dir / "valid.jsonl"):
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
    print(f"Loaded {len(rows)} existing clean clips from {corpus_dir}.", flush=True)

    print("Loading faster-whisper large-v3-turbo on CUDA...", flush=True)
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    frontend = HakimFrontend(models_dir)

    def add_tar(repo: str, shard: str, tag: str, prefix: str, limit: int) -> int:
        transcripts = _load_persets_transcripts(repo)
        local_tar = Path(hf_hub_download(repo_id=repo, filename=shard, repo_type="dataset"))
        kept, checked = 0, 0
        with tarfile.open(local_tar, "r:*") as tf:
            for m in tf.getmembers():
                if kept >= limit:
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
                wav_path = clips_dir / f"{prefix}_{kept:05d}.wav"
                sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")
                rows.append(
                    {
                        "path": str(wav_path.resolve().as_posix()),
                        "duration": round(dur, 3),
                        "transcript": ph_text,
                        "text_fa": text,
                        "source": tag,
                        "speaker": f"{tag}_{fname[:5]}",
                        "sim": round(sim, 3),
                    }
                )
                kept += 1
                if kept % 150 == 0:
                    print(f"  [{prefix}] verified {kept}/{limit} (checked {checked})", flush=True)
        print(f"[{prefix}] Added {kept} Whisper-verified clips.", flush=True)
        return kept

    add_tar("PerSets/filimo-persian-asr", "data/unvalidated_002.tar", "filimo", "filimo2", extra_filimo)
    add_tar("PerSets/youtube-persian-asr", "data/unvalidated_3.tar", "youtube", "yt3", extra_youtube)

    # Speaker-balanced selection: keep ALL multi-utterance diverse speakers + cap single-narrator Mana at ~32%
    spk_counts = Counter(r["speaker"] for r in rows)
    diverse = [r for r in rows if r["speaker"] != "mana_studio" and spk_counts[r["speaker"]] >= 2]
    mana = [r for r in rows if r["speaker"] == "mana_studio"]

    rng = np.random.default_rng(42)
    max_mana = int(len(diverse) * (mana_cap_ratio / max(1.0 - mana_cap_ratio, 0.1)))
    if len(mana) > max_mana:
        pick_idx = rng.choice(len(mana), size=max_mana, replace=False)
        mana = [mana[int(i)] for i in pick_idx]

    balanced = diverse + mana
    perm = rng.permutation(len(balanced))
    shuffled = [balanced[int(i)] for i in perm]
    n_valid = max(120, min(300, int(len(shuffled) * 0.05)))
    valid_rows = shuffled[:n_valid]
    train_rows = shuffled[n_valid:]

    n_spks = len({r["speaker"] for r in balanced})
    print(
        f"Balanced corpus: {len(diverse)} diverse film/YouTube + {len(mana)} studio Mana "
        f"= {len(balanced)} total clips across {n_spks} multi-utterance speakers.",
        flush=True,
    )
    for name, subset in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        p = corpus_dir / name
        with p.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(subset)} rows ({sum(r['duration'] for r in subset)/60:.1f} min) -> {p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale Hakim corpus with speaker-balanced Persian actors.")
    parser.add_argument("--extra-filimo", type=int, default=900)
    parser.add_argument("--extra-youtube", type=int, default=900)
    args = parser.parse_args()
    scale_balanced(extra_filimo=args.extra_filimo, extra_youtube=args.extra_youtube)


if __name__ == "__main__":
    main()
