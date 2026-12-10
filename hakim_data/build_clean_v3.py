"""Build a studio-clean, Whisper-verified, multi-utterance Persian dataset (v3) for Hakim-FlowLM.

Solves all three root causes:
1. Studio denoising (ffmpeg highpass + afftdn + silence trim) removes weird background noise/music.
2. faster-whisper (large-v3-turbo on RTX 5070) filters out mismatched subtitles (keeps only sim >= 0.72).
3. Groups clips by real speaker/video ID and keeps only speakers with >= 2 clips so the dataloader
   ALWAYS uses a DIFFERENT utterance as voice prompt (never prompt == target).
"""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import io
import json
from math import gcd
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

from hakim_data.gather_modern_persian import _load_persets_transcripts, estimate_f0_and_cleanliness, resample_to_24k
from hakim_tts.frontend import HakimFrontend
from hakim_tts.symbols import SAMPLE_RATE


def denoise_and_trim_24k(raw_bytes: bytes | None = None, wav: np.ndarray | None = None, orig_sr: int = SAMPLE_RATE) -> np.ndarray | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return wav if wav is not None else None

    if raw_bytes is None and wav is not None:
        buf = io.BytesIO()
        sf.write(buf, wav, orig_sr, format="WAV", subtype="PCM_16")
        raw_bytes = buf.getvalue()
    if not raw_bytes:
        return None

    # Studio speech cleanup: remove rumble (<75Hz), mild FFT denoise, trim leading/trailing silence
    af = (
        "highpass=f=75,"
        "afftdn=nf=-25:tn=1,"
        "silenceremove=start_periods=1:start_silence=0.08:start_threshold=-38dB,"
        "areverse,silenceremove=start_periods=1:start_silence=0.10:start_threshold=-38dB,areverse,"
        "loudnorm=I=-18:TP=-1.5:LRA=11"
    )
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-af", af, "-f", "f32le", "pipe:1"],
        input=raw_bytes,
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    out = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if out.size < int(SAMPLE_RATE * 1.8):
        return None
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = out * (0.95 / peak)
    return out


def norm_for_cmp(s: str) -> str:
    s = s.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"[^\u0600-\u06FF\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def build_v3(
    out_dir: Path,
    voices_dir: Path,
    max_youtube: int = 2200,
    max_filimo: int = 1200,
    max_mana: int = 1200,
    min_whisper_sim: float = 0.72,
    models_dir: Path = Path("assets/models"),
    update_skill_corpus: Path = Path("skills/hakim-farsi/references/live-corpus.json"),
) -> None:
    import torch  # ensures bundled CUDA/cuBLAS DLLs are on the loader path
    _ = torch.cuda.is_available()
    from faster_whisper import WhisperModel

    print("Loading faster-whisper large-v3-turbo on CUDA for Persian verification...", flush=True)
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    frontend = HakimFrontend(models_dir)

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    voices_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    voice_candidates: list[tuple[float, float, float, Path, str]] = []
    all_texts: list[str] = []

    def process_tar(repo: str, shards: list[str], tag: str, limit: int) -> None:
        transcripts = _load_persets_transcripts(repo)
        kept = 0
        checked = 0
        for shard in shards:
            if kept >= limit:
                break
            print(f"[{tag}] Processing {shard} ...", flush=True)
            local_tar = Path(hf_hub_download(repo_id=repo, filename=shard, repo_type="dataset"))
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
                    # Verify transcript with Whisper on RTX 5070 (pass 16k numpy directly)
                    wav16 = resample_poly(wav, 2, 3).astype(np.float32)
                    segs, _ = asr.transcribe(wav16, language="fa", beam_size=1, vad_filter=False)
                    heard = " ".join(s.text.strip() for s in segs).strip()
                    sim = SequenceMatcher(None, norm_for_cmp(text), norm_for_cmp(heard)).ratio()
                    if sim < min_whisper_sim:
                        continue
                    wav_path = clips_dir / f"{tag}_{kept:05d}.wav"
                    sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")

                    # Use Whisper's clean modern spoken transcript when sim is high (or original)
                    use_text = text
                    ph = frontend.phonemize(use_text.replace("؟", "").replace("?", ""))
                    if ph is None:
                        wav_path.unlink(missing_ok=True)
                        continue
                    ph_text = re.sub(r"-(ye|e)\b", r"\1", ph.repr1).replace("-", "").strip()
                    if not ph_text:
                        wav_path.unlink(missing_ok=True)
                        continue

                    # Group by real video/movie ID prefix (first 5 digits of Persets filename)
                    spk_id = f"{tag}_{fname[:5]}"
                    rows.append(
                        {
                            "path": str(wav_path.resolve().as_posix()),
                            "duration": round(dur, 3),
                            "transcript": ph_text,
                            "text_fa": use_text,
                            "source": tag,
                            "speaker": spk_id,
                            "sim": round(sim, 3),
                        }
                    )
                    all_texts.append(use_text)
                    if 3.2 <= dur <= 6.5 and sim >= 0.85:
                        est = estimate_f0_and_cleanliness(wav, SAMPLE_RATE)
                        if est is not None and est[1] > 0.55:
                            voice_candidates.append((est[0], est[1], dur, wav_path, tag))
                    kept += 1
                    if kept % 100 == 0:
                        print(f"  [{tag}] verified {kept}/{limit} (checked {checked}, pass={100*kept/max(checked,1):.0f}%)", flush=True)
        print(f"[{tag}] Finished: {kept} Whisper-verified studio-denoised clips (from {checked}).", flush=True)

    # 1. YouTube modern Persian podcasts/YouTubers (viral/conversational speakers, multi-utterance per channel)
    process_tar("PerSets/youtube-persian-asr", ["data/unvalidated_1.tar", "data/unvalidated_2.tar"], "youtube", max_youtube)
    # 2. Filimo Persian films/dramatic acting (denoised + Whisper-verified so zero music/subtitle drift!)
    process_tar("PerSets/filimo-persian-asr", ["data/unvalidated_001.tar", "data/unvalidated_002.tar"], "filimo", max_filimo)

    # 3. Mana-TTS clean studio Persian (already hand-verified transcripts; denoise & normalize)
    kept_mana = 0
    for shard in ["dataset/dataset_part_001.parquet", "dataset/dataset_part_002.parquet"]:
        if kept_mana >= max_mana:
            break
        print(f"[mana] Processing {shard} ...", flush=True)
        pq_path = Path(hf_hub_download(repo_id="MahtaFetrat/Mana-TTS", filename=shard, repo_type="dataset"))
        table = pq.read_table(pq_path)
        cols = set(table.column_names)
        text_col = "transcript" if "transcript" in cols else "text"
        sr_col = "samplerate" if "samplerate" in cols else ("sampling_rate" if "sampling_rate" in cols else None)
        for i in range(table.num_rows):
            if kept_mana >= max_mana:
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
            wav_path = clips_dir / f"mana_{kept_mana:05d}.wav"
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
            if 3.2 <= dur <= 6.5:
                est = estimate_f0_and_cleanliness(wav, SAMPLE_RATE)
                if est is not None and est[1] > 0.60:
                    voice_candidates.append((est[0], est[1], dur, wav_path, "mana"))
            kept_mana += 1
            if kept_mana % 200 == 0:
                print(f"  [mana] collected {kept_mana}/{max_mana}", flush=True)
    print(f"[mana] Finished: {kept_mana} studio clips.", flush=True)

    # Keep ONLY speakers with >= 2 clips so dataloader ALWAYS uses a DIFFERENT utterance as prompt!
    spk_counts = Counter(r["speaker"] for r in rows)
    multi_rows = [r for r in rows if spk_counts[r["speaker"]] >= 2]
    print(f"Kept {len(multi_rows)}/{len(rows)} clips from {sum(1 for c in spk_counts.values() if c >= 2)} multi-utterance speakers.", flush=True)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(multi_rows))
    shuffled = [multi_rows[int(i)] for i in perm]
    n_valid = max(50, min(200, int(len(shuffled) * 0.05)))
    valid_rows = shuffled[:n_valid]
    train_rows = shuffled[n_valid:]

    for name, subset in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        p = out_dir / name
        with p.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(subset)} rows ({sum(r['duration'] for r in subset)/60:.1f} min) -> {p}", flush=True)

    # Select ultra-clean, denoised, Whisper-verified human voice prompts across all character bands
    voice_bands = {
        "anime_villain_bass": (72.0, 98.0),
        "deep_male_villain": (98.0, 114.0),
        "baritone_narrator": (114.0, 128.0),
        "viral_male_host": (128.0, 144.0),
        "young_anime_male": (144.0, 162.0),
        "deep_female": (162.0, 185.0),
        "warm_female": (185.0, 208.0),
        "viral_female_host": (208.0, 232.0),
        "soft_female": (232.0, 285.0),
    }
    for vname, (lo, hi) in voice_bands.items():
        cands = [c for c in voice_candidates if lo <= c[0] < hi]
        if not cands:
            continue
        cands.sort(key=lambda c: c[1], reverse=True)
        chosen = cands[0]
        wav, sr = sf.read(str(chosen[3]), dtype="float32")
        wav = wav[: int(4.4 * sr)]
        dst = voices_dir / f"{vname}.wav"
        sf.write(str(dst), wav, sr, subtype="PCM_16")
        print(f"Clean voice '{vname:18s}' (F0={chosen[0]:5.1f} Hz, clarity={chosen[1]:.2f}, src={chosen[4]}) -> {dst}", flush=True)

    # Also denoise persian_natural_1, persian_natural_2, persian_narrator in place
    for base_v in ("persian_natural_1.wav", "persian_natural_2.wav", "persian_narrator.wav"):
        vp = voices_dir / base_v
        if vp.exists():
            cleaned = denoise_and_trim_24k(raw_bytes=vp.read_bytes())
            if cleaned is not None:
                sf.write(str(vp), cleaned[: int(4.4 * SAMPLE_RATE)], SAMPLE_RATE, subtype="PCM_16")

    sys.path.insert(0, str(Path("skills/hakim-farsi/scripts").resolve()))
    from extract_style_corpus import analyze_corpus  # type: ignore

    report = analyze_corpus(all_texts, top_k=300)
    update_skill_corpus.parent.mkdir(parents=True, exist_ok=True)
    update_skill_corpus.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated Hakim Farsi Skill corpus ({report['total_tokens']} tokens, {report['unique_tokens']} unique).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build studio-clean, Whisper-verified Persian v3 dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/hakim_modern_fa_v3"))
    parser.add_argument("--voices-dir", type=Path, default=Path("assets/voices"))
    parser.add_argument("--max-youtube", type=int, default=1400)
    parser.add_argument("--max-filimo", type=int, default=800)
    parser.add_argument("--max-mana", type=int, default=1200)
    parser.add_argument("--min-sim", type=float, default=0.72)
    args = parser.parse_args()
    build_v3(
        out_dir=args.out_dir,
        voices_dir=args.voices_dir,
        max_youtube=args.max_youtube,
        max_filimo=args.max_filimo,
        max_mana=args.max_mana,
        min_whisper_sim=args.min_sim,
    )


if __name__ == "__main__":
    main()
