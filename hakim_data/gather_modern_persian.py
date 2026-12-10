"""Gather a large, diverse modern Persian speech corpus from CC0 Hugging Face shards.

Sources (all CC0, gated=False):
- PerSets/filimo-persian-asr  (Persian film & dubbed series: dramatic acting, diverse deep/soft voices)
- PerSets/youtube-persian-asr (Real modern Persian YouTube, interviews, podcasts)
- MahtaFetrat/Mana-TTS        (Clean 44.1 kHz studio human Persian)

Outputs:
1. 3,000+ clean 24 kHz WAV clips + phonemized train.jsonl & valid.jsonl for Hakim-FlowLM v2 training
2. 9+ clean, SNR-scored, 4.2s-trimmed real human voice prompts across the full vocal spectrum in assets/voices/
3. Updated live modern Persian style corpus in skills/hakim-farsi/references/live-corpus.json
"""

from __future__ import annotations

import argparse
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

from hakim_tts.frontend import HakimFrontend
from hakim_tts.symbols import SAMPLE_RATE


def estimate_f0_and_cleanliness(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[float, float] | None:
    """Return (median_f0_hz, voiced_clarity_score) for selecting ultra-clean voice prompts."""
    if len(audio) < sr * 2.5:
        return None
    x = audio.astype(np.float64) - np.mean(audio)
    win, hop = int(0.04 * sr), int(0.02 * sr)
    min_lag, max_lag = int(sr / 340.0), int(sr / 68.0)
    f0s: list[float] = []
    peaks: list[float] = []
    energies: list[float] = []
    for start in range(0, len(x) - win, hop):
        seg = x[start : start + win]
        e = float(np.mean(seg * seg))
        energies.append(e)
        if e < 2e-4:
            continue
        corr = np.correlate(seg, seg, mode="full")[win - 1 :]
        if corr[0] <= 0:
            continue
        sub = corr[min_lag:max_lag]
        if sub.size == 0:
            continue
        idx = int(np.argmax(sub))
        ratio = float(sub[idx] / corr[0])
        if ratio > 0.52:
            f0s.append(sr / (min_lag + idx))
            peaks.append(ratio)
    if len(f0s) < 18:
        return None
    # Reject clips with high noise floor or wildly erratic pitch (music/crowds)
    f0_arr = np.array(f0s)
    med_f0 = float(np.median(f0_arr))
    iqr = float(np.percentile(f0_arr, 75) - np.percentile(f0_arr, 25))
    if iqr > med_f0 * 0.45:
        return None
    noise_floor = float(np.percentile(energies, 15))
    speech_lvl = float(np.percentile(energies, 85))
    snr_proxy = speech_lvl / max(noise_floor, 1e-9)
    clarity = float(np.mean(peaks)) * min(1.0, np.log10(max(snr_proxy, 1.0)) / 2.5)
    return med_f0, clarity


def resample_to_24k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = audio.astype(np.float32)
    if orig_sr == SAMPLE_RATE:
        return audio
    g = gcd(SAMPLE_RATE, orig_sr)
    return resample_poly(audio, SAMPLE_RATE // g, orig_sr // g).astype(np.float32)


def decode_audio_bytes_24k(raw_bytes: bytes) -> np.ndarray | None:
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        return resample_to_24k(data, int(sr))
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return None
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
            input=raw_bytes,
            capture_output=True,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _load_persets_transcripts(repo: str) -> dict[str, str]:
    csv_path = Path(hf_hub_download(repo_id=repo, filename="unvalidated.csv", repo_type="dataset"))
    mapping: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
        is_tsv = "\t" in header
        for line in f:
            line = line.strip()
            if not line:
                continue
            if is_tsv:
                parts = line.split("\t")
                if len(parts) >= 3:
                    fname, sent = parts[1].strip(), parts[2].strip()
                elif len(parts) == 2:
                    fname, sent = parts[0].strip(), parts[1].strip()
                else:
                    continue
            else:
                if "," not in line:
                    continue
                fname, sent = line.split(",", 1)
                fname, sent = fname.strip(), sent.strip().strip('"')
            if fname and sent:
                mapping[Path(fname).name] = sent
    return mapping


def _collect_tar_shards(
    repo: str,
    shard_files: list[str],
    tag: str,
    max_clips: int,
    frontend: HakimFrontend,
    clips_dir: Path,
    rows: list[dict],
    voice_candidates: list[tuple[float, float, float, Path]],
    all_texts: list[str],
) -> int:
    print(f"[{tag}] Loading transcripts from {repo} ...", flush=True)
    transcripts = _load_persets_transcripts(repo)
    kept = 0
    for shard_file in shard_files:
        if kept >= max_clips:
            break
        print(f"[{tag}] Processing shard {shard_file} ...", flush=True)
        local_tar = Path(hf_hub_download(repo_id=repo, filename=shard_file, repo_type="dataset"))
        with tarfile.open(local_tar, "r:*") as tf:
            for m in tf.getmembers():
                if kept >= max_clips:
                    break
                if not m.isfile():
                    continue
                fname = Path(m.name).name
                if Path(fname).suffix.lower() not in {".mp3", ".wav", ".flac", ".ogg", ".opus"}:
                    continue
                text = transcripts.get(fname, "").strip()
                if len(text) < 12 or len(text) > 150 or not re.search(r"[\u0600-\u06FF]", text):
                    continue
                aud_f = tf.extractfile(m)
                if not aud_f:
                    continue

                wav = decode_audio_bytes_24k(aud_f.read())
                if wav is None:
                    continue
                dur = len(wav) / SAMPLE_RATE
                if not (2.4 <= dur <= 10.5):
                    continue
                rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
                if rms < 0.018:
                    continue
                peak = float(np.max(np.abs(wav)))
                if peak > 0.98:
                    wav = wav * (0.95 / peak)

                ph = frontend.phonemize(text.replace("؟", "").replace("?", ""))
                if ph is None:
                    continue
                ph_text = re.sub(r"-(ye|e)\b", r"\1", ph.repr1).replace("-", "").strip()
                if not ph_text:
                    continue

                wav_path = clips_dir / f"{tag}_{kept:05d}.wav"
                sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")
                rows.append(
                    {
                        "path": str(wav_path.resolve().as_posix()),
                        "duration": round(dur, 3),
                        "transcript": ph_text,
                        "text_fa": text,
                        "source": tag,
                        "speaker": f"{tag}_{kept:05d}",
                    }
                )
                all_texts.append(text)
                if 3.4 <= dur <= 7.5:
                    est = estimate_f0_and_cleanliness(wav, SAMPLE_RATE)
                    if est is not None and est[1] > 0.45:
                        voice_candidates.append((est[0], est[1], dur, wav_path))
                kept += 1
                if kept % 100 == 0:
                    print(f"  [{tag}] collected {kept}/{max_clips}", flush=True)
    print(f"[{tag}] Done: {kept} clean clips.", flush=True)
    return kept


def _collect_mana_parquets(
    shard_files: list[str],
    max_clips: int,
    frontend: HakimFrontend,
    clips_dir: Path,
    rows: list[dict],
    voice_candidates: list[tuple[float, float, float, Path]],
    all_texts: list[str],
) -> int:
    kept = 0
    for shard_file in shard_files:
        if kept >= max_clips:
            break
        print(f"[mana] Processing shard {shard_file} ...", flush=True)
        pq_path = Path(hf_hub_download(repo_id="MahtaFetrat/Mana-TTS", filename=shard_file, repo_type="dataset"))
        table = pq.read_table(pq_path)
        cols = set(table.column_names)
        text_col = "transcript" if "transcript" in cols else ("text" if "text" in cols else None)
        if not text_col or "audio" not in cols:
            continue
        sr_col = "samplerate" if "samplerate" in cols else ("sampling_rate" if "sampling_rate" in cols else None)

        for i in range(table.num_rows):
            if kept >= max_clips:
                break
            text = str(table[text_col][i].as_py() or "").strip()
            if len(text) < 12 or len(text) > 150 or not re.search(r"[\u0600-\u06FF]", text):
                continue
            arr = np.asarray(table["audio"][i].as_py(), dtype=np.float32)
            orig_sr = int(table[sr_col][i].as_py()) if sr_col else 44100
            wav = resample_to_24k(arr, orig_sr)
            dur = len(wav) / SAMPLE_RATE
            if not (2.4 <= dur <= 10.5):
                continue
            peak = float(np.max(np.abs(wav)))
            if peak > 0.98:
                wav = wav * (0.95 / peak)
            ph = frontend.phonemize(text.replace("؟", "").replace("?", ""))
            if ph is None:
                continue
            ph_text = re.sub(r"-(ye|e)\b", r"\1", ph.repr1).replace("-", "").strip()
            if not ph_text:
                continue

            wav_path = clips_dir / f"mana_{kept:05d}.wav"
            sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")
            rows.append(
                {
                    "path": str(wav_path.resolve().as_posix()),
                    "duration": round(dur, 3),
                    "transcript": ph_text,
                    "text_fa": text,
                    "source": "mana",
                    "speaker": "mana_studio",
                }
            )
            all_texts.append(text)
            if 3.4 <= dur <= 7.5:
                est = estimate_f0_and_cleanliness(wav, SAMPLE_RATE)
                if est is not None and est[1] > 0.50:
                    voice_candidates.append((est[0], est[1], dur, wav_path))
            kept += 1
            if kept % 100 == 0:
                print(f"  [mana] collected {kept}/{max_clips}", flush=True)
    print(f"[mana] Done: {kept} clean clips.", flush=True)
    return kept


def gather(
    out_dir: Path,
    voices_dir: Path,
    max_filimo: int = 1200,
    max_youtube: int = 1200,
    max_mana: int = 600,
    models_dir: Path = Path("assets/models"),
    update_skill_corpus: Path = Path("skills/hakim-farsi/references/live-corpus.json"),
) -> None:
    frontend = HakimFrontend(models_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    voices_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    voice_candidates: list[tuple[float, float, float, Path]] = []  # (f0, clarity, dur, path)
    all_texts: list[str] = []

    _collect_tar_shards(
        "PerSets/filimo-persian-asr",
        ["data/unvalidated_001.tar", "data/unvalidated_002.tar", "data/unvalidated_003.tar"],
        "filimo",
        max_filimo,
        frontend,
        clips_dir,
        rows,
        voice_candidates,
        all_texts,
    )
    _collect_tar_shards(
        "PerSets/youtube-persian-asr",
        ["data/unvalidated_1.tar", "data/unvalidated_2.tar", "data/unvalidated_3.tar"],
        "youtube",
        max_youtube,
        frontend,
        clips_dir,
        rows,
        voice_candidates,
        all_texts,
    )
    _collect_mana_parquets(
        ["dataset/dataset_part_001.parquet", "dataset/dataset_part_002.parquet"],
        max_mana,
        frontend,
        clips_dir,
        rows,
        voice_candidates,
        all_texts,
    )

    if not rows:
        raise RuntimeError("No Persian training clips were collected.")

    # Interleave sources cleanly and hold out 5% stratified validation set
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(rows))
    shuffled = [rows[int(i)] for i in idx]
    n_valid = max(40, min(200, int(len(shuffled) * 0.05)))
    valid_rows = shuffled[:n_valid]
    train_rows = shuffled[n_valid:]

    for name, subset in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        p = out_dir / name
        with p.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        total_min = sum(r["duration"] for r in subset) / 60.0
        print(f"Wrote {len(subset)} rows ({total_min:.1f} min) -> {p}", flush=True)

    # Pick the CLEANEST (highest clarity score) real human voice in each vocal band, trimmed to <= 4.5s
    voice_bands = {
        "anime_villain_bass": (72.0, 98.0),
        "deep_male_villain": (98.0, 112.0),
        "baritone_narrator": (112.0, 126.0),
        "modern_male": (126.0, 142.0),
        "young_male": (142.0, 160.0),
        "deep_female": (162.0, 184.0),
        "warm_female": (185.0, 206.0),
        "modern_female": (207.0, 232.0),
        "soft_female": (233.0, 285.0),
    }
    for vname, (lo, hi) in voice_bands.items():
        cands = [c for c in voice_candidates if lo <= c[0] < hi]
        if not cands:
            continue
        # Sort by clarity descending so we pick the cleanest studio/clear recording in this pitch band
        cands.sort(key=lambda c: c[1], reverse=True)
        chosen = cands[0]
        wav, sr = sf.read(str(chosen[3]), dtype="float32")
        wav = wav[: int(4.5 * sr)]
        dst = voices_dir / f"{vname}.wav"
        sf.write(str(dst), wav, sr, subtype="PCM_16")
        print(f"Selected voice '{vname:18s}' (F0={chosen[0]:5.1f} Hz, clarity={chosen[1]:.2f}, {len(wav)/sr:.1f}s) -> {dst}", flush=True)

    sys.path.insert(0, str(Path("skills/hakim-farsi/scripts").resolve()))
    from extract_style_corpus import analyze_corpus  # type: ignore

    report = analyze_corpus(all_texts, top_k=250)
    update_skill_corpus.parent.mkdir(parents=True, exist_ok=True)
    update_skill_corpus.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated Hakim Farsi Skill live corpus ({report['total_tokens']} tokens, {report['unique_tokens']} unique) -> {update_skill_corpus}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gather large modern Persian CC0 dataset for Hakim-FlowLM v2.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/hakim_modern_fa_v2"))
    parser.add_argument("--voices-dir", type=Path, default=Path("assets/voices"))
    parser.add_argument("--max-filimo", type=int, default=1200)
    parser.add_argument("--max-youtube", type=int, default=1200)
    parser.add_argument("--max-mana", type=int, default=600)
    args = parser.parse_args()
    gather(
        out_dir=args.out_dir,
        voices_dir=args.voices_dir,
        max_filimo=args.max_filimo,
        max_youtube=args.max_youtube,
        max_mana=args.max_mana,
    )


if __name__ == "__main__":
    main()
