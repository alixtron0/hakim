"""Ingest modern Persian videos, podcasts, voice notes, or anime dubs into:
1) Hakim TTS training manifests (24 kHz WAV clips + Persian text + a/e/o IPA phonemes + speaker/style tags)
2) Hakim Farsi Skill live corpus (real modern Persian vocabulary & spoken phrasing)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

from hakim_tts.frontend import HakimFrontend
from hakim_tts.symbols import SAMPLE_RATE

MEDIA_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".mp4", ".mkv", ".webm", ".mov"}


def extract_clean_wav(src: Path, dst: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found on PATH.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-i", str(src),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-af", "highpass=f=65,loudnorm=I=-18:TP=-1.5:LRA=11",
        "-c:a", "pcm_s16le", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src.name}: {res.stderr[-400:]}")
    return dst


def segment_vad(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_sec: float = 1.8,
    max_sec: float = 11.5,
    frame_ms: int = 30,
    silence_db: float = -36.0,
    min_silence_sec: float = 0.35,
) -> list[tuple[int, int]]:
    """Lightweight energy VAD that cuts speech on natural pauses."""
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return []
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    voiced = db > silence_db

    min_sil_frames = max(1, int(min_silence_sec * 1000 / frame_ms))
    segments: list[tuple[int, int]] = []
    start: int | None = None
    sil_run = 0

    for i, is_v in enumerate(voiced):
        if is_v:
            if start is None:
                start = max(0, i - 2)
            sil_run = 0
        elif start is not None:
            sil_run += 1
            dur_sec = (i - start) * frame_ms / 1000.0
            if sil_run >= min_sil_frames or dur_sec >= max_sec:
                end = min(n_frames, i - sil_run + 3)
                if (end - start) * frame_ms / 1000.0 >= min_sec:
                    segments.append((start * frame_len, end * frame_len))
                start = None
                sil_run = 0

    if start is not None:
        end = n_frames
        if (end - start) * frame_ms / 1000.0 >= min_sec:
            segments.append((start * frame_len, end * frame_len))

    # Split any overly long segment at its quietest point
    final: list[tuple[int, int]] = []
    max_samples = int(max_sec * sr)
    for s, e in segments:
        while e - s > max_samples:
            mid_lo = s + int(max_samples * 0.55)
            mid_hi = min(e, s + max_samples)
            window = np.abs(audio[mid_lo:mid_hi])
            cut = mid_lo + int(np.argmin(window))
            final.append((s, cut))
            s = cut
        if (e - s) / sr >= min_sec:
            final.append((s, e))
    return final


def transcribe_clips(clip_paths: list[Path], whisper_model: str = "large-v3-turbo", device: str = "auto") -> list[str]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run: uv pip install faster-whisper"
        ) from exc

    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(whisper_model, device=device, compute_type=compute)
    texts: list[str] = []
    for cp in clip_paths:
        segs, _ = model.transcribe(str(cp), language="fa", vad_filter=True, beam_size=5)
        text = " ".join(seg.text.strip() for seg in segs).strip()
        texts.append(text)
    return texts


def ingest_media(
    input_path: Path,
    out_dir: Path,
    speaker: str,
    style: str = "conversational",
    models_dir: Path = Path("assets/models"),
    transcribe: bool = False,
    whisper_model: str = "large-v3-turbo",
    device: str = "auto",
    update_skill_corpus: Path | None = None,
) -> Path:
    files = [input_path] if input_path.is_file() else sorted(p for p in input_path.rglob("*") if p.suffix.lower() in MEDIA_EXTS)
    if not files:
        raise ValueError(f"No media files found in {input_path}")

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_clean_wavs"

    clip_paths: list[Path] = []
    clip_durations: list[float] = []

    for f_idx, src in enumerate(files):
        wav_path = extract_clean_wav(src, tmp_dir / f"{f_idx:04d}_{src.stem}.wav")
        audio, sr = sf.read(str(wav_path), dtype="float32")
        segs = segment_vad(audio, sr=sr)
        for s_idx, (a, b) in enumerate(segs):
            cp = clips_dir / f"{speaker}_{f_idx:04d}_{s_idx:04d}.wav"
            sf.write(str(cp), audio[a:b], sr, subtype="PCM_16")
            clip_paths.append(cp)
            clip_durations.append((b - a) / sr)

    texts = transcribe_clips(clip_paths, whisper_model=whisper_model, device=device) if transcribe else [""] * len(clip_paths)
    frontend = HakimFrontend(models_dir) if transcribe else None

    manifest_path = out_dir / "manifest.jsonl"
    written = 0
    with manifest_path.open("w", encoding="utf-8") as mf:
        for cp, dur, txt in zip(clip_paths, clip_durations, texts):
            phonemes = ""
            repr1 = ""
            if frontend and txt:
                ph = frontend.phonemize(txt)
                if ph:
                    phonemes = " ".join(ph.symbols)
                    repr1 = ph.repr1
            row = {
                "audio_path": str(cp.as_posix()),
                "duration": round(dur, 3),
                "speaker": speaker,
                "style": style,
                "text": txt,
                "repr1": repr1,
                "phonemes": phonemes,
            }
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(f"Ingested {written} clips ({sum(clip_durations)/60:.1f} min) for speaker='{speaker}' -> {manifest_path}")

    if update_skill_corpus and transcribe:
        sys.path.insert(0, str(Path("skills/hakim-farsi/scripts").resolve()))
        from extract_style_corpus import analyze_corpus  # type: ignore

        report = analyze_corpus([t for t in texts if t])
        update_skill_corpus.parent.mkdir(parents=True, exist_ok=True)
        update_skill_corpus.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Updated Hakim Farsi skill corpus -> {update_skill_corpus}")

    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest modern Persian audio/video for Hakim TTS & Skill.")
    parser.add_argument("--input", required=True, type=Path, help="Video/audio file or directory")
    parser.add_argument("--out", required=True, type=Path, help="Output dataset directory")
    parser.add_argument("--speaker", required=True, help="Character/speaker name (e.g. villain_anime_1)")
    parser.add_argument("--style", default="conversational", help="Style label (conversational, villain, soft, dramatic, ...)")
    parser.add_argument("--transcribe", action="store_true", help="Run faster-whisper Persian ASR + Hakim G2P")
    parser.add_argument("--whisper-model", default="large-v3-turbo")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--update-skill-corpus", type=Path, default=None, help="Also feed transcripts into Hakim Farsi skill")
    args = parser.parse_args()

    ingest_media(
        input_path=args.input,
        out_dir=args.out,
        speaker=args.speaker,
        style=args.style,
        transcribe=args.transcribe,
        whisper_model=args.whisper_model,
        device=args.device,
        update_skill_corpus=args.update_skill_corpus,
    )


if __name__ == "__main__":
    main()
