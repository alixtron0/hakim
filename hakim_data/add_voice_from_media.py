"""Extract a studio-clean 4.4s voice-cloning prompt from any local video/audio file.

Usage:
    python -m hakim_data.add_voice_from_media --input path/to/cj_clip.mp4 --name real_cj --start 5.0 --duration 4.4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
import soundfile as sf

from hakim_data.build_clean_v3 import denoise_and_trim_24k
from hakim_tts.symbols import SAMPLE_RATE


def extract_voice_prompt(
    input_path: Path,
    name: str,
    voices_dir: Path = Path("assets/voices"),
    start_sec: float = 0.0,
    duration_sec: float = 4.4,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_sec:.2f}", "-t", f"{duration_sec + 0.6:.2f}",
        "-i", str(input_path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "wav", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg failed reading {input_path}: {proc.stderr.decode(errors='ignore')[-300:]}")

    cleaned = denoise_and_trim_24k(raw_bytes=proc.stdout)
    if cleaned is None:
        raise RuntimeError("Clip was too quiet or too short after trimming.")

    cleaned = cleaned[: int(duration_sec * SAMPLE_RATE)]
    fade = min(int(0.015 * SAMPLE_RATE), len(cleaned) // 4)
    if fade > 0:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
        cleaned[-fade:] *= ramp

    voices_dir.mkdir(parents=True, exist_ok=True)
    dst = voices_dir / f"{name}.wav"
    sf.write(str(dst), cleaned, SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved studio-clean voice prompt '{name}' ({len(cleaned)/SAMPLE_RATE:.2f}s) -> {dst}")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a clean 4.4s character voice prompt from any video/audio.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--name", required=True, help="Voice name (e.g. real_tony_stark, real_cj, real_keoxer)")
    parser.add_argument("--start", type=float, default=0.0, help="Start timestamp in seconds")
    parser.add_argument("--duration", type=float, default=4.4, help="Prompt length in seconds (3.5-4.5 recommended)")
    args = parser.parse_args()
    extract_voice_prompt(args.input, args.name, start_sec=args.start, duration_sec=args.duration)


if __name__ == "__main__":
    main()
