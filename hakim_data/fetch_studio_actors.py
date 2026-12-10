"""Fetch open-license 48 kHz anechoic studio voice-actor prompts from ylacombe/expresso.

Produces crystal-clear, zero-noise professional actor prompts for cross-lingual Persian
Reels/Shorts/Anime synthesis in assets/voices/.
"""

from __future__ import annotations

import io
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from hakim_data.gather_modern_persian import resample_to_24k
from hakim_tts.symbols import SAMPLE_RATE


def fetch_expresso_actors(voices_dir: Path = Path("assets/voices")) -> None:
    voices_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading ylacombe/expresso shard 0 (48 kHz anechoic studio actors)...", flush=True)
    pq_path = Path(hf_hub_download(repo_id="ylacombe/expresso", filename="read/train-00000-of-00012.parquet", repo_type="dataset"))
    table = pq.read_table(pq_path)
    cols = table.column_names
    print(f"Columns: {cols} | rows={table.num_rows}", flush=True)

    # Targets: (output_name, speaker_id, style_substring)
    # In Expresso: ex01, ex03 = male studio actors; ex02, ex04 = female studio actors
    targets = [
        ("studio_hero_confident", "ex01", "enunciated"),
        ("studio_intense_villain", "ex03", "default"),
        ("studio_whisper_mystery", "ex01", "whisper"),
        ("studio_energetic_creator", "ex01", "happy"),
        ("studio_female_explainer", "ex02", "enunciated"),
        ("studio_female_warm", "ex04", "default"),
    ]
    found: set[str] = set()

    for i in range(table.num_rows):
        if len(found) == len(targets):
            break
        spk = str(table["speaker_id"][i].as_py() or "")
        sty = str(table["style"][i].as_py() or "").lower()
        for out_name, want_spk, want_sty in targets:
            if out_name in found:
                continue
            if spk == want_spk and want_sty in sty:
                aud_cell = table["audio"][i].as_py()
                raw_bytes = aud_cell.get("bytes") if isinstance(aud_cell, dict) else None
                if not raw_bytes:
                    continue
                wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                wav24 = resample_to_24k(wav, int(sr))
                dur = len(wav24) / SAMPLE_RATE
                if not (3.2 <= dur <= 8.0):
                    continue
                wav24 = wav24[: int(4.4 * SAMPLE_RATE)]
                peak = float(np.max(np.abs(wav24)))
                if peak > 0.96:
                    wav24 = wav24 * (0.95 / peak)
                fade = min(int(0.015 * SAMPLE_RATE), len(wav24) // 4)
                if fade > 0:
                    ramp = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
                    wav24[-fade:] *= ramp
                dst = voices_dir / f"{out_name}.wav"
                sf.write(str(dst), wav24, SAMPLE_RATE, subtype="PCM_16")
                found.add(out_name)
                print(f"Saved studio actor '{out_name:24s}' (spk={spk}, style={sty}, {len(wav24)/SAMPLE_RATE:.1f}s) -> {dst}", flush=True)


if __name__ == "__main__":
    fetch_expresso_actors()
