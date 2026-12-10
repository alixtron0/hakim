"""Mine 8 iconic Reels, Explainer, Hero, and Game-Character voice archetypes from data/hakim_corpus/.

Uses acoustic fingerprinting (F0 pitch, spectral centroid brightness, speaking rate,
dynamic semitone range, and harmonic clarity) to pick distinct, studio-denoised voices:
- reels_in_this_world    ("In a world..." / "تو دنیایی که..." epic Reels hook)
- reels_explainer_pro    (Crisp trending Reels/Shorts male explainer)
- reels_female_explainer (Crisp trending Reels/Shorts female explainer)
- reels_mystery_dark     (Dark psychology / true-crime suspense Reels voice)
- actor_tony_stark_style (Charismatic, witty, fast-talking tech hero vibe)
- game_cj_street         (CJ GTA San Andreas street-smart expressive swagger vibe)
- game_jason_gta6        (Jason GTA 6 gritty, cool, rugged male vibe)
- game_narrator_epic     (Dark fantasy / epic game lore narrator)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import soundfile as sf

from hakim_data.build_clean_v3 import denoise_and_trim_24k
from hakim_data.mine_voice_actors import analyze_acting_profile
from hakim_tts.symbols import SAMPLE_RATE


def acoustic_features(audio: np.ndarray, sr: int = SAMPLE_RATE, text_len: int = 40) -> dict | None:
    prof = analyze_acting_profile(audio, sr)
    if prof is None or prof["clarity"] < 0.60 or prof["voiced_ratio"] < 0.35:
        return None
    # Spectral centroid (Hz): lower = darker/warmer/grittier, higher = brighter/crisper
    spec = np.abs(np.fft.rfft(audio.astype(np.float64)))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)
    centroid = float(np.sum(freqs * spec) / max(float(np.sum(spec)), 1e-9))
    dur = len(audio) / sr
    chars_per_sec = text_len / max(dur, 0.5)
    prof["centroid"] = centroid
    prof["cps"] = chars_per_sec
    return prof


def mine_pop_voices(
    corpus_dir: Path = Path("data/hakim_corpus"),
    voices_dir: Path = Path("assets/voices"),
) -> None:
    voices_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []

    for mf in (corpus_dir / "train.jsonl", corpus_dir / "valid.jsonl"):
        if not mf.exists():
            continue
        for line in mf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            dur = float(r.get("duration", 0.0))
            if not (3.3 <= dur <= 7.0):
                continue
            p = Path(r["path"])
            if not p.exists():
                continue
            wav, sr = sf.read(str(p), dtype="float32")
            feat = acoustic_features(wav, sr, text_len=len(r.get("text_fa", "")))
            if feat is None:
                continue
            feat["path"] = p
            feat["source"] = r.get("source", "unknown")
            candidates.append(feat)

    print(f"Analyzed {len(candidates)} expressive studio candidates for pop-culture archetypes.", flush=True)

    # Define custom scoring functions per archetype for genuinely distinct vocal personalities
    archetypes = [
        (
            "reels_in_this_world",
            lambda c: (78 <= c["f0"] <= 104) and c["clarity"] >= 0.64,
            lambda c: c["clarity"] * 1.4 - (c["centroid"] / 3000.0) * 0.4 + (0.15 if c["source"] == "filimo" else 0.0),
        ),
        (
            "game_narrator_epic",
            lambda c: (84 <= c["f0"] <= 108) and c["semitones"] >= 4.0,
            lambda c: c["acting_score"] * 1.2 - (c["centroid"] / 3000.0) * 0.35,
        ),
        (
            "reels_mystery_dark",
            lambda c: (95 <= c["f0"] <= 116) and c["cps"] <= 16.5,
            lambda c: c["clarity"] * 1.3 - (c["centroid"] / 3000.0) * 0.3 + (0.1 if c["source"] == "youtube" else 0.0),
        ),
        (
            "game_jason_gta6",
            lambda c: (100 <= c["f0"] <= 118) and c["source"] in {"filimo", "youtube"},
            lambda c: c["acting_score"] * 1.2 + (0.15 if c["source"] == "filimo" else 0.0) - abs(c["cps"] - 14.0) * 0.02,
        ),
        (
            "game_cj_street",
            lambda c: (112 <= c["f0"] <= 132) and c["semitones"] >= 6.0 and c["source"] in {"filimo", "youtube"},
            lambda c: c["acting_score"] * 1.1 + (c["semitones"] / 12.0) * 0.45 + (c["cps"] / 20.0) * 0.2,
        ),
        (
            "actor_tony_stark_style",
            lambda c: (118 <= c["f0"] <= 138) and c["cps"] >= 13.0 and c["semitones"] >= 5.5,
            lambda c: c["acting_score"] * 1.15 + (c["centroid"] / 2500.0) * 0.25 + (c["cps"] / 18.0) * 0.25,
        ),
        (
            "reels_explainer_pro",
            lambda c: (118 <= c["f0"] <= 142) and c["clarity"] >= 0.70,
            lambda c: c["clarity"] * 1.5 + (c["centroid"] / 2600.0) * 0.2 + (0.15 if c["source"] == "youtube" else 0.0),
        ),
        (
            "reels_female_explainer",
            lambda c: (198 <= c["f0"] <= 232) and c["clarity"] >= 0.78,
            lambda c: c["clarity"] * 1.4 + (c["cps"] / 18.0) * 0.25 + (c["semitones"] / 12.0) * 0.2,
        ),
    ]

    used: set[Path] = set()
    for name, pred, score_fn in archetypes:
        pool = [c for c in candidates if pred(c) and c["path"] not in used]
        if not pool:
            pool = [c for c in candidates if c["path"] not in used]
        if not pool:
            continue
        pool.sort(key=score_fn, reverse=True)
        best = pool[0]
        used.add(best["path"])

        wav, sr = sf.read(str(best["path"]), dtype="float32")
        cleaned = denoise_and_trim_24k(wav=wav, orig_sr=sr)
        if cleaned is None:
            cleaned = wav
        cleaned = cleaned[: int(4.4 * SAMPLE_RATE)]
        fade = min(int(0.015 * SAMPLE_RATE), len(cleaned) // 4)
        if fade > 0:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
            cleaned[-fade:] *= ramp

        dst = voices_dir / f"{name}.wav"
        sf.write(str(dst), cleaned, SAMPLE_RATE, subtype="PCM_16")
        print(
            f"Added '{name:23s}' | F0={best['f0']:5.1f} Hz | span={best['semitones']:4.1f} st | "
            f"bright={best['centroid']:6.0f} Hz | cps={best['cps']:4.1f} | src={best['source']} -> {dst}",
            flush=True,
        )


if __name__ == "__main__":
    mine_pop_voices()
