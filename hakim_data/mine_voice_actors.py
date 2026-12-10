"""Mine expressive, high-acting-energy Persian voice actor prompts from our clean corpus.

Unlike simple pitch-only selection, this scores every candidate clip by:
- Vocal clarity (harmonic-to-noise ratio / clean voice)
- Acting expressiveness (F0 pitch dynamic range & energy dynamics — real voice acting, not flat reading!)
- Ideal prompt duration (3.6–4.5s) and clean speech-to-silence ratio
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import soundfile as sf

from hakim_data.build_clean_v3 import denoise_and_trim_24k
from hakim_tts.symbols import SAMPLE_RATE


def analyze_acting_profile(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict | None:
    if len(audio) < int(sr * 3.0):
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
        if e < 2.5e-4:
            continue
        corr = np.correlate(seg, seg, mode="full")[win - 1 :]
        if corr[0] <= 0:
            continue
        sub = corr[min_lag:max_lag]
        if sub.size == 0:
            continue
        idx = int(np.argmax(sub))
        ratio = float(sub[idx] / corr[0])
        if ratio > 0.55:
            f0s.append(sr / (min_lag + idx))
            peaks.append(ratio)

    if len(f0s) < 28:
        return None

    f0_arr = np.array(f0s)
    med_f0 = float(np.median(f0_arr))
    p10, p90 = float(np.percentile(f0_arr, 10)), float(np.percentile(f0_arr, 90))
    # Expressiveness = healthy pitch range in semitones (real voice acting = 4 to 11 semitones)
    semitone_span = 12.0 * float(np.log2(max(p90, 1.0) / max(p10, 1.0)))
    if semitone_span > 14.0:  # reject erratic/noisy pitch jumps
        return None

    noise_floor = float(np.percentile(energies, 12))
    speech_lvl = float(np.percentile(energies, 88))
    snr_proxy = speech_lvl / max(noise_floor, 1e-9)
    clarity = float(np.mean(peaks)) * min(1.0, np.log10(max(snr_proxy, 1.0)) / 2.2)

    # Acting score rewards BOTH studio clarity AND expressive vocal dynamics
    acting_score = clarity * (0.65 + 0.35 * min(semitone_span / 8.0, 1.25))
    return {
        "f0": med_f0,
        "semitones": semitone_span,
        "clarity": clarity,
        "acting_score": acting_score,
        "voiced_ratio": len(f0s) / max(len(energies), 1),
    }


def mine_voice_actors(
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
            prof = analyze_acting_profile(wav, sr)
            if prof is None or prof["clarity"] < 0.62 or prof["voiced_ratio"] < 0.35:
                continue
            prof["path"] = p
            prof["source"] = r.get("source", "unknown")
            candidates.append(prof)

    print(f"Scanned corpus: {len(candidates)} studio-clean expressive voice-actor candidates.", flush=True)

    # Diverse Persian Voice Actor archetypes (real film/YouTube/studio speakers)
    archetypes = [
        # (name, f0_lo, f0_hi, min_semitones, preferred_sources)
        ("actor_anime_villain", 78.0, 106.0, 3.5, {"filimo", "youtube"}),
        ("actor_cinema_trailer", 104.0, 120.0, 3.0, {"filimo", "youtube"}),
        ("actor_keoxer_hype", 118.0, 140.0, 5.0, {"youtube", "filimo"}),
        ("actor_dramatic_hero", 136.0, 158.0, 4.5, {"filimo", "youtube"}),
        ("actor_female_dramatic", 165.0, 192.0, 4.5, {"filimo", "youtube", "mana"}),
        ("actor_storyteller_warm", 190.0, 212.0, 3.5, {"mana", "youtube"}),
        ("actor_female_hype", 212.0, 238.0, 5.0, {"youtube", "filimo", "mana"}),
        ("actor_female_soft", 238.0, 285.0, 3.0, {"mana", "filimo"}),
    ]

    used_paths: set[Path] = set()
    for name, lo, hi, min_st, pref_src in archetypes:
        pool = [
            c for c in candidates
            if lo <= c["f0"] < hi and c["semitones"] >= min_st and c["path"] not in used_paths
        ]
        if not pool:
            pool = [c for c in candidates if lo <= c["f0"] < hi and c["path"] not in used_paths]
        if not pool:
            continue
        # Boost preferred sources (e.g. YouTube/Filimo for hype/anime, Mana for warm/soft)
        pool.sort(
            key=lambda c: c["acting_score"] * (1.12 if c["source"] in pref_src else 1.0),
            reverse=True,
        )
        best = pool[0]
        used_paths.add(best["path"])
        wav, sr = sf.read(str(best["path"]), dtype="float32")
        cleaned = denoise_and_trim_24k(wav=wav, orig_sr=sr)
        if cleaned is None:
            cleaned = wav
        # Cap to 4.4s clean window with 15ms cosine fade-out so prompt never ends on a click
        cleaned = cleaned[: int(4.4 * SAMPLE_RATE)]
        fade = min(int(0.015 * SAMPLE_RATE), len(cleaned) // 4)
        if fade > 0:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
            cleaned[-fade:] *= ramp
        dst = voices_dir / f"{name}.wav"
        sf.write(str(dst), cleaned, SAMPLE_RATE, subtype="PCM_16")
        print(
            f"Voice Actor '{name:22s}' | F0={best['f0']:5.1f} Hz | span={best['semitones']:4.1f} st | "
            f"clarity={best['clarity']:.2f} | src={best['source']:7s} -> {dst}",
            flush=True,
        )


if __name__ == "__main__":
    mine_voice_actors()
