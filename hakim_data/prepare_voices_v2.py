"""Transcribe and catalog all male, female, and famous reference voices for Hakim V2."""

from __future__ import annotations

import json
from pathlib import Path

from faster_whisper import WhisperModel
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

VOICE_CATEGORIES: dict[str, dict[str, str]] = {
    # Male voices
    "baritone_narrator": {"category": "male", "label_fa": "راوی مرد بم و سینمایی"},
    "modern_male": {"category": "male", "label_fa": "مرد امروزی و طبیعی"},
    "young_male": {"category": "male", "label_fa": "مرد جوان و پرانرژی"},
    "persian_narrator": {"category": "male", "label_fa": "راوی استاندارد فارسی"},
    "studio_male_happy_hype": {"category": "male", "label_fa": "مرد استودیویی پرانرژی"},
    "studio_male_angry_action": {"category": "male", "label_fa": "مرد استودیویی اکشن و حماسی"},
    "actor_storyteller_warm": {"category": "male", "label_fa": "قصه‌گوی مرد گرم و صمیمی"},
    "actor_dramatic_hero": {"category": "male", "label_fa": "قهرمان دراماتیک (دوبله)"},
    "reels_explainer_pro": {"category": "male", "label_fa": "توضیح‌دهنده حرفه‌ای ریلز (مرد)"},
    "reels_mystery_dark": {"category": "male", "label_fa": "راوی رازآلود و تاریک"},
    "viral_male_host": {"category": "male", "label_fa": "مجری وایرال ریلز (مرد)"},
    "deep_male_villain": {"category": "male", "label_fa": "ویلن بم و مقتدر"},
    "actor_anime_villain": {"category": "male", "label_fa": "ویلن انیمه (دوبله)"},
    "anime_villain_bass": {"category": "male", "label_fa": "ویلن انیمه بیس‌دار"},
    "young_anime_male": {"category": "male", "label_fa": "کاراکتر جوان انیمه"},
    # Female voices
    "studio_female_bright": {"category": "female", "label_fa": "زن استودیویی شفاف و پرانرژی"},
    "studio_female_intense": {"category": "female", "label_fa": "زن استودیویی دراماتیک و جدی"},
    "modern_female": {"category": "female", "label_fa": "زن امروزی و طبیعی"},
    "warm_female": {"category": "female", "label_fa": "زن گرم و صمیمی"},
    "soft_female": {"category": "female", "label_fa": "زن لطیف و آرام"},
    "deep_female": {"category": "female", "label_fa": "زن بم و مقتدر"},
    "actor_female_dramatic": {"category": "female", "label_fa": "بازیگر زن دراماتیک"},
    "actor_female_hype": {"category": "female", "label_fa": "مجری زن پرانرژی"},
    "actor_female_soft": {"category": "female", "label_fa": "راوی زن نرم و داستانی"},
    "reels_female_explainer": {"category": "female", "label_fa": "توضیح‌دهنده ریلز (زن)"},
    "viral_female_host": {"category": "female", "label_fa": "مجری وایرال ریلز (زن)"},
    # Famous / pop-culture voices
    "aria_keoxer_clean": {"category": "famous", "label_fa": "آریا کئوکسر (یوتیوبر معروف)"},
    "actor_keoxer_hype": {"category": "famous", "label_fa": "سبک کئوکسر پرانرژی"},
    "parsa_lip_clean": {"category": "famous", "label_fa": "پارسا لیپ (معروف)"},
    "actor_parsalip": {"category": "famous", "label_fa": "سبک پارسا لیپ"},
    "actor_tony_stark_style": {"category": "famous", "label_fa": "سبک تونی استارک (دوبله)"},
    "game_cj_street": {"category": "famous", "label_fa": "سبک CJ (GTA San Andreas)"},
    "game_jason_gta6": {"category": "famous", "label_fa": "سبک جیسون (GTA 6)"},
    "game_narrator_epic": {"category": "famous", "label_fa": "راوی حماسی بازی‌ها"},
    "actor_cinema_trailer": {"category": "famous", "label_fa": "صدای تریلر سینمایی هالیوود"},
    "reels_in_this_world": {"category": "famous", "label_fa": "صدای ترند «تو دنیایی که...»"},
}

MAX_REF_SEC = 7.5


def build_voice_cache(voices_dir: Path = Path("assets/voices")) -> None:
    wm = WhisperModel("mobiuslabsgmbh/faster-whisper-large-v3-turbo", device="cpu", compute_type="int8")
    cache: dict[str, dict] = {}
    wavs = sorted(voices_dir.glob("*.wav"))
    print(f"Processing {len(wavs)} reference voices in {voices_dir}...", flush=True)

    for p in wavs:
        wav, sr = sf.read(str(p), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        dur = len(wav) / sr
        if dur > MAX_REF_SEC:
            wav = wav[: int(MAX_REF_SEC * sr)]
            sf.write(str(p), wav, sr, subtype="PCM_16")
            dur = len(wav) / sr

        wav16 = resample_poly(wav, 16000, sr).astype(np.float32) if sr != 16000 else wav
        segs, info = wm.transcribe(wav16, beam_size=3)
        text = " ".join(s.text.strip() for s in segs).strip()
        meta = VOICE_CATEGORIES.get(p.stem, {"category": "other", "label_fa": p.stem})
        cache[p.stem] = {
            "ref_text": text,
            "lang": info.language,
            "duration": round(dur, 2),
            "category": meta["category"],
            "label_fa": meta["label_fa"],
        }
        print(f"  [{meta['category']:6s}] {p.stem:26s} ({dur:.1f}s, {info.language}): {text[:60]}", flush=True)

    out = voices_dir / "_ref_text_cache.json"
    out.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved voice catalog and ref_text cache -> {out}", flush=True)


if __name__ == "__main__":
    build_voice_cache()
