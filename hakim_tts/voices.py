"""Voice character presets, style modifiers, and lightweight DSP timbre shaping."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass(frozen=True)
class VoicePreset:
    name: str
    label_fa: str
    base_voice: str
    pitch_shift: float = 0.0
    pitch_range: float = 1.05
    speed: float = 1.0
    bass_db: float = 0.0
    air_db: float = 0.0
    warmth_cutoff_hz: float | None = None
    description: str = ""


@dataclass(frozen=True)
class StyleModifier:
    name: str
    speed_mult: float = 1.0
    pitch_shift_add: float = 0.0
    pitch_range_mult: float = 1.0


VOICE_PRESETS: dict[str, VoicePreset] = {
    "mana_natural": VoicePreset(
        name="mana_natural",
        label_fa="مانا — صدای طبیعی و محاوره‌ای زن",
        base_voice="mana",
        pitch_shift=0.0,
        pitch_range=1.08,
        speed=1.0,
        description="Real studio Persian female voice, natural everyday delivery.",
    ),
    "parisa_warm": VoicePreset(
        name="parisa_warm",
        label_fa="پریسا — صدای گرم زن",
        base_voice="parisa",
        pitch_shift=0.0,
        pitch_range=1.05,
        speed=1.0,
        description="Warm Persian female voice.",
    ),
    "voa_male": VoicePreset(
        name="voa_male",
        label_fa="راوی مرد — شفاف و استاندارد",
        base_voice="voa_man",
        pitch_shift=-0.04,
        pitch_range=1.05,
        speed=1.0,
        description="Clear Persian male narrator.",
    ),
    "villain_deep": VoicePreset(
        name="villain_deep",
        label_fa="ویلن انیمه — صدای بم و خفن مرد",
        base_voice="voa_man",
        pitch_shift=-0.32,
        pitch_range=1.22,
        speed=0.90,
        bass_db=4.5,
        warmth_cutoff_hz=6200.0,
        description="Deep, dark, commanding male voice inspired by anime antagonists.",
    ),
    "soft_female": VoicePreset(
        name="soft_female",
        label_fa="زن لطیف و آرام",
        base_voice="mana",
        pitch_shift=0.08,
        pitch_range=0.96,
        speed=0.94,
        air_db=2.5,
        description="Soft, gentle, soothing female voice.",
    ),
    "deep_female": VoicePreset(
        name="deep_female",
        label_fa="زن بم و مقتدر",
        base_voice="mana",
        pitch_shift=-0.20,
        pitch_range=1.12,
        speed=0.95,
        bass_db=3.0,
        warmth_cutoff_hz=7200.0,
        description="Low, confident, husky female voice.",
    ),
    "anime_narrator": VoicePreset(
        name="anime_narrator",
        label_fa="دوبله دراماتیک / انیمه",
        base_voice="voa_man",
        pitch_shift=-0.16,
        pitch_range=1.28,
        speed=0.96,
        bass_db=2.5,
        description="Expressive dramatic dubbing narrator.",
    ),
    "maya_en": VoicePreset(
        name="maya_en",
        label_fa="مایا — انگلیسی",
        base_voice="en_f2",
        pitch_shift=0.0,
        pitch_range=1.05,
        speed=1.0,
        description="American English female voice.",
    ),
}

STYLE_PRESETS: dict[str, StyleModifier] = {
    "neutral": StyleModifier("neutral", 1.0, 0.0, 1.0),
    "conversational": StyleModifier("conversational", 1.03, 0.0, 1.05),
    "dramatic": StyleModifier("dramatic", 0.90, -0.05, 1.18),
    "villain": StyleModifier("villain", 0.88, -0.10, 1.15),
    "soft": StyleModifier("soft", 0.94, 0.04, 0.92),
    "whisper": StyleModifier("whisper", 0.90, 0.03, 0.85),
    "energetic": StyleModifier("energetic", 1.10, 0.06, 1.15),
    "angry": StyleModifier("angry", 1.04, -0.04, 1.25),
    "sad": StyleModifier("sad", 0.88, -0.06, 0.88),
}


def apply_timbre_shaping(audio: np.ndarray, sample_rate: int, preset: VoicePreset) -> np.ndarray:
    """Apply subtle zero-phase EQ shaping for character presets without artifacts."""
    if len(audio) < 64:
        return audio
    out = audio.astype(np.float64, copy=True)

    if preset.bass_db != 0.0:
        sos_low = butter(2, 240.0 / (sample_rate / 2.0), btype="low", output="sos")
        low = sosfiltfilt(sos_low, out)
        gain = 10.0 ** (preset.bass_db / 20.0) - 1.0
        out = out + low * gain

    if preset.air_db != 0.0:
        sos_high = butter(2, 4200.0 / (sample_rate / 2.0), btype="high", output="sos")
        high = sosfiltfilt(sos_high, out)
        gain = 10.0 ** (preset.air_db / 20.0) - 1.0
        out = out + high * gain

    if preset.warmth_cutoff_hz is not None and preset.warmth_cutoff_hz < sample_rate * 0.45:
        sos_lp = butter(2, preset.warmth_cutoff_hz / (sample_rate / 2.0), btype="low", output="sos")
        out = 0.72 * out + 0.28 * sosfiltfilt(sos_lp, out)

    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)
