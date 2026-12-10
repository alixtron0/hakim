"""HakimTTS ONNX Inference Engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf

from .frontend import HakimFrontend, parse_script_lines, split_sentences
from .symbols import BASE_VOICES, SAMPLE_RATE
from .voices import STYLE_PRESETS, VOICE_PRESETS, VoicePreset, apply_timbre_shaping


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    phonemes: list[str]
    repr1: list[str]
    audio_sec: float
    elapsed_sec: float
    rtf: float


class HakimTTS:
    """Fast, offline Persian + English TTS engine built on tiny-ava / HakimVoca."""

    def __init__(
        self,
        models_dir: str | Path = "assets/models",
        onnx_name: str = "tiny-ava-v2.onnx",
        num_threads: int = 4,
        custom_lexicon: dict[str, str] | None = None,
    ):
        self.models_dir = Path(models_dir)
        self.frontend = HakimFrontend(self.models_dir, custom_lexicon=custom_lexicon)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, num_threads)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.tts_sess = ort.InferenceSession(
            str(self.models_dir / onnx_name),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def synthesize(
        self,
        text: str,
        voice: str = "mana_natural",
        style: str = "conversational",
        speed: float | None = None,
        pitch_shift: float | None = None,
        pitch_range: float | None = None,
        pause_sec: float = 0.12,
    ) -> SynthesisResult:
        preset = VOICE_PRESETS.get(voice)
        if preset is None:
            if voice in BASE_VOICES:
                preset = VoicePreset(name=voice, label_fa=voice, base_voice=voice)
            else:
                raise ValueError(f"Unknown voice '{voice}'. Available: {sorted(VOICE_PRESETS.keys())}")

        style_mod = STYLE_PRESETS.get(style, STYLE_PRESETS["neutral"])
        eff_speed = float(np.clip((speed if speed is not None else preset.speed) * style_mod.speed_mult, 0.45, 2.2))
        eff_pitch_shift = float((pitch_shift if pitch_shift is not None else preset.pitch_shift) + style_mod.pitch_shift_add)
        eff_pitch_range = float(np.clip((pitch_range if pitch_range is not None else preset.pitch_range) * style_mod.pitch_range_mult, 0.5, 2.0))
        voice_id = BASE_VOICES.index(preset.base_voice)

        sentences = split_sentences(text)
        if not sentences:
            raise ValueError("Input text contains no pronounceable content.")

        t0 = time.perf_counter()
        waves: list[np.ndarray] = []
        phones_out: list[str] = []
        repr_out: list[str] = []
        gap = np.zeros(int(SAMPLE_RATE * pause_sec), dtype=np.float32)

        for sent in sentences:
            ph = self.frontend.phonemize(sent)
            if ph is None:
                continue
            outputs = self.tts_sess.run(
                None,
                {
                    "tokens": ph.ids[None, :],
                    "stress": ph.stress[None, :],
                    "voice": np.array([voice_id], dtype=np.int64),
                    "speed": np.array([eff_speed], dtype=np.float32),
                    "pitch_shift": np.array([eff_pitch_shift], dtype=np.float32),
                    "pitch_range": np.array([eff_pitch_range], dtype=np.float32),
                },
            )
            wave = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            peak = float(np.max(np.abs(wave))) if wave.size else 0.0
            if peak > 0.98:
                wave = wave * (0.98 / peak)
            waves.append(wave)
            phones_out.append(" ".join(ph.symbols))
            repr_out.append(ph.repr1)

        if not waves:
            raise ValueError("Could not phonemize any sentence in input text.")

        chunks: list[np.ndarray] = []
        for idx, w in enumerate(waves):
            chunks.append(w)
            if idx < len(waves) - 1 and gap.size:
                chunks.append(gap)
        full = np.concatenate(chunks)
        full = apply_timbre_shaping(full, SAMPLE_RATE, preset)

        elapsed = time.perf_counter() - t0
        audio_sec = len(full) / SAMPLE_RATE
        rtf = elapsed / max(audio_sec, 1e-6)
        return SynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            phonemes=phones_out,
            repr1=repr_out,
            audio_sec=audio_sec,
            elapsed_sec=elapsed,
            rtf=rtf,
        )

    def synthesize_script(
        self,
        script: str,
        default_voice: str = "mana_natural",
        default_style: str = "conversational",
        turn_pause_sec: float = 0.28,
    ) -> SynthesisResult:
        """Synthesize multi-voice scripts annotated with [voice:...] and [style:...]."""
        lines = parse_script_lines(script, default_voice=default_voice, default_style=default_style)
        if not lines:
            raise ValueError("Script is empty.")

        t0 = time.perf_counter()
        segments: list[np.ndarray] = []
        all_phones: list[str] = []
        all_repr: list[str] = []
        gap = np.zeros(int(SAMPLE_RATE * turn_pause_sec), dtype=np.float32)

        for idx, (voice, style, body) in enumerate(lines):
            res = self.synthesize(body, voice=voice, style=style)
            segments.append(res.audio)
            if idx < len(lines) - 1 and gap.size:
                segments.append(gap)
            all_phones.extend(res.phonemes)
            all_repr.extend(res.repr1)

        full = np.concatenate(segments)
        elapsed = time.perf_counter() - t0
        audio_sec = len(full) / SAMPLE_RATE
        return SynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            phonemes=all_phones,
            repr1=all_repr,
            audio_sec=audio_sec,
            elapsed_sec=elapsed,
            rtf=elapsed / max(audio_sec, 1e-6),
        )

    @staticmethod
    def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), audio, sample_rate, subtype="PCM_16")
        return out
