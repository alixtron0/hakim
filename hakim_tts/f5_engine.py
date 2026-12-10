"""Hakim Flagship 335M F5-TTS Persian Engine (Persian-IPA-to-Speech-F5 + ByT5 IPA + Vocos).

Upgrades Hakim from the 109M CPU model to a 335M Diffusion/Flow-Matching neural model
conditioned directly on exact Persian Unicode IPA (a/e/o vowels, ezafe, Tehrani & Isfahani accents)
with automatic Whisper reference-IPA caching for all voices in assets/voices/.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .accents import apply_accent
from .neural_engine import (
    PAUSE_TAG_RE,
    SAMPLE_RATE,
    VOICE_MODES,
    apply_cosine_fades,
    apply_studio_mastering,
    level_chunk_loudness,
    natural_gap,
)


@dataclass
class F5SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    ipa_lines: list[str]
    audio_sec: float
    elapsed_sec: float
    rtf: float
    mode: str
    accent: str

    @property
    def phoneme_lines(self) -> list[str]:
        return self.ipa_lines


class HakimF5TTS:
    """335M F5-TTS Diffusion/Flow-Matching Persian TTS with exact Unicode IPA & accent control."""

    def __init__(
        self,
        voices_dir: str | Path = "assets/voices",
        device: str = "auto",
    ):
        import torch
        import torchaudio

        # Bypass torchcodec DLL requirement on Windows by routing torchaudio.load through soundfile
        def _sf_load(uri, *args, **kwargs):
            data, sr = sf.read(str(uri), dtype="float32")
            t = torch.from_numpy(data)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            else:
                t = t.T
            return t, int(sr)

        torchaudio.load = _sf_load
        from persian_ipa_to_speech_f5 import PersianIPAToSpeechF5, PersianTextToIPA

        self.voices_dir = Path(voices_dir)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.g2p = PersianTextToIPA(device=self.device)
        self.tts = PersianIPAToSpeechF5(device=self.device)
        self._cache_file = self.voices_dir / "_ref_ipa_cache.json"
        self._ref_cache: dict[str, dict[str, str]] = {}
        if self._cache_file.exists():
            try:
                self._ref_cache = json.loads(self._cache_file.read_text(encoding="utf-8"))
            except Exception:
                self._ref_cache = {}
        self._asr = None

    def available_voices(self) -> dict[str, Path]:
        if not self.voices_dir.exists():
            return {}
        return {p.stem: p for p in sorted(self.voices_dir.glob("*.wav"))}

    def clear_voice_cache(self, name: str | None = None) -> None:
        if name is None:
            self._ref_cache.clear()
        else:
            self._ref_cache.pop(name, None)

    def _resolve_voice(self, voice: str | Path) -> Path:
        p = Path(voice)
        if p.exists() and p.is_file():
            return p
        voices = self.available_voices()
        if str(voice) in voices:
            return voices[str(voice)]
        if voices:
            return next(iter(voices.values()))
        raise FileNotFoundError(f"Voice '{voice}' not found in {self.voices_dir}")

    def _get_ref_ipa(self, voice_path: Path) -> str:
        key = voice_path.stem
        if key in self._ref_cache and self._ref_cache[key].get("ipa"):
            return self._ref_cache[key]["ipa"]

        if self._asr is None:
            from faster_whisper import WhisperModel

            self._asr = WhisperModel(
                "large-v3-turbo",
                device=self.device,
                compute_type="float16" if self.device == "cuda" else "int8",
            )

        wav, sr = sf.read(str(voice_path), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=-1)
        wav16 = resample_poly(wav, 16000, int(sr)).astype(np.float32) if sr != 16000 else wav
        segs, _ = self._asr.transcribe(wav16, language="fa", beam_size=3)
        ref_text = " ".join(s.text.strip() for s in segs).strip()
        ref_ipa = self.g2p.convert(ref_text) if ref_text else ""

        self._ref_cache[key] = {"text": ref_text, "ipa": ref_ipa}
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._cache_file.write_text(json.dumps(self._ref_cache, ensure_ascii=False, indent=2), encoding="utf-8")
        return ref_ipa

    def synthesize(
        self,
        text: str,
        voice: str | Path = "baritone_narrator",
        mode: str = "reels_viral",
        accent: str = "tehrani",
        speed: float | None = None,
        pause_sec: float | None = None,
        mastering: bool = True,
    ) -> F5SynthesisResult:
        vm = VOICE_MODES.get(mode, VOICE_MODES["reels_viral"])
        eff_speed = float(np.clip(speed if speed is not None else vm.speed, 0.75, 1.35))
        eff_pause = float(pause_sec if pause_sec is not None else vm.pause_sec)

        voice_path = self._resolve_voice(voice)
        ref_ipa = self._get_ref_ipa(voice_path)

        # Append 0.25s clean silence to reference audio so the last reference word never bleeds into generation
        ref_w, ref_sr = sf.read(str(voice_path), dtype="float32")
        if ref_w.ndim > 1:
            ref_w = np.mean(ref_w, axis=-1)
        pad_ref = np.concatenate([ref_w, np.zeros(int(0.25 * ref_sr), dtype=np.float32)])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rtf:
            padded_ref_path = Path(rtf.name)
        sf.write(str(padded_ref_path), pad_ref, ref_sr, subtype="PCM_16")

        segments = PAUSE_TAG_RE.split(text)
        t0 = time.perf_counter()
        raw_items: list[tuple[str, float]] = []
        for idx, seg in enumerate(segments):
            if idx % 2 == 1:
                try:
                    p_val = float(np.clip(float(seg), 0.05, 2.0))
                except ValueError:
                    p_val = eff_pause
                if raw_items:
                    raw_items[-1] = (raw_items[-1][0], p_val)
                continue
            cleaned = re.sub(r"\s+", " ", seg).strip()
            if not cleaned:
                continue
            accented = apply_accent(cleaned, accent=accent)
            raw_items.append((accented, eff_pause))

        if not raw_items:
            raise ValueError("Input text is empty.")

        generated: list[np.ndarray] = []
        pauses_after: list[float] = []
        ipa_lines: list[str] = []

        try:
            for fa_chunk, p_after in raw_items:
                target_ipa = self.g2p.convert(fa_chunk)
                ipa_lines.append(target_ipa)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_out = Path(tf.name)
                try:
                    self.tts.synthesize(
                        target_ipa,
                        reference_audio=str(padded_ref_path),
                        reference_ipa=ref_ipa,
                        output=str(tmp_out),
                    )
                    wav, sr = sf.read(str(tmp_out), dtype="float32")
                    if wav.ndim > 1:
                        wav = np.mean(wav, axis=-1)
                    if sr != SAMPLE_RATE:
                        wav = resample_poly(wav, SAMPLE_RATE, int(sr)).astype(np.float32)
                    generated.append(apply_cosine_fades(wav, SAMPLE_RATE))
                    pauses_after.append(p_after)
                finally:
                    tmp_out.unlink(missing_ok=True)
        finally:
            padded_ref_path.unlink(missing_ok=True)

        generated = level_chunk_loudness(generated)
        parts: list[np.ndarray] = []
        for i, w in enumerate(generated):
            parts.append(w)
            if i < len(generated) - 1:
                g = natural_gap(pauses_after[i], SAMPLE_RATE)
                if g.size:
                    parts.append(g)

        full = np.concatenate(parts)
        full = apply_studio_mastering(
            full,
            SAMPLE_RATE,
            speed=eff_speed,
            filter_chain=vm.mastering_filter if mastering else None,
        )
        peak = float(np.max(np.abs(full))) if full.size else 0.0
        if peak > 0.98:
            full = full * (0.97 / peak)

        elapsed = time.perf_counter() - t0
        audio_sec = len(full) / SAMPLE_RATE
        return F5SynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            ipa_lines=ipa_lines,
            audio_sec=audio_sec,
            elapsed_sec=elapsed,
            rtf=elapsed / max(audio_sec, 1e-6),
            mode=vm.name,
            accent=accent,
        )

    def synthesize_script(
        self,
        script: str,
        default_voice: str | Path = "baritone_narrator",
        default_mode: str = "reels_viral",
        default_accent: str = "tehrani",
        mastering: bool = True,
    ) -> F5SynthesisResult:
        tag_re = re.compile(r"\[(voice|style|mode|accent):([^\]]+)\]")
        t0 = time.perf_counter()
        cur_voice = str(default_voice)
        cur_mode = default_mode
        cur_accent = default_accent
        waves: list[np.ndarray] = []
        ipa_all: list[str] = []

        for raw_line in script.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            for kind, val in tag_re.findall(line):
                v = val.strip()
                if kind == "voice":
                    cur_voice = v
                elif kind in {"style", "mode"}:
                    cur_mode = v
                elif kind == "accent":
                    cur_accent = v
            spoken = tag_re.sub("", line).strip()
            if not spoken:
                continue
            res = self.synthesize(
                spoken,
                voice=cur_voice,
                mode=cur_mode,
                accent=cur_accent,
                mastering=mastering,
            )
            waves.append(res.audio)
            ipa_all.extend(res.ipa_lines)

        if not waves:
            raise ValueError("Script contains no speakable lines.")

        waves = level_chunk_loudness(waves)
        parts: list[np.ndarray] = []
        for i, w in enumerate(waves):
            parts.append(w)
            if i < len(waves) - 1:
                g = natural_gap(0.22, SAMPLE_RATE)
                if g.size:
                    parts.append(g)
        full = np.concatenate(parts)
        elapsed = time.perf_counter() - t0
        audio_sec = len(full) / SAMPLE_RATE
        return F5SynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            ipa_lines=ipa_all,
            audio_sec=audio_sec,
            elapsed_sec=elapsed,
            rtf=elapsed / max(audio_sec, 1e-6),
            mode=cur_mode,
            accent=cur_accent,
        )

    @staticmethod
    def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), audio, sample_rate, subtype="PCM_16")
        return out
