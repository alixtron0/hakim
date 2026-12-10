"""Hakim V2 Flagship Engine (Fine-tuned 600M Qwen3-0.6B Diffusion Speech LLM).

Direct native Persian UTF-8 synthesis with zero broken G2P, 8-codebook 24kHz
HiggsAudioV2 neural codec, cached zero-shot cloning for male/female/famous
voices, and voice design via natural instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .accents import apply_accent
from .frontend import int_to_persian_words
from .neural_engine import (
    PAUSE_TAG_RE,
    SAMPLE_RATE,
    VOICE_MODES,
    apply_cosine_fades,
    apply_studio_mastering,
    level_chunk_loudness,
    natural_gap,
)

DEFAULT_V2_CHECKPOINT = Path("checkpoints/hakim_v2")


def normalize_persian_v2(text: str) -> str:
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه").replace("ؤ", "و")
    text = text.replace("أ", "ا").replace("إ", "ا").replace("\u200f", "").replace("\ufeff", "")
    text = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    text = re.sub(r"\d+", lambda m: f" {int_to_persian_words(int(m.group(0)))} ", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if text and text[-1] not in ".!؟?؛":
        text += "."
    return text


def split_persian_sentences(text: str, max_chars: int = 160) -> list[str]:
    out: list[str] = []
    for para in [p.strip() for p in re.split(r"\n+", text) if p.strip()]:
        sents = [s.strip() for s in re.findall(r"[^.!؟?؛]+[.!؟?؛]*", para) if s.strip()]
        buf = ""
        for s in sents:
            if buf and len(buf) + len(s) + 1 <= max_chars:
                buf = f"{buf} {s}".strip()
            else:
                if buf:
                    out.append(buf)
                buf = s
        if buf:
            out.append(buf)
    return out


@dataclass
class OmniVoiceSynthesisResult:
    audio: np.ndarray
    sample_rate: int
    lines: list[str]
    audio_sec: float
    elapsed_sec: float
    rtf: float
    mode: str
    accent: str

    @property
    def phoneme_lines(self) -> list[str]:
        return self.lines


def default_hakim_v2_model() -> str:
    if (DEFAULT_V2_CHECKPOINT / "config.json").exists():
        return str(DEFAULT_V2_CHECKPOINT)
    return "k2-fsa/OmniVoice"


class HakimOmniVoiceTTS:
    """Hakim V2 600M Persian Speech LLM with zero-shot cloning and voice design."""

    def __init__(
        self,
        model_id: str | Path | None = None,
        voices_dir: str | Path = "assets/voices",
        device: str = "auto",
    ):
        import torch
        import torchaudio

        os.environ["HF_HUB_DISABLE_XET"] = "1"

        def _sf_load(uri, *args, **kwargs):
            data, sr = sf.read(str(uri), dtype="float32")
            t = torch.from_numpy(data)
            t = t.unsqueeze(0) if t.ndim == 1 else t.T
            return t, int(sr)

        torchaudio.load = _sf_load
        from omnivoice import OmniVoice

        self.model_id = str(model_id or default_hakim_v2_model())
        self.voices_dir = Path(voices_dir)
        use_cuda = (device == "auto" and torch.cuda.is_available()) or device.startswith("cuda")
        self.device = "cuda:0" if use_cuda else "cpu"
        dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if use_cuda else torch.float32)
        self.model = OmniVoice.from_pretrained(self.model_id, device_map=self.device, dtype=dtype)
        self.sr = 24000
        self._prompt_cache: dict[str, object] = {}
        self._ref_cache = self._load_ref_cache()

    def _load_ref_cache(self) -> dict[str, dict]:
        p = self.voices_dir / "_ref_text_cache.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def clear_voice_cache(self) -> None:
        self._prompt_cache.clear()
        self._ref_cache = self._load_ref_cache()

    def available_voices(self) -> dict[str, Path]:
        if not self.voices_dir.exists():
            return {}
        return {p.stem: p for p in sorted(self.voices_dir.glob("*.wav"))}

    def voice_catalog(self) -> list[dict]:
        items: list[dict] = []
        for name in self.available_voices():
            meta = self._ref_cache.get(name, {})
            items.append({
                "name": name,
                "category": meta.get("category", "other"),
                "label_fa": meta.get("label_fa", name),
                "duration": meta.get("duration", 0.0),
            })
        return items

    def _resolve_voice(self, voice: str | Path | None) -> Path | None:
        if not voice:
            return None
        p = Path(voice)
        if p.exists() and p.is_file():
            return p
        return self.available_voices().get(str(voice))

    def _get_clone_prompt(self, voice_path: Path):
        key = str(voice_path.resolve())
        if key in self._prompt_cache:
            return self._prompt_cache[key]
        meta = self._ref_cache.get(voice_path.stem, {})
        ref_text = (meta.get("ref_text") or "").strip() or None
        prompt = self.model.create_voice_clone_prompt(ref_audio=str(voice_path), ref_text=ref_text)
        self._prompt_cache[key] = prompt
        return prompt

    def synthesize(
        self,
        text: str,
        voice: str | Path | None = "baritone_narrator",
        instruct: str | None = None,
        mode: str = "reels_viral",
        accent: str = "neutral",
        language: str = "fa",
        speed: float | None = None,
        num_step: int = 32,
        guidance_scale: float = 2.0,
        pause_sec: float | None = None,
        mastering: bool = True,
    ) -> OmniVoiceSynthesisResult:
        import torch

        vm = VOICE_MODES.get(mode, VOICE_MODES["reels_viral"])
        eff_pause = float(pause_sec if pause_sec is not None else vm.pause_sec)
        eff_speed = float(np.clip(speed if speed is not None else vm.speed, 0.75, 1.35))
        voice_path = self._resolve_voice(voice) if not instruct else None
        clone_prompt = self._get_clone_prompt(voice_path) if voice_path is not None else None

        segments = PAUSE_TAG_RE.split(text)
        chunks: list[tuple[str, float]] = []
        for idx, seg in enumerate(segments):
            if idx % 2 == 1:
                try:
                    p_val = float(np.clip(float(seg), 0.05, 2.0))
                except ValueError:
                    p_val = eff_pause
                if chunks:
                    chunks[-1] = (chunks[-1][0], p_val)
                continue
            cleaned = re.sub(r"\s+", " ", seg).strip()
            if not cleaned:
                continue
            normed = normalize_persian_v2(apply_accent(cleaned, accent=accent))
            for sent in split_persian_sentences(normed):
                chunks.append((sent, eff_pause))

        if not chunks:
            raise ValueError("Input text is empty.")

        t0 = time.perf_counter()
        waves: list[np.ndarray] = []
        pauses_after: list[float] = []
        lines_out: list[str] = []

        for ch_text, p_after in chunks:
            lines_out.append(ch_text)
            kwargs: dict = {
                "text": ch_text,
                "language": language,
                "speed": eff_speed,
                "num_step": int(num_step),
                "guidance_scale": float(guidance_scale),
            }
            if instruct:
                kwargs["instruct"] = instruct
            elif clone_prompt is not None:
                kwargs["voice_clone_prompt"] = clone_prompt

            with torch.inference_mode():
                out_list = self.model.generate(**kwargs)
            wav = np.asarray(out_list[0], dtype=np.float32).reshape(-1)
            if self.sr != SAMPLE_RATE:
                wav = resample_poly(wav, SAMPLE_RATE, self.sr).astype(np.float32)
            waves.append(apply_cosine_fades(wav, SAMPLE_RATE))
            pauses_after.append(p_after)

        waves = level_chunk_loudness(waves)
        parts: list[np.ndarray] = []
        for i, w in enumerate(waves):
            parts.append(w)
            if i < len(waves) - 1:
                g = natural_gap(pauses_after[i], SAMPLE_RATE)
                if g.size:
                    parts.append(g)

        full = np.concatenate(parts)
        if mastering:
            full = apply_studio_mastering(full, SAMPLE_RATE, speed=1.0, filter_chain=vm.mastering_filter)
        peak = float(np.max(np.abs(full))) if full.size else 0.0
        if peak > 0.98:
            full = full * (0.97 / peak)

        elapsed = time.perf_counter() - t0
        audio_sec = len(full) / SAMPLE_RATE
        return OmniVoiceSynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            lines=lines_out,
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
        default_accent: str = "neutral",
        mastering: bool = True,
    ) -> OmniVoiceSynthesisResult:
        tag_re = re.compile(r"\[(voice|style|mode|accent):([^\]]+)\]")
        t0 = time.perf_counter()
        cur_voice = str(default_voice)
        cur_mode = default_mode
        cur_accent = default_accent
        waves: list[np.ndarray] = []
        lines_all: list[str] = []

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
            lines_all.extend(res.lines)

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
        return OmniVoiceSynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            lines=lines_all,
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
