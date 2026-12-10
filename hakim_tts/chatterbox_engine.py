"""Hakim Flagship 536M Chatterbox Persian Expressive Engine (V2.5, MIT).

Uses Resemble AI's Chatterbox Multilingual Llama T3 + S3Gen 24kHz vocoder with
the 465-hour Persian Expressive V2.5 checkpoint (YouTube, Cinema, Mana-TTS,
6-emotion speech) and automatic Persian Ezafe tagging.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .accents import apply_accent
from .diacritics import apply_persian_diacritics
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

MODE_PROSODY: dict[str, tuple[float, float, float]] = {
    # mode -> (exaggeration, cfg_weight, temperature)
    "reels_viral": (0.55, 0.50, 0.54),
    "keoxer_youtube": (0.60, 0.48, 0.55),
    "trailer_in_this_world": (0.62, 0.50, 0.52),
    "explainer_fast": (0.48, 0.46, 0.52),
    "game_character": (0.60, 0.48, 0.55),
    "anime_dramatic": (0.65, 0.48, 0.56),
    "soft_story": (0.40, 0.52, 0.50),
    "podcast_studio": (0.45, 0.50, 0.52),
    "raw": (0.50, 0.50, 0.54),
}

_DIAC_STRIP_RE = re.compile(r"[\u064e\u064f\u0650\u0651\u0654]")


def _normalize_persian_native(text: str) -> str:
    """Normalize Persian digits & Arabic glyphs while keeping native Persian punctuation (؟ ، ؛) and diacritics."""
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه").replace("ؤ", "و")
    text = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    text = re.sub(r"\d+", lambda m: f" {int_to_persian_words(int(m.group(0)))} ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


@dataclass
class ChatterboxSynthesisResult:
    audio: np.ndarray
    sample_rate: int
    annotated_lines: list[str]
    audio_sec: float
    elapsed_sec: float
    rtf: float
    mode: str
    accent: str

    @property
    def phoneme_lines(self) -> list[str]:
        return self.annotated_lines


def _patch_chatterbox_runtime() -> None:
    """Fix premature 2-token EOS cutoff and Persian question-mark handling in chatterbox."""
    import chatterbox.models.t3.inference.alignment_stream_analyzer as asa_mod
    from chatterbox import mtl_tts

    asa_path = Path(asa_mod.__file__)
    code = asa_path.read_text(encoding="utf-8")
    old_snip = "len(self.generated_tokens) >= 3 and\n            len(set(self.generated_tokens[-2:])) == 1"
    new_snip = "len(self.generated_tokens) >= 6 and\n            len(set(self.generated_tokens[-6:])) == 1"
    if old_snip in code:
        asa_path.write_text(code.replace(old_snip, new_snip), encoding="utf-8")

    orig_punc = mtl_tts.punc_norm

    def _persian_punc_norm(text: str) -> str:
        res = orig_punc(text)
        if res.endswith(("؟.", "؛.")):
            res = res[:-1]
        return res

    mtl_tts.punc_norm = _persian_punc_norm


def _base_len(s: str) -> int:
    return len(_DIAC_STRIP_RE.sub("", s))


def _chunk_persian(text: str, max_chars: int = 82, min_chars: int = 24) -> list[str]:
    """Split Persian text into 3-7s chunks that avoid both premature EOS and trailing drift."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    out: list[str] = []
    for para in paragraphs:
        sents = [s.strip() for s in re.findall(r"[^.!؟?؛]+[.!؟?؛]*", para) if s.strip()]
        pieces: list[str] = []
        for s in sents:
            if _base_len(s) <= max_chars:
                pieces.append(s)
            else:
                clauses = [c.strip() for c in re.split(r"(?<=،)", s) if c.strip()]
                buf = ""
                for cl in clauses:
                    if buf and _base_len(buf) + _base_len(cl) + 1 <= max_chars:
                        buf = f"{buf} {cl}".strip()
                    else:
                        if buf:
                            pieces.append(buf)
                        buf = cl
                if buf:
                    pieces.append(buf)

        packed: list[str] = []
        for pc in pieces:
            if (
                packed
                and (_base_len(packed[-1]) < min_chars or _base_len(packed[-1]) + _base_len(pc) + 1 <= 95)
                and _base_len(packed[-1]) + _base_len(pc) + 1 <= max_chars + 12
            ):
                packed[-1] = f"{packed[-1]} {pc}".strip()
            else:
                packed.append(pc)
        if len(packed) >= 2 and _base_len(packed[-1]) < min_chars:
            packed[-2] = f"{packed[-2]} {packed[-1]}".strip()
            packed.pop()
        out.extend(packed)
    return out


class _PersianEzafeTagger:
    _PUNCT_END = set(".,!؟?؛:،»)\"']")
    _DIACRITICS = set("\u064e\u064f\u0650\u0651\u0654")

    def __init__(self, device: str = "cuda", model_id: str = "abreza/persian-ezafe-albert"):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.mod = AutoModelForTokenClassification.from_pretrained(model_id)
        dev_idx = 0 if (device.startswith("cuda") and torch.cuda.is_available()) else -1
        if dev_idx == 0:
            self.mod = self.mod.cuda()
        self.mod.eval()
        self.pipe = pipeline(
            "token-classification",
            model=self.mod,
            tokenizer=self.tok,
            aggregation_strategy="simple",
            device=dev_idx,
        )

    def annotate(self, text: str, threshold: float = 0.78) -> str:
        import torch

        if not text or not text.strip():
            return text
        words_pos = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)]
        if not words_pos:
            return text
        with torch.inference_mode():
            preds = self.pipe(text)
        ez_ends: set[tuple[int, int]] = set()
        for r in preds:
            ent = str(r.get("entity_group", r.get("entity", ""))).upper()
            if ent in ("NEEDS_EZAFE", "EZ", "B-EZ", "I-EZ", "LABEL_1", "1", "E") and float(r.get("score", 0.0)) >= threshold:
                s_pos, e_pos = int(r["start"]), int(r["end"])
                for ws, we, _ in words_pos:
                    if ws < e_pos and we > s_pos:
                        ez_ends.add((ws, we))
        if not ez_ends:
            return text
        chars = list(text)
        for ws, we in sorted(ez_ends, reverse=True):
            wtxt = text[ws:we]
            if not wtxt or wtxt[-1] in self._PUNCT_END or wtxt[-1] in self._DIACRITICS:
                continue
            last_ch = wtxt[-1]
            if last_ch in ("ا", "و") and len(wtxt) > 1:
                chars.insert(we, "ی\u0650")
            elif last_ch == "ه" and len(wtxt) > 1:
                chars.insert(we, "\u0654")
            elif len(wtxt) > 1:
                chars.insert(we, "\u0650")
        return "".join(chars)


class HakimChatterboxTTS:
    """Flagship 536M Chatterbox Persian Expressive V2.5 TTS with zero-shot cloning & accents."""

    def __init__(
        self,
        model_dir: str | Path = "assets/models/chatterbox_fa",
        voices_dir: str | Path = "assets/voices",
        device: str = "auto",
        use_ezafe_tagger: bool = True,
    ):
        import torch
        import torchaudio

        os.environ["HF_HUB_DISABLE_XET"] = "1"

        def _sf_load(uri, *args, **kwargs):
            data, sr = sf.read(str(uri), dtype="float32")
            t = torch.from_numpy(data)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            else:
                t = t.T
            return t, int(sr)

        torchaudio.load = _sf_load
        _patch_chatterbox_runtime()

        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        self.model_dir = Path(model_dir)
        self.voices_dir = Path(voices_dir)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.model = ChatterboxMultilingualTTS.from_local(str(self.model_dir), device=self.device)
        self.sr = int(self.model.sr)
        self._ezafe = None
        if use_ezafe_tagger:
            try:
                self._ezafe = _PersianEzafeTagger(device=self.device)
            except Exception:
                self._ezafe = None

    def available_voices(self) -> dict[str, Path]:
        if not self.voices_dir.exists():
            return {}
        return {p.stem: p for p in sorted(self.voices_dir.glob("*.wav"))}

    def clear_voice_cache(self, name: str | None = None) -> None:
        return None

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

    def synthesize(
        self,
        text: str,
        voice: str | Path = "baritone_narrator",
        mode: str = "reels_viral",
        accent: str = "tehrani",
        exaggeration: float | None = None,
        cfg_weight: float | None = None,
        temp: float | None = None,
        speed: float | None = None,
        pause_sec: float | None = None,
        mastering: bool = True,
    ) -> ChatterboxSynthesisResult:
        from chatterbox.mtl_tts import punc_norm

        vm = VOICE_MODES.get(mode, VOICE_MODES["reels_viral"])
        def_exag, def_cfg, def_temp = MODE_PROSODY.get(vm.name, (0.55, 0.48, 0.58))
        eff_exag = float(np.clip(exaggeration if exaggeration is not None else def_exag, 0.2, 1.0))
        eff_cfg = float(np.clip(cfg_weight if cfg_weight is not None else def_cfg, 0.2, 0.8))
        eff_temp = float(np.clip(temp if temp is not None else def_temp, 0.3, 0.9))
        eff_speed = float(np.clip(speed if speed is not None else vm.speed, 0.8, 1.35))
        eff_pause = float(pause_sec if pause_sec is not None else vm.pause_sec)

        voice_path = self._resolve_voice(voice)
        segments = PAUSE_TAG_RE.split(text)
        t0 = time.perf_counter()

        chunks_with_pause: list[tuple[str, float]] = []
        for idx, seg in enumerate(segments):
            if idx % 2 == 1:
                try:
                    p_val = float(np.clip(float(seg), 0.05, 2.0))
                except ValueError:
                    p_val = eff_pause
                if chunks_with_pause:
                    chunks_with_pause[-1] = (chunks_with_pause[-1][0], p_val)
                continue
            cleaned = re.sub(r"\s+", " ", seg).strip()
            if not cleaned:
                continue
            normed = _normalize_persian_native(apply_accent(cleaned, accent=accent))
            normed = apply_persian_diacritics(normed)
            if self._ezafe is not None:
                normed = self._ezafe.annotate(normed)
            for ch in _chunk_persian(normed):
                chunks_with_pause.append((ch, eff_pause))

        if not chunks_with_pause:
            raise ValueError("Input text is empty.")

        waves: list[np.ndarray] = []
        pauses_after: list[float] = []
        annotated_lines: list[str] = []

        for ch_text, p_after in chunks_with_pause:
            annotated_lines.append(ch_text)
            wav_t = self.model.generate(
                punc_norm(ch_text),
                language_id=None,
                audio_prompt_path=str(voice_path),
                exaggeration=eff_exag,
                cfg_weight=eff_cfg,
                temperature=eff_temp,
                repetition_penalty=1.4,
            )
            wav = wav_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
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
        filter_chain = None
        if mastering and vm.mastering_filter:
            filter_chain = f"afftdn=nf=-24:tn=1,{vm.mastering_filter}"
        full = apply_studio_mastering(
            full,
            SAMPLE_RATE,
            speed=eff_speed,
            filter_chain=filter_chain,
        )
        peak = float(np.max(np.abs(full))) if full.size else 0.0
        if peak > 0.98:
            full = full * (0.97 / peak)

        elapsed = time.perf_counter() - t0
        audio_sec = len(full) / SAMPLE_RATE
        return ChatterboxSynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            annotated_lines=annotated_lines,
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
    ) -> ChatterboxSynthesisResult:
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
            lines_all.extend(res.annotated_lines)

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
        return ChatterboxSynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            annotated_lines=lines_all,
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
