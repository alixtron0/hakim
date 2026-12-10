"""Hakim Neural TTS Engine (FlowLM + Mimi Codec) with Reels/Shorts Studio Mastering.

Features:
- Unified resumable Hakim model (checkpoints/hakim_model/model.safetensors)
- 6 changeable Voice Delivery Modes (reels_viral, keoxer_youtube, anime_dramatic, soft_story, podcast_studio, raw)
- Live per-request tuning: decode_steps (1..4), temp, speed, pause_sec, studio mastering
- SentencePiece token-budget chunking (5..16 tokens) + runaway EOS recovery guard
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf

from .frontend import HakimFrontend, parse_script_lines

SAMPLE_RATE = 24000
CAP_RATIO = 0.96
MAX_VOICE_SEC = 4.5
MAX_TOKENS_PER_CHUNK = 48
MIN_TOKENS_PER_CHUNK = 5
PAUSE_TAG_RE = re.compile(r"\[pause:([0-9.]+)\]")


@dataclass(frozen=True)
class VoiceMode:
    name: str
    label_fa: str
    temp: float
    decode_steps: int
    speed: float
    pause_sec: float
    join_sec: float
    mastering_filter: str | None


VOICE_MODES: dict[str, VoiceMode] = {
    "reels_viral": VoiceMode(
        name="reels_viral",
        label_fa="ریلز و شورتز وایرال (کوبنده و شفاف)",
        temp=0.32,
        decode_steps=2,
        speed=1.05,
        pause_sec=0.15,
        join_sec=0.07,
        mastering_filter=(
            "highpass=f=80,"
            "equalizer=f=180:t=q:w=1.2:g=1.5,"
            "equalizer=f=3200:t=q:w=1.4:g=2.8,"
            "equalizer=f=7500:t=q:w=1.5:g=1.5,"
            "acompressor=threshold=-18dB:ratio=3:attack=8:release=80:makeup=2,"
            "loudnorm=I=-14:TP=-1.0:LRA=8"
        ),
    ),
    "keoxer_youtube": VoiceMode(
        name="keoxer_youtube",
        label_fa="یوتیوبری / کئوکسر (پرانرژی و سریع)",
        temp=0.36,
        decode_steps=2,
        speed=1.08,
        pause_sec=0.13,
        join_sec=0.06,
        mastering_filter=(
            "highpass=f=85,"
            "equalizer=f=220:t=q:w=1.2:g=1.2,"
            "equalizer=f=3500:t=q:w=1.3:g=3.0,"
            "equalizer=f=8000:t=q:w=1.5:g=1.8,"
            "acompressor=threshold=-17dB:ratio=3.2:attack=6:release=70:makeup=2.2,"
            "loudnorm=I=-14:TP=-1.0:LRA=7"
        ),
    ),
    "anime_dramatic": VoiceMode(
        name="anime_dramatic",
        label_fa="انیمه و دراماتیک (بم و سینمایی)",
        temp=0.35,
        decode_steps=2,
        speed=0.96,
        pause_sec=0.26,
        join_sec=0.11,
        mastering_filter=(
            "highpass=f=65,"
            "equalizer=f=125:t=q:w=1.1:g=2.8,"
            "equalizer=f=2800:t=q:w=1.4:g=1.8,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=12:release=110:makeup=1.5,"
            "loudnorm=I=-15:TP=-1.0:LRA=10"
        ),
    ),
    "soft_story": VoiceMode(
        name="soft_story",
        label_fa="داستان‌گویی لطیف و گرم",
        temp=0.28,
        decode_steps=2,
        speed=0.95,
        pause_sec=0.24,
        join_sec=0.11,
        mastering_filter=(
            "highpass=f=75,"
            "equalizer=f=200:t=q:w=1.2:g=1.8,"
            "equalizer=f=5500:t=q:w=1.5:g=-1.2,"
            "acompressor=threshold=-22dB:ratio=2.0:attack=15:release=140:makeup=1.0,"
            "loudnorm=I=-16:TP=-1.5:LRA=11"
        ),
    ),
    "podcast_studio": VoiceMode(
        name="podcast_studio",
        label_fa="پادکست استودیویی (میکروفون SM7B)",
        temp=0.30,
        decode_steps=2,
        speed=1.00,
        pause_sec=0.20,
        join_sec=0.09,
        mastering_filter=(
            "highpass=f=75,"
            "equalizer=f=160:t=q:w=1.2:g=2.0,"
            "equalizer=f=3000:t=q:w=1.5:g=2.0,"
            "acompressor=threshold=-19dB:ratio=2.6:attack=10:release=100:makeup=1.5,"
            "loudnorm=I=-16:TP=-1.2:LRA=9"
        ),
    ),
    "trailer_in_this_world": VoiceMode(
        name="trailer_in_this_world",
        label_fa="تریلر ترند «تو دنیایی که...» (حماسی و بم)",
        temp=0.30,
        decode_steps=2,
        speed=0.94,
        pause_sec=0.28,
        join_sec=0.12,
        mastering_filter=(
            "highpass=f=60,"
            "equalizer=f=110:t=q:w=1.0:g=3.5,"
            "equalizer=f=2600:t=q:w=1.3:g=2.2,"
            "acompressor=threshold=-18dB:ratio=3.0:attack=10:release=110:makeup=2.0,"
            "loudnorm=I=-14:TP=-1.0:LRA=9"
        ),
    ),
    "explainer_fast": VoiceMode(
        name="explainer_fast",
        label_fa="توضیح‌دهنده ریلز / فکت (سریع و خیلی واضح)",
        temp=0.28,
        decode_steps=2,
        speed=1.09,
        pause_sec=0.12,
        join_sec=0.06,
        mastering_filter=(
            "highpass=f=85,"
            "equalizer=f=240:t=q:w=1.3:g=1.0,"
            "equalizer=f=3600:t=q:w=1.3:g=3.2,"
            "equalizer=f=8500:t=q:w=1.5:g=1.6,"
            "acompressor=threshold=-17dB:ratio=3.2:attack=6:release=65:makeup=2.2,"
            "loudnorm=I=-14:TP=-1.0:LRA=7"
        ),
    ),
    "game_character": VoiceMode(
        name="game_character",
        label_fa="کاراکتر بازی / GTA / تونی استارک (پانچی)",
        temp=0.38,
        decode_steps=2,
        speed=1.03,
        pause_sec=0.18,
        join_sec=0.08,
        mastering_filter=(
            "highpass=f=75,"
            "equalizer=f=170:t=q:w=1.2:g=2.2,"
            "equalizer=f=3100:t=q:w=1.3:g=2.8,"
            "acompressor=threshold=-18dB:ratio=3.0:attack=8:release=85:makeup=2.0,"
            "loudnorm=I=-14:TP=-1.0:LRA=8"
        ),
    ),
    "raw": VoiceMode(
        name="raw",
        label_fa="خام (بدون مسترینگ)",
        temp=0.30,
        decode_steps=1,
        speed=1.00,
        pause_sec=0.20,
        join_sec=0.09,
        mastering_filter=None,
    ),
}


@dataclass
class NeuralSynthesisResult:
    audio: np.ndarray
    sample_rate: int
    phoneme_lines: list[str]
    audio_sec: float
    elapsed_sec: float
    rtf: float
    mode: str


def default_model_config() -> Path:
    unified_ckpt = Path("checkpoints/hakim_model/model.safetensors")
    unified_cfg = Path("assets/models/hakim/hakim.yaml")
    if unified_ckpt.exists() and unified_cfg.exists():
        return unified_cfg
    v3_ckpt = Path("checkpoints/hakim_flowlm_v3/model.safetensors")
    v3_cfg = Path("assets/models/hakim_flowlm_v3/hakim_flowlm.yaml")
    if v3_ckpt.exists() and v3_cfg.exists():
        return v3_cfg
    return Path("assets/models/pocket_farsi_v2/model_local.yaml")


def apply_cosine_fades(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, fade_ms: float = 16.0) -> np.ndarray:
    """Apply smooth 16ms cosine fade-in/fade-out to eliminate splice clicks."""
    n = len(audio)
    fade = min(int(fade_ms / 1000.0 * sample_rate), n // 4)
    if fade <= 1:
        return audio
    out = audio.copy()
    ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
    out[:fade] *= ramp_in
    out[-fade:] *= ramp_in[::-1]
    return out


def natural_gap(seconds: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Subtle studio room-tone (-68 dB) instead of digital zero-vacuum between phrases."""
    n = int(max(0.0, seconds) * sample_rate)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(1337 + n)
    return (rng.standard_normal(n) * 4e-4).astype(np.float32)


def level_chunk_loudness(chunks: list[np.ndarray]) -> list[np.ndarray]:
    """Match RMS loudness across phrases so tone & volume never jump between sentences."""
    if len(chunks) <= 1:
        return chunks
    rms_vals = [float(np.sqrt(np.mean(c.astype(np.float64) ** 2))) for c in chunks]
    valid = [r for r in rms_vals if r > 1e-4]
    if not valid:
        return chunks
    target = float(np.median(valid))
    leveled: list[np.ndarray] = []
    for c, r in zip(chunks, rms_vals):
        if r > 1e-4:
            gain = float(np.clip(target / r, 0.72, 1.38))
            leveled.append((c * gain).astype(np.float32))
        else:
            leveled.append(c)
    return leveled


def trim_silence(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, keep_ms: float = 85.0) -> np.ndarray:
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms <= 1e-6:
        return audio
    win = int(0.02 * sample_rate)
    thr = 0.04 * rms
    loud = [
        i for i in range(0, max(len(audio) - win, 1), win)
        if np.sqrt(np.mean(audio[i : i + win].astype(np.float64) ** 2)) > thr
    ]
    if not loud:
        return audio
    margin = int(keep_ms / 1000.0 * sample_rate)
    return audio[max(0, loud[0] - margin) : min(len(audio), loud[-1] + win + margin)]


def apply_studio_mastering(
    audio: np.ndarray,
    sample_rate: int,
    speed: float = 1.0,
    filter_chain: str | None = None,
) -> np.ndarray:
    """Apply pitch-preserving tempo + broadcast studio EQ/compression via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or (abs(speed - 1.0) < 0.01 and not filter_chain):
        return audio

    filters: list[str] = []
    if abs(speed - 1.0) >= 0.01:
        clamped = float(np.clip(speed, 0.75, 1.45))
        filters.append(f"atempo={clamped:.3f}")
    if filter_chain:
        filters.append(filter_chain)

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-ac", "1", "-ar", str(sample_rate),
            "-af", ",".join(filters), "-f", "f32le", "pipe:1",
        ],
        input=buf.getvalue(),
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return audio
    out = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out = out * (0.97 / peak)
    return out


class HakimNeuralTTS:
    """Human-grade Persian neural TTS with zero-shot voice cloning and Reels Studio mastering."""

    def __init__(
        self,
        model_config: str | Path | None = None,
        g2p_models_dir: str | Path = "assets/models",
        voices_dir: str | Path = "assets/voices",
        device: str = "auto",
        temp: float = 0.3,
        lsd_decode_steps: int = 2,
        eos_threshold: float = -2.0,
    ):
        import torch
        import yaml
        from pocket_tts import TTSModel
        from pocket_tts.utils.config import Config

        self.model_config = Path(model_config or default_model_config()).resolve()
        self.voices_dir = Path(voices_dir)
        self.frontend = HakimFrontend(g2p_models_dir)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

        cfg_dict = yaml.safe_load(self.model_config.read_text(encoding="utf-8"))
        cfg = Config(**cfg_dict)
        self.model = TTSModel._from_pydantic_config_with_weights(
            cfg,
            temp,
            lsd_decode_steps,
            None,
            eos_threshold,
            origin=self.model_config,
        )
        if self.device == "cuda":
            self.model = self.model.to("cuda")
        self._sp = self.model.flow_lm.conditioner.tokenizer.sp
        self._voice_cache: dict[str, object] = {}

    def available_voices(self) -> dict[str, Path]:
        if not self.voices_dir.exists():
            return {}
        return {p.stem: p for p in sorted(self.voices_dir.glob("*.wav"))}

    def clear_voice_cache(self) -> None:
        self._voice_cache.clear()

    def _resolve_voice(self, voice: str | Path) -> Path:
        p = Path(voice)
        if p.exists() and p.is_file():
            return p
        voices = self.available_voices()
        if str(voice) in voices:
            return voices[str(voice)]
        if voices:
            return next(iter(voices.values()))
        raise FileNotFoundError(f"Voice prompt '{voice}' not found in {self.voices_dir}")

    def _get_voice_state(self, voice_path: Path):
        key = str(voice_path.resolve())
        if key in self._voice_cache:
            return self._voice_cache[key]

        audio, sr = sf.read(str(voice_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)
        max_samples = int(MAX_VOICE_SEC * sr)
        if len(audio) > max_samples:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                sf.write(str(tmp_path), audio[:max_samples], sr, subtype="PCM_16")
                state = self.model.get_state_for_audio_prompt(str(tmp_path))
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            state = self.model.get_state_for_audio_prompt(str(voice_path))

        self._voice_cache[key] = state
        return state

    def text_to_flowlm_phonemes(self, text: str) -> str:
        cleaned = text.replace("؟", "").replace("?", "").strip()
        if not cleaned:
            return ""
        ph = self.frontend.phonemize(cleaned)
        if ph is None:
            return ""
        r1 = re.sub(r"-(ye|e)\b", r"\1", ph.repr1).replace("-", "")
        return re.sub(r"\s+", " ", r1).strip()

    def _chunk_phonemes_by_tokens(self, ph_text: str, max_tokens: int = MAX_TOKENS_PER_CHUNK) -> list[str]:
        words = ph_text.split()
        if not words:
            return []
        if len(self._sp.encode(ph_text)) <= max_tokens:
            return [ph_text]

        chunks: list[str] = []
        buf: list[str] = []
        for w in words:
            cand = " ".join(buf + [w])
            if buf and len(self._sp.encode(cand)) > max_tokens:
                chunks.append(" ".join(buf))
                buf = [w]
            else:
                buf.append(w)
        if buf:
            if len(buf) == 1 and chunks and len(self._sp.encode(chunks[-1] + " " + buf[0])) <= max_tokens + 3:
                chunks[-1] = chunks[-1] + " " + buf[0]
            else:
                chunks.append(" ".join(buf))
        return chunks

    def _cap_seconds(self, ph_text: str) -> float:
        tokens = len(self._sp.encode(ph_text))
        tps = getattr(self.model, "_TOKENS_PER_SECOND_ESTIMATE", 3.0)
        pad = getattr(self.model, "_GEN_SECONDS_PADDING", 2.0)
        return tokens / tps + pad

    def _generate_chunk_safe(
        self,
        state,
        ph_text: str,
        retries: int = 2,
        depth: int = 0,
        best_of: int = 1,
    ) -> np.ndarray:
        cap = self._cap_seconds(ph_text)
        n_tok = max(1, len(self._sp.encode(ph_text)))
        ideal_sec = max(1.1, n_tok * 0.25)

        good_takes: list[tuple[float, np.ndarray]] = []
        fallback_shortest: np.ndarray | None = None
        target_takes = max(1, min(best_of, 3))
        max_attempts = target_takes + retries

        min_sec = max(0.55, n_tok * 0.12)

        for _ in range(max_attempts):
            wav_t = self.model.generate_audio(state, ph_text, frames_after_eos=2)
            wav = wav_t.detach().float().cpu().numpy().astype(np.float32).reshape(-1)
            dur = len(wav) / SAMPLE_RATE
            if dur <= CAP_RATIO * cap:
                trimmed = apply_cosine_fades(trim_silence(wav, SAMPLE_RATE), SAMPLE_RATE)
                t_dur = len(trimmed) / SAMPLE_RATE
                if t_dur < min_sec:
                    continue
                # Director score: prefer natural Persian pacing (~0.22s/token) & healthy vocal energy
                pace_err = abs(t_dur - ideal_sec) / max(ideal_sec, 0.5)
                rms = float(np.sqrt(np.mean(trimmed.astype(np.float64) ** 2))) if trimmed.size else 0.0
                energy_pen = 0.0 if rms >= 0.025 else 0.5
                good_takes.append((pace_err + energy_pen, trimmed))
                if len(good_takes) >= target_takes:
                    break
            else:
                if fallback_shortest is None or len(wav) < len(fallback_shortest):
                    fallback_shortest = wav

        if good_takes:
            good_takes.sort(key=lambda x: x[0])
            return good_takes[0][1]

        words = ph_text.split()
        if depth < 2 and len(words) >= 4:
            mid = len(words) // 2
            left = self._generate_chunk_safe(state, " ".join(words[:mid]), retries=1, depth=depth + 1, best_of=1)
            right = self._generate_chunk_safe(state, " ".join(words[mid:]), retries=1, depth=depth + 1, best_of=1)
            return np.concatenate([left, natural_gap(0.05), right])

        raw = fallback_shortest if fallback_shortest is not None else np.zeros(1, dtype=np.float32)
        return apply_cosine_fades(trim_silence(raw, SAMPLE_RATE), SAMPLE_RATE)

    def synthesize(
        self,
        text: str,
        voice: str | Path = "baritone_narrator",
        mode: str = "reels_viral",
        temp: float | None = None,
        decode_steps: int | None = None,
        speed: float | None = None,
        pause_sec: float | None = None,
        join_sec: float | None = None,
        mastering: bool = True,
        best_of: int = 2,
    ) -> NeuralSynthesisResult:
        vm = VOICE_MODES.get(mode, VOICE_MODES["reels_viral"])
        eff_temp = float(np.clip(temp if temp is not None else vm.temp, 0.1, 0.8))
        eff_steps = int(np.clip(decode_steps if decode_steps is not None else vm.decode_steps, 1, 4))
        eff_speed = float(np.clip(speed if speed is not None else vm.speed, 0.75, 1.4))
        eff_pause = float(pause_sec if pause_sec is not None else vm.pause_sec)
        eff_join = float(join_sec if join_sec is not None else vm.join_sec)

        self.model.temp = eff_temp
        if hasattr(self.model, "sampler_decode_steps"):
            self.model.sampler_decode_steps = eff_steps
        elif hasattr(self.model, "lsd_decode_steps"):
            self.model.lsd_decode_steps = eff_steps

        voice_path = self._resolve_voice(voice)
        state = self._get_voice_state(voice_path)

        # Support explicit inline pauses like [pause:0.5] for dramatic acting beats
        segments = PAUSE_TAG_RE.split(text)
        t0 = time.perf_counter()
        raw_items: list[tuple[str, float]] = []  # (phoneme_chunk, pause_after_sec)

        for seg_idx, seg in enumerate(segments):
            if seg_idx % 2 == 1:
                try:
                    p_val = float(np.clip(float(seg), 0.05, 2.0))
                except ValueError:
                    p_val = eff_pause
                if raw_items:
                    raw_items[-1] = (raw_items[-1][0], p_val)
                continue

            cleaned = re.sub(r"[\s\ufeff]+", " ", seg).strip()
            if not cleaned:
                continue
            marked = re.sub(r'([.!؟?…]["\')\]»]?)\s+', r"\1\n", cleaned)
            sentences = [s.strip() for s in marked.split("\n") if re.search(r"[\w\u0600-\u06FF]", s)]
            for sent in sentences:
                ph_full = self.text_to_flowlm_phonemes(sent)
                if not ph_full:
                    continue
                # Keep whole sentences intact up to MAX_TOKENS_PER_CHUNK (24) so tone never breaks mid-sentence!
                if len(self._sp.encode(ph_full)) <= MAX_TOKENS_PER_CHUNK:
                    raw_items.append((ph_full, eff_pause))
                    continue
                clauses = [c.strip() for c in re.split(r"(?<=[،,؛;:—])\s+", sent) if re.search(r"[\w\u0600-\u06FF]", c)]
                for c_i, cl in enumerate(clauses):
                    ph = self.text_to_flowlm_phonemes(cl)
                    if not ph:
                        continue
                    sub = self._chunk_phonemes_by_tokens(ph)
                    for s_i, piece in enumerate(sub):
                        is_end = (c_i == len(clauses) - 1) and (s_i == len(sub) - 1)
                        raw_items.append((piece, eff_pause if is_end else eff_join))

        if not raw_items:
            raise ValueError("Input text has no pronounceable content.")

        # Merge any short (< MIN_TOKENS_PER_CHUNK) piece with its neighbor
        merged_items: list[tuple[str, float]] = []
        i = 0
        while i < len(raw_items):
            txt_c, p_after = raw_items[i]
            while (
                len(self._sp.encode(txt_c)) < MIN_TOKENS_PER_CHUNK
                and i + 1 < len(raw_items)
                and len(self._sp.encode(txt_c + " " + raw_items[i + 1][0])) <= MAX_TOKENS_PER_CHUNK + 2
            ):
                i += 1
                txt_c = txt_c + " " + raw_items[i][0]
                p_after = raw_items[i][1]
            if (
                len(self._sp.encode(txt_c)) < MIN_TOKENS_PER_CHUNK
                and merged_items
                and len(self._sp.encode(merged_items[-1][0] + " " + txt_c)) <= MAX_TOKENS_PER_CHUNK + 2
            ):
                merged_items[-1] = (merged_items[-1][0] + " " + txt_c, p_after)
            else:
                merged_items.append((txt_c, p_after))
            i += 1

        # Generate all chunks with Director best-of-N selection, then match RMS loudness seamlessly
        eff_best = max(1, best_of if self.device == "cuda" else 1)
        generated: list[np.ndarray] = []
        pauses_after: list[float] = []
        phoneme_lines: list[str] = []
        for ph_chunk, p_after in merged_items:
            phoneme_lines.append(ph_chunk)
            wav = self._generate_chunk_safe(state, ph_chunk, best_of=eff_best)
            if wav.size > 0:
                generated.append(wav)
                pauses_after.append(p_after)

        if not generated:
            raise ValueError("Neural TTS produced no audio.")

        generated = level_chunk_loudness(generated)
        parts: list[np.ndarray] = []
        for idx, wav in enumerate(generated):
            parts.append(wav)
            if idx < len(generated) - 1:
                g = natural_gap(pauses_after[idx], SAMPLE_RATE)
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
        return NeuralSynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            phoneme_lines=phoneme_lines,
            audio_sec=audio_sec,
            elapsed_sec=elapsed,
            rtf=elapsed / max(audio_sec, 1e-6),
            mode=vm.name,
        )

    def synthesize_script(
        self,
        script: str,
        default_voice: str = "baritone_narrator",
        default_mode: str = "reels_viral",
        turn_pause_sec: float = 0.24,
    ) -> NeuralSynthesisResult:
        lines = parse_script_lines(script, default_voice=default_voice, default_style=default_mode)
        t0 = time.perf_counter()
        waves: list[np.ndarray] = []
        all_ph: list[str] = []
        gap = np.zeros(int(SAMPLE_RATE * turn_pause_sec), dtype=np.float32)
        for idx, (voice, mode, body) in enumerate(lines):
            res = self.synthesize(body, voice=voice, mode=mode if mode in VOICE_MODES else default_mode)
            waves.append(res.audio)
            if idx < len(lines) - 1 and gap.size:
                waves.append(gap)
            all_ph.extend(res.phoneme_lines)
        full = np.concatenate(waves)
        elapsed = time.perf_counter() - t0
        audio_sec = len(full) / SAMPLE_RATE
        return NeuralSynthesisResult(
            audio=full,
            sample_rate=SAMPLE_RATE,
            phoneme_lines=all_ph,
            audio_sec=audio_sec,
            elapsed_sec=elapsed,
            rtf=elapsed / max(audio_sec, 1e-6),
            mode=default_mode,
        )

    @staticmethod
    def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), audio, sample_rate, subtype="PCM_16")
        return out
