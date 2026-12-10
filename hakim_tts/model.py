"""HakimVoca: Lightweight Multi-Voice + Multi-Style Persian TTS Architecture.

Extends tiny-voca / tiny-ava v2 (~8.2M params) with:
- Expandable speaker bank + optional continuous speaker embedding projection (zero-shot voice cloning)
- Explicit style/emotion embeddings (conversational, dramatic, villain, soft, whisper, angry, sad, ...)
- Warm-start weight transfer from tiny-ava-v2.pt for fast fine-tuning on consumer GPUs (e.g. RTX 5070)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .symbols import BASE_VOICES, PHONE_IDS, STYLES, SYMBOL_TO_ID, VOWELS


@dataclass
class HakimVocaConfig:
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 45.0
    f0_max: float = 650.0
    speakers: list[str] = field(default_factory=lambda: list(BASE_VOICES))
    styles: list[str] = field(default_factory=lambda: list(STYLES))
    speaker_emb_dim: int = 192
    vocab_size: int = 84
    channels: int = 256
    heads: int = 4
    feedforward: int = 896
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    max_tokens: int = 512
    max_frames: int = 3000
    pitch_reference_hz: float = 200.0


def length_mask(lengths: torch.Tensor, size: int | None = None) -> torch.Tensor:
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inv[None]
    return angle.cos(), angle.sin()


def rotate(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, channels: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rotate(q, table),
            rotate(k, table),
            v,
            attn_mask=None if mask is None else mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c: HakimVocaConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if mask is None:
            x = x + self.dropout(self.attention(self.norm1(x), None, table))
            y = self.depthwise(self.norm2(x).transpose(1, 2)).transpose(1, 2)
            return x + self.dropout(self.project(self.dropout(F.gelu(self.expand(y)))))
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c: HakimVocaConfig, layers: int):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        out = self.norm(x)
        return out if mask is None else out * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c: HakimVocaConfig, outputs: int):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            x = self.drop(self.norm1(F.gelu(self.conv1(x.transpose(1, 2)).transpose(1, 2))))
            return self.out(self.drop(self.norm2(F.gelu(self.conv2(x.transpose(1, 2)).transpose(1, 2)))))
        x = self.drop(self.norm1(F.gelu(self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)))) * mask[..., None]
        x = self.drop(self.norm2(F.gelu(self.conv2(x.transpose(1, 2)).transpose(1, 2))))
        return self.out(x) * mask[..., None]


def pulse_train(f0: torch.Tensor, sample_rate: int, hop: int, limit: float = 0.47, phase: torch.Tensor | None = None) -> torch.Tensor:
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = 2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    if phase is not None:
        theta = theta + phase.double()[:, None]
    theta = torch.remainder(theta, 2 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denom = 2 * torch.sin(theta / 2)
    tiny = denom.abs() < 1e-7
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denom), denom) - 0.5)
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return (wave * torch.sqrt(2.0 / harmonics)).float()


def filtered(source: torch.Tensor, response: torch.Tensor, fft: int, hop: int, window: torch.Tensor) -> torch.Tensor:
    spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    return torch.istft(spectrum * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[-1])


def cepstrum_response(causal: torch.Tensor, anticausal: torch.Tensor | None, fft: int) -> torch.Tensor:
    buf = causal.new_zeros(*causal.shape[:-1], fft)
    buf[..., :causal.shape[-1]] = causal
    if anticausal is not None:
        buf[..., fft - anticausal.shape[-1]:] = anticausal.flip(-1)
    spec = torch.fft.rfft(buf, dim=-1)
    return torch.polar(torch.exp(spec.real.clamp(-14, 6)), spec.imag)


class SourceFilter(nn.Module):
    def __init__(self, c: HakimVocaConfig):
        super().__init__()
        self.config = c
        self.harmonic_steps, self.noise_steps = c.hop // c.synth_hop, c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size: int, first: int) -> torch.Tensor:
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0
            return scale

        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames: int, lengths: torch.Tensor, steps: int) -> torch.Tensor:
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source: torch.Tensor, response: torch.Tensor, fft: int, hop: int, window: torch.Tensor) -> torch.Tensor:
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, :source.shape[-1]]

    def forward(self, hidden: torch.Tensor, f0: torch.Tensor, lengths: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            h = self.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here, nxt = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
            causal = 0.5 * (self._take(h[..., :c.cep_causal], here) + self._take(h[..., :c.cep_causal], nxt)) * self.causal_lifter
            anti = 0.5 * (self._take(h[..., c.cep_causal:split], here) + self._take(h[..., c.cep_causal:split], nxt)) * self.anti_lifter
            causal = torch.cat((causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]), dim=-1)
            harmonic_resp = cepstrum_response(causal, anti, c.synth_fft)

            n = self.noise(hidden)
            sub_n = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., :c.noise_cep], sub_n // self.noise_steps) * self.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep:].flatten(1).gather(1, sub_n)[..., None], shape[..., 1:]), dim=-1)
            noise_resp = cepstrum_response(shape, None, c.noise_fft)

            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            wave = (
                self._shape(pulses, harmonic_resp, c.synth_fft, c.synth_hop, self.synth_window)
                + self._shape(noise * audible, noise_resp, c.noise_fft, c.noise_hop, self.noise_window)
            )
            return wave * audible


class HakimVoca(nn.Module):
    """Lightweight multi-voice, multi-style Persian TTS model warm-startable from tiny-ava v2."""

    def __init__(self, config: HakimVocaConfig = HakimVocaConfig()):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.stress = nn.Embedding(3, c.channels)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.styles = nn.Embedding(len(c.styles), c.channels)
        self.speaker_proj = nn.Linear(c.speaker_emb_dim, c.channels)

        self.encoder = Stack(c, c.encoder_layers)
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(len(c.speakers), c.channels)
        self.frame_styles = nn.Embedding(len(c.styles), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)

        # Start style & zero-shot speaker adapters at zero so warm-starting from tiny-ava preserves output exactly.
        nn.init.zeros_(self.styles.weight)
        nn.init.zeros_(self.frame_styles.weight)
        nn.init.zeros_(self.speaker_proj.weight)
        nn.init.zeros_(self.speaker_proj.bias)

        phones = torch.zeros(c.vocab_size, dtype=torch.bool)
        phones[sorted(PHONE_IDS)] = True
        self.register_buffer("phone_tokens", phones, persistent=False)
        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        vowels[[SYMBOL_TO_ID[v] for v in VOWELS]] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)

    def load_from_tiny_ava(self, checkpoint_path: str | Path, strict_backbone: bool = False) -> tuple[int, int]:
        """Transfer matching weights from a tiny-ava-v2.pt checkpoint into HakimVoca."""
        raw = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        src = raw.get("model", raw.get("state_dict", raw))
        dst = self.state_dict()
        loaded = 0
        partial = 0
        for key, val in src.items():
            if key not in dst:
                continue
            if dst[key].shape == val.shape:
                dst[key].copy_(val)
                loaded += 1
            elif key in {"voices.weight", "frame_voices.weight"} and dst[key].shape[1] == val.shape[1]:
                # Copy existing speakers and initialize new character speakers from the mean voice.
                n_copy = min(dst[key].shape[0], val.shape[0])
                dst[key][:n_copy].copy_(val[:n_copy])
                if dst[key].shape[0] > n_copy:
                    mean_v = val.mean(dim=0, keepdim=True)
                    dst[key][n_copy:].copy_(mean_v + 0.02 * torch.randn_like(dst[key][n_copy:]))
                partial += 1
        self.load_state_dict(dst, strict=strict_backbone)
        return loaded, partial

    def encode(
        self,
        tokens: torch.Tensor,
        stress: torch.Tensor,
        lengths: torch.Tensor,
        speakers: torch.Tensor,
        styles: torch.Tensor | None = None,
        speaker_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = length_mask(lengths, tokens.shape[1])
        cond = self.voices(speakers)
        if styles is not None:
            cond = cond + self.styles(styles)
        if speaker_emb is not None:
            cond = cond + self.speaker_proj(speaker_emb)
        x = (self.tokens(tokens) + self.stress(stress) + cond[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

    def expand(
        self,
        hidden: torch.Tensor,
        durations: torch.Tensor,
        token_mask: torch.Tensor,
        speakers: torch.Tensor,
        styles: torch.Tensor | None = None,
        speaker_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lengths = durations.sum(1)
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        rel = (offset.to(hidden.dtype) + 0.5) / owned
        feats = torch.stack((rel, 1 - rel, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        cond = self.frame_voices(speakers)
        if styles is not None:
            cond = cond + self.frame_styles(styles)
        if speaker_emb is not None:
            cond = cond + self.speaker_proj(speaker_emb)
        expanded = expanded + self.frame_position(feats) + cond[:, None]
        return expanded * mask[..., None], mask, lengths

    def predict_prosody(self, frames: torch.Tensor, frame_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.prosody_stack(frames, frame_mask)
        return h, self.prosody_head(h) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype), prediction[..., 2].clamp(-4.5, 3.0)),
            dim=-1,
        )

    def decode(self, prosody_hidden: torch.Tensor, condition: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0: torch.Tensor) -> torch.Tensor:
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def predict_durations(self, hidden: torch.Tensor, mask: torch.Tensor, tokens: torch.Tensor, speed: float = 1.0) -> torch.Tensor:
        out = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(out[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        present = self.phone_tokens[tokens] | (out[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    @torch.inference_mode()
    def synthesize(
        self,
        tokens: torch.Tensor,
        stress: torch.Tensor,
        lengths: torch.Tensor,
        speakers: torch.Tensor,
        styles: torch.Tensor | None = None,
        speaker_emb: torch.Tensor | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.05,
        seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, mask = self.encode(tokens, stress, lengths, speakers, styles=styles, speaker_emb=speaker_emb)
        durations = self.predict_durations(hidden, mask, tokens, speed)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, mask, speakers, styles=styles, speaker_emb=speaker_emb)
        prosody_h, prosody = self.predict_prosody(frames, frame_mask)
        if pitch_range != 1.0:
            voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
            mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
            pitch_col = mean + (prosody[..., 0] - mean) * pitch_range
            prosody = torch.cat((pitch_col[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]
        acoustic = self.decode(prosody_h, self.hard_prosody(prosody), frame_mask)
        noise = nn.utils.rnn.pad_sequence(
            [torch.randn(int(n) * self.config.hop, generator=torch.Generator().manual_seed(seed + r)) for r, n in enumerate(frame_lengths)],
            batch_first=True,
        ).to(hidden.device)
        wave = self.vocoder(acoustic, self.frequency(prosody[..., 0] + pitch_shift), frame_lengths, noise=noise)
        return wave, frame_lengths * self.config.hop
