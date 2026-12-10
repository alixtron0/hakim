<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:1f6feb,100:8957e5&height=210&section=header&text=HAKIM%20(%D8%AD%DA%A9%DB%8C%D9%85)&fontSize=56&fontColor=ffffff&fontAlignY=38&animation=twinkling&desc=Native%20Modern%20Persian%20Neural%20TTS%20%E2%80%A2%20Multi-Speaker%20API%20%E2%80%A2%20Anti-AI%20Farsi%20Skill&descAlignY=62&descSize=16" alt="Hakim Banner" />

<a href="https://github.com/alixtron0/hakim">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=2600&pause=900&color=58A6FF&center=true&vCenter=true&width=760&lines=109.5M+Neural+Persian+TTS+%E2%80%A2+Zero-Shot+Voice+Cloning;94.7%25+Whisper+Verified+Accuracy+%E2%80%A2+35%2B+Voice+Actors;Multi-Speaker+Dialogue+API+with+Subtitle+Timings;Real+Modern+Iranian+Farsi+AI+Skill+(Male+%26+Female+Personalities)" alt="Typing SVG" />
</a>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Non--Commercial%20Attribution-e11d48?style=for-the-badge" alt="License" /></a>
  <img src="https://img.shields.io/badge/Flagship%20Chatterbox-536M%20Llama-2563eb?style=for-the-badge" alt="Chatterbox Params" />
  <img src="https://img.shields.io/badge/Fast%20FlowLM-109.5M-0ea5e9?style=for-the-badge" alt="FlowLM Params" />
  <img src="https://img.shields.io/badge/Accents-Tehrani%20%26%20Isfahani-16a34a?style=for-the-badge" alt="Accents" />
  <img src="https://img.shields.io/badge/Voices-38%20Studio%20Actors-7c3aed?style=for-the-badge" alt="Voices" />
  <img src="https://img.shields.io/badge/Audio-24kHz%20%E2%80%A2%20-14%20LUFS-f59e0b?style=for-the-badge" alt="Audio" />
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%2012.8-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
</p>

<p>
  <b>فارسی واقعی امروز — نه لحن رباتیک و ترجمه‌زده‌ی هوش مصنوعی!</b><br/>
  A lightweight, offline-first <b>Modern Persian Neural TTS Engine</b> (FlowLM + Mimi Codec) paired with a <b>Multi-Speaker Dialogue API</b> and an <b>Anti-AI-Slop Modern Farsi Writing Skill</b>.
</p>

</div>

---

## Why Hakim?

Most AI models fail Persian in two painful ways:
1. **Robotic, translationese Farsi text** («در دنیای امروز...», «مورد بررسی قرار گرفت...») that no real Iranian actually writes or speaks.
2. **Lifeless, buzzy Persian TTS** that butcher short vowels (`a / e / o`), ezafe (`ـِ`), colloquial contractions (`می‌خوام`, `نمی‌دونم`, `خفنه`), and sound nothing like a real voice actor.

**Hakim solves both in one unified, lightweight system:**

```mermaid
flowchart LR
    A["Modern Persian Skill (hakim-farsi)<br/>Male & Female Personalities • Zero AI Slop"] --> B["Colloquial G2P Frontend (8.26M)<br/>a/e/o Vowels • Ezafe • Diacritics"]
    B --> C["Hakim FlowLM (89.45M)<br/>Zero-Shot Voice Cloning • Director Best-of-2"]
    C --> D["Mimi Neural Codec (20.05M)<br/>24 kHz Studio Audio"]
    D --> E["Reels / Shorts Mastering (-14 LUFS)<br/>Multi-Speaker Dialogue API + Timings"]
```

---

## Exact Model Architecture & Parameter Count

| Component | Architecture | Parameters | Role |
| :--- | :--- | ---: | :--- |
| **Hakim Flagship Chatterbox** | `Chatterbox-Persian-Expressive` V2.5 (Llama T3 + S3Gen + Auto-Ezafe ALBERT) | **~536M** (+45M Ezafe) | Natural human Persian, 465h YouTube/Cinema/6-emotion speech, native `a/e/o` diacritics, zero-shot cloning |
| **Hakim F5-TTS (Optional)** | `Persian-IPA-to-Speech-F5` (DiT + Vocos + ByT5 IPA) | **~335M** (+300M G2P) | Alternative Unicode IPA diffusion backend |
| **Hakim Fast FlowLM** | 6-layer Flow-Matching Transformer + Mimi Codec | **109,501,826** (`109.50M`) | Lightweight fast local model (`89.45M` FlowLM + `20.05M` Mimi) |

---

## Features

- **Flagship 536M Chatterbox Persian Expressive V2.5 (`--backend chatterbox`, default):** Direct Persian script (no broken IPA G2P), trained on 465 hours of Iranian YouTube, Cinema, Mana-TTS, and 6-emotion speech, with automatic Ezafe tagging (`abreza/persian-ezafe-albert`), native `a/e/o` diacritics (`َ ِ ُ ّ ٔ`), zero-shot cloning, and natural fast pacing. Also includes `--backend f5` (335M) and `--backend neural` (109.5M).
- **Native Persian Accents (`--accent`):** Built-in **Tehrani (`tehrani`)**, **Isfahani (`isfahani`)**, and **Neutral (`neutral`)** colloquial speech adapters in both the TTS engine and `hakim-farsi` writing skill.
- **38 Studio-Denoised Voices** across Reels hooks (`reels_in_this_world`), YouTube creators (`baritone_narrator`, `actor_keoxer_hype`), fast explainers (`reels_explainer_pro`, `reels_female_explainer`), anime/game actors (`actor_anime_villain`, `actor_cinema_trailer`, `game_cj_street`, `game_jason_gta6`), and 48 kHz studio actors.
- **9 Broadcast Delivery & Mastering Modes:** `reels_viral`, `keoxer_youtube`, `trailer_in_this_world`, `explainer_fast`, `game_character`, `anime_dramatic`, `soft_story`, `podcast_studio`, `raw`.
- **Whole-Sentence Continuity + Director Best-of-2 Mode:** Eliminates mid-sentence tone jumps, matches RMS loudness across turns, supports inline `[pause:0.35]` beats, and auto-picks the cleanest take.
- **Multi-Speaker Dialogue REST API (`/api/dialogue`):** Generate full multi-character conversations with **exact per-turn subtitle timestamps** (`start_sec`, `end_sec`) — plug-and-play with **Motion Studio / Remotion**!
- **Hakim Modern Persian AI Skill (`skills/hakim-farsi/`):** Grounded in **54,000+ real modern Persian tokens** from Iranian podcasts, YouTube, and films, with **Male & Female Personality Profiles**, platform DNA (Reels, Twitter/X Farsi, Telegram, YouTube, Virgul), and strict anti-translationese rules.
- **One Unified Resumable Model:** Resume and scale training in place (`checkpoints/hakim_model/`) without creating throwaway versions.

---

## Quickstart

### 1. Launch Hakim Reels Studio & REST API

```powershell
.venv\Scripts\python.exe -m hakim_tts.cli serve --port 8790
```

Open **`http://127.0.0.1:8790`** for the RTL Persian Web Studio (35+ voices, 9 modes, live quality/speed/expressiveness sliders, Reels `-14 LUFS` mastering, and instant custom voice upload).

### 2. CLI Synthesis

```powershell
# Epic trending Reels hook
.venv\Scripts\python.exe -m hakim_tts.cli speak "تو دنیایی که همه کپی می‌کنن، [pause:0.35] فقط یه نفر قانون بازی رو عوض می‌کنه." --voice reels_in_this_world --mode trailer_in_this_world -o outputs/hook.wav

# Add any custom 4.4s voice clip (auto-denoised)
.venv\Scripts\python.exe -m hakim_data.add_voice_from_media --input clip.mp4 --name my_voice --start 5 --duration 4.4
```

### 3. Multi-Speaker Dialogue API (for Motion Studio / Remotion / Apps)

```python
from hakim_tts.client import HakimClient

client = HakimClient("http://127.0.0.1:8790")
res = client.dialogue(
    turns=[
        {"speaker": "actor_anime_villain", "mode": "anime_dramatic", "text": "واقعاً فکر کردی این بازی تموم شده؟", "pause_after": 0.35},
        {"speaker": "actor_female_dramatic", "mode": "reels_viral", "text": "نه، تازه شروع شده!", "pause_after": 0.25},
    ],
    out_wav="exports/scene01.wav",
    out_timings_json="exports/scene01_timings.json",
)
```

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Server status, device, exact parameter count, loaded voices |
| `/api/voices` | `GET` | List all voices & studio delivery modes |
| `/api/speak` | `POST` | Single-speaker synthesis (WAV or JSON base64) |
| `/api/dialogue` | `POST` | Multi-speaker conversation WAV + frame-accurate `timings` |
| `/api/upload_voice` | `POST` | Upload & auto-denoise any new 4.4s voice prompt |

---

## Agent Skills Included

- **`skills/hakim-farsi/`** — Real modern Iranian Persian writing skill (male/female personalities, Telegram/Twitter/Reels/YouTube slang, anti-AI-slop rules, TTS `a/e/o` markup).
- **`skills/hakim-tts-studio/`** — Drop-in skill for Motion Studio / Remotion / coding agents to generate multi-speaker Persian dialogue clips with subtitle timings via Hakim's API.

---

## Expanding Data & Continuing Training (Single GPU)

```powershell
# 1. Expand speaker-balanced, Whisper-verified, studio-denoised Persian corpus
.venv\Scripts\python.exe -m hakim_data.scale_balanced_corpus --extra-filimo 900 --extra-youtube 900

# 2. Resume training your ONE unified Hakim model in place (increase max_steps in configs/hakim_train.yaml)
.venv\Scripts\python.exe -m hakim_tts.train_hakim_flowlm --config configs/hakim_train.yaml
```

---

## License & Mandatory Attribution

**Hakim Non-Commercial Attribution License (v1.0)** — see [`LICENSE`](LICENSE):

- **NO Paid / Commercial Apps:** Using Hakim (code, weights, API, or derivatives) in any paid app, monetized SaaS, or commercial product is **strictly prohibited without written permission from [`@alixtron0`](https://github.com/alixtron0)**.
- **Free & Public Projects Welcome (Tag Required):** Free, personal, research, and open-source projects may use Hakim freely **provided they visibly credit and tag this repository**:
  > `Powered by Hakim — https://github.com/alixtron0/hakim (@alixtron0)`

<div align="center">
  <img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:8957e5,50:1f6feb,100:0d1117&height=100&section=footer" alt="Footer" />
</div>
