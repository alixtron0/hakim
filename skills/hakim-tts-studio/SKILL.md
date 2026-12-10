---
name: hakim-tts-studio
description: Connect Motion Studio, Remotion, or any video/audio pipeline to the local Hakim Persian Neural TTS & Multi-Speaker Dialogue API (http://127.0.0.1:8790). Use when generating Persian voiceovers, Reels/Shorts narrations, or multi-character conversations with per-turn subtitle timestamps.
---

# Hakim TTS & Multi-Speaker Dialogue Skill (for Motion Studio)

Use this skill whenever a video clip, Reel, YouTube Short, or animation needs **native modern Persian voiceover** or **multiple characters talking to each other** with automatic per-turn timestamps for subtitles and camera cuts.

## 1. Ensure Hakim API Server is Running

Check `GET http://127.0.0.1:8790/api/health`. If not running, start it from `c:\Users\TS\Desktop\hakim`:

```powershell
cd C:\Users\TS\Desktop\hakim
.venv\Scripts\python.exe -m hakim_tts.cli serve --port 8790
```

## 2. Assign Voices by Character Archetype

Pick distinct voices so every speaker in a clip sounds unmistakably different:
- **Epic "In a world..." / Reels Hook:** `reels_in_this_world` (`mode: trailer_in_this_world`)
- **Keoxer-style Energetic Persian YouTuber:** `baritone_narrator` or `actor_keoxer_hype` (`mode: keoxer_youtube`)
- **Fast Tech / Facts Explainer (Male / Female):** `reels_explainer_pro` / `reels_female_explainer` or `studio_female_bright` (`mode: explainer_fast`)
- **Deep Anime Villain / Antagonist:** `actor_anime_villain` or `anime_villain_bass` (`mode: anime_dramatic`)
- **Charismatic Hero / Action Character:** `actor_tony_stark_style` / `actor_dramatic_hero` / `studio_ex01_emphasis` (`mode: game_character`)
- **Street / Rugged Game Character:** `game_cj_street` / `game_jason_gta6` (`mode: game_character`)
- **Dramatic / Soft Female Character:** `actor_female_dramatic` / `actor_female_hype` / `actor_female_soft` (`mode: reels_viral` or `soft_story`)
- **Custom Character Voice:** Upload any 4-second `.wav`/`.mp3` via `POST /api/upload_voice` (auto-denoised & trimmed).

## 3. Generate a Multi-Speaker Clip + Subtitle Timings (`POST /api/dialogue`)

Always write the Persian lines using the `hakim-farsi` skill rules first (real modern Iranian Persian, `[pause:0.35]` for dramatic beats, `ـَ ـِ ـُ` diacritics on homographs). Then call `POST http://127.0.0.1:8790/api/dialogue`:

```json
{
  "turns": [
    {
      "speaker": "reels_in_this_world",
      "mode": "trailer_in_this_world",
      "text": "تو دنیایی که همه کپی می‌کنن، [pause:0.35] فقط یه تیم بازی رو عوض کرد.",
      "pause_after": 0.30
    },
    {
      "speaker": "baritone_narrator",
      "mode": "keoxer_youtube",
      "text": "سلام بچه‌ها! ببین این چیزی که الان می‌خوای ببینی واقعاً پشماتو می‌ریزونه!",
      "pause_after": 0.25
    },
    {
      "speaker": "reels_female_explainer",
      "mode": "explainer_fast",
      "text": "دقیقاً، و جالب‌ترش اینه که همه‌ش آفلاین روی سیستم خودت اجرا میشه.",
      "pause_after": 0.20
    }
  ],
  "best_of": 2,
  "mastering": true,
  "format": "json"
}
```

Response returns:
- `audio_base64`: 24 kHz studio-mastered WAV (`-14 LUFS`, loudness-matched across all speakers)
- `timings`: exact `[{index, speaker, mode, text, start_sec, end_sec, duration_sec}]` ready to drive Remotion captions, speaker highlights, and scene cuts!

## 4. Python Helper (Zero Dependencies)

```python
import sys
sys.path.insert(0, r"C:\Users\TS\Desktop\hakim")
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
