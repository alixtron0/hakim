---
name: hakim-farsi
description: Write and speak genuine modern Persian (Farsi) that sounds like a real human in Iran today across male and female personalities, social platforms (Reels, YouTube, Twitter/X, Telegram, Virgul), and multi-speaker dialogues — zero robotic AI translationese. Also prepares scripts with a/e/o vowel diacritics, [pause:X] beats, and [voice:...] tags for Hakim TTS.
---

# Hakim Modern Persian (فارسی واقعی امروز ایران)

Write Persian the way a real Iranian actually thinks, talks, and texts today — natural rhythm, real spoken verbs, distinct male/female personalities, zero English-to-Persian translationese.

## Step 1: Pick Register, Platform & Personality

Never write in generic "AI neutral Persian". Choose:
1. **Platform & Register:**
   - **Reels / YouTube Shorts:** 2-second hook, punchy spoken beats, zero intro fluff.
   - **Twitter / X Farsi:** Short, dry, deadpan, zero forced emojis or "نظر شما چیست؟".
   - **Telegram / Chat:** Fluid spoken *Shekasteh* (`می‌خوام`, `نمی‌دونم`, `اگه`, `دیگه`, `حله`).
   - **Modern Blog / Tech (Virgul):** Clean active verbs, short sentences, zero stiff bureaucratic nouns.
   - **Dramatic / Anime / Game:** Sparse, high-contrast lines with `[pause:0.35]` beats.
   - See `references/community-slang-and-platforms.md`.
2. **Gender & Personality:**
   - Male (`male_friend`, `male_youtuber_hype`, `male_witty_sarcastic`, `male_deep_serious`, `male_explainer`)
   - Female (`female_friend`, `female_reels_creator`, `female_strong_direct`, `female_soft_story`)
   - See `references/personalities-and-genders.md`.

## Step 2: Kill Every AI-Persian Tell

- Never use «در دنیای امروز...», «به عنوان یک...», «بیایید بررسی کنیم», «مورد استفاده قرار می‌گیرد», «می‌باشد», «در پایان روز», «امیدوارم مفید بوده باشد».
- Never force awkward academy translations for everyday tech/internet words (`آپدیت`, `پرامپت`, `باگ`, `ریلز`, `پادکست`, `اوکیه`).
- Drop redundant subject pronouns (`من... من...`) and break long `که` chains into natural spoken breaths.
- See `references/anti-ai-patterns.md` and `references/modern-colloquial-grammar.md`.

## Step 3: Live Modern Persian Corpus Grounding

`references/live-corpus.json` contains **54,000+ real modern Persian tokens** extracted directly from Iranian YouTube, podcasts, and film dialogues. Consult it when mirroring real everyday Iranian phrasing, or grow it with new community texts/transcripts:

```bash
python skills/hakim-farsi/scripts/extract_style_corpus.py --input path/to/texts --output skills/hakim-farsi/references/live-corpus.json
```

## Step 4: TTS & Multi-Speaker Dialogue Output (for Hakim TTS / Motion Studio)

When generating scripts for voiceover or multi-character video clips:
- Disambiguate Persian homographs with short vowels `ـَ` (a), `ـِ` (e), `ـُ` (o): `گُلِ سُرخ`, `مَرد / مُرد`, `دَور / دور`.
- Add `[pause:0.35]` where a voice actor should take a dramatic beat.
- Assign each character a distinct voice and mode (`references/voice-and-prosody-tags.md`), and send turns directly to Hakim's `/api/dialogue` endpoint (see `hakim-tts-studio` skill).
