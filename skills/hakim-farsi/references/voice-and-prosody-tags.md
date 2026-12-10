# Voice Actors, Reels Modes & Prosody Markup for Hakim TTS

Hakim includes **28 studio-denoised Persian human voices** in `assets/voices/` and **9 broadcast delivery modes** (`--mode`).

## 1. Trending Reels, Explainers & Pop-Culture Voices

- `[voice:reels_in_this_world]` — Iconic deep epic "تو دنیایی که..." ("In a world...") Reels hook
- `[voice:reels_explainer_pro]` — Crisp, crystal-clear trending Persian Reels/Shorts male explainer
- `[voice:reels_female_explainer]` — Bright, clear trending Persian female explainer
- `[voice:reels_mystery_dark]` — Dark psychology / true-crime suspense baritone
- `[voice:actor_tony_stark_style]` — Charismatic, witty, fast-talking tech-hero delivery
- `[voice:game_cj_street]` — Street-smart expressive swagger (CJ GTA San Andreas vibe)
- `[voice:game_jason_gta6]` — Gritty, cool, rugged male (Jason GTA 6 vibe)
- `[voice:game_narrator_epic]` — Deep gravelly epic game-lore narrator

## 2. Expressive Voice Actors & Creators

- `[voice:baritone_narrator]` — Energetic Keoxer-style Persian YouTuber baritone
- `[voice:actor_keoxer_hype]` — High-energy Persian creator hype voice
- `[voice:actor_anime_villain]` — Deep expressive anime antagonist
- `[voice:actor_cinema_trailer]` — Cinematic movie trailer baritone
- `[voice:actor_dramatic_hero]` — Passionate dramatic anime/movie hero
- `[voice:actor_female_dramatic]` — Dramatic expressive female actor
- `[voice:actor_female_hype]` — Energetic viral female Reels creator
- `[voice:actor_female_soft]` — Gentle, warm, soothing female voice
- `[voice:actor_storyteller_warm]` — Warm emotional storyteller

## 3. Studio Delivery Modes (`--mode` or `[style:<mode>]`)

- `reels_viral` — Punchy Reels/Shorts mastering (`-14 LUFS`, 1.05x pace)
- `keoxer_youtube` — Fast energetic Persian YouTuber flow (1.08x pace)
- `trailer_in_this_world` — Deep epic trailer bass & dramatic pacing (0.94x pace)
- `explainer_fast` — Ultra-clear fast facts/tech explainer (1.09x pace)
- `game_character` — Punchy game-dialogue presence & low-mid grit (1.03x pace)
- `anime_dramatic` — Cinematic wide pauses & sub-bass warmth
- `soft_story` — Intimate warm storytelling
- `podcast_studio` — Shure SM7B broadcast podcast sound (`-16 LUFS`)
- `raw` — Unmastered neural output

## 4. Inline Dramatic Pauses & Vowel Overrides (`a / e / o`)

- Use `[pause:0.35]` anywhere for an exact dramatic beat.
- Use `ـَ` (`a`), `ـِ` (`e`), `ـُ` (`o`) for deterministic Persian homograph & ezafe overrides (`گُلِ سُرخ`, `مَرد / مُرد`).

Example:
```
[voice:reels_in_this_world] [style:trailer_in_this_world]
تو دنیایی که همه دنبال کپی کردنن، [pause:0.35] فقط یه نفر جرأت داره قانون بازی رو عوض کنه.
```
