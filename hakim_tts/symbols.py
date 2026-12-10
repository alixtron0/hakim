"""Unified 84-symbol Persian + English IPA symbol table compatible with tiny-ava v2."""

from __future__ import annotations

SAMPLE_RATE = 24000
HOP_LENGTH = 256

SYMBOLS: list[str] = [
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
    ",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…",
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ", "q", "x", "r",
    "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
    "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
    "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
    "a", "e", "o", "u", "ɑ",
]

BOS = "<bos>"
EOS = "<eos>"
SP = "<sp>"
UNK = "<unk>"

SYMBOL_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL: dict[int, str] = {i: s for i, s in enumerate(SYMBOLS)}

PUNCTUATION: set[str] = {",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"}
PHONE_SET: set[str] = set(SYMBOLS[17:])
PHONE_IDS: set[int] = {SYMBOL_TO_ID[s] for s in PHONE_SET}
VOWELS: set[str] = set(SYMBOLS[46:])

BASE_VOICES: list[str] = ["parisa", "voa_man", "mana", "en_f2"]

STYLES: list[str] = [
    "neutral",
    "conversational",
    "dramatic",
    "villain",
    "soft",
    "whisper",
    "energetic",
    "angry",
    "sad",
]

REPR1_TO_IPA: dict[str, str] = {
    "a": "a", "A": "ɑ", "e": "e", "o": "o", "i": "i", "u": "u",
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ", "q": "q", "?": "ʔ",
    "f": "f", "v": "v", "s": "s", "z": "z", "S": "ʃ", "Z": "ʒ", ";": "ʒ", "x": "x", "h": "h",
    "C": "tʃ", "j": "dʒ", "m": "m", "n": "n", "l": "l", "r": "r", "y": "j",
}
