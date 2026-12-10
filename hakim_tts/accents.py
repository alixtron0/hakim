"""Persian accent adapters (Tehrani & Isfahani) for Hakim TTS frontends.

Transforms standard or conversational Persian text into authentic Tehrani or Isfahani
spoken forms before G2P / IPA conversion.
"""

from __future__ import annotations

import re

TEHRANI_SUBS: list[tuple[str, str]] = [
    (r"\bمی‌خواهم\b", "می‌خوام"),
    (r"\bمی‌خواهی\b", "می‌خوای"),
    (r"\bمی‌خواهد\b", "می‌خواد"),
    (r"\bنمی‌دانم\b", "نمی‌دونم"),
    (r"\bمی‌دانم\b", "می‌دونم"),
    (r"\bمی‌دانی\b", "می‌دونی"),
    (r"\bمی‌توانم\b", "می‌تونم"),
    (r"\bمی‌توانی\b", "می‌تونی"),
    (r"\bنمی‌توانم\b", "نمی‌تونم"),
    (r"\bمی‌گویم\b", "میگم"),
    (r"\bمی‌گویی\b", "میگی"),
    (r"\bمی‌گوید\b", "میگه"),
    (r"\bمی‌شود\b", "میشه"),
    (r"\bنمی‌شود\b", "نمیشه"),
    (r"\bاگر\b", "اگه"),
    (r"\bدیگر\b", "دیگه"),
    (r"\bمگر\b", "مگه"),
    (r"\bتهران\b", "تهرون"),
    (r"\bخانه\b", "خونه"),
    (r"\bخیابان\b", "خیابون"),
    (r"\bباران\b", "بارون"),
    (r"\bاین را\b", "اینو"),
    (r"\bآن را\b", "اونو"),
    (r"\bآن\b", "اون"),
    (r"\bرا\b", "رو"),
]

# Signature Isfahani morphological shifts (applied on top of colloquial Persian)
ISFAHANI_SUBS: list[tuple[str, str]] = [
    (r"\bبهش\b", "بِهِس"),
    (r"\bازش\b", "اَزِس"),
    (r"\bباهاش\b", "باهاس"),
    (r"\bتوش\b", "توس"),
    (r"\bروش\b", "روس"),
    (r"\bچشه\b", "چِشِس"),
    (r"\bچیه\b", "چِس"),
    (r"\bکجاست\b", "کُجاس"),
    (r"\bاینجاست\b", "اینجاس"),
    (r"\bاونجاست\b", "اونجاس"),
    (r"\bنیست\b", "نیس"),
    (r"\bراست\b", "راس"),
    (r"\bحالش\b", "حالِس"),
    (r"\bکارش\b", "کارِس"),
    (r"\bاسمش\b", "اسمِس"),
    (r"\bگوشیش\b", "گوشیس"),
    (r"\bصداش\b", "صِداس"),
    (r"\bخودش\b", "خودِس"),
    (r"\bهمش\b", "هَمِس"),
    (r"\bهمه‌ش\b", "هَمِس"),
    (r"\bمی‌خوادش\b", "می‌خوادِس"),
    (r"\bنشونش\b", "نِشونِس"),
    (r"\bببینش\b", "بِبینِس"),
    (r"\bدیدی‌ش\b", "دیدیس"),
    (r"\bندیدیش\b", "نَدیدیس"),
    (r"\bچقدر\b", "چِقَد"),
    (r"\bبیا\b", "بِیا"),
    (r"\bببین\b", "بِبین"),
]

SUPPORTED_ACCENTS = ("neutral", "tehrani", "isfahani")


def apply_accent(text: str, accent: str = "tehrani") -> str:
    acc = (accent or "neutral").strip().lower()
    if acc == "neutral":
        return text
    out = text
    for pat, rep in TEHRANI_SUBS:
        out = re.sub(pat, rep, out)
    if acc == "isfahani":
        for pat, rep in ISFAHANI_SUBS:
            out = re.sub(pat, rep, out)
    return out
