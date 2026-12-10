"""Automatic Iranian Persian short-vowel diacritizer for ambiguous words."""

from __future__ import annotations

import re

# High-frequency colloquial & technical words where short vowels are often misread
PERSIAN_VOWEL_LEXICON: dict[str, str] = {
    "تکون": "تِکون",
    "سرته": "سَرِتِه",
    "سرت": "سَرِت",
    "سه‌بعدی": "سه‌بُعدی",
    "سه بعدی": "سه‌بُعدی",
    "کاراکتر": "کاراکتِر",
    "مختلف": "مُختَلِف",
    "صداپیشه": "صِداپیشه",
    "بسازم": "بِسازم",
    "بسازه": "بِسازه",
    "بسازیم": "بِسازیم",
    "بده": "بِده",
    "بگو": "بِگو",
    "ببینم": "بِبینم",
    "ببین": "بِبین",
    "دفعه": "دَفعه",
    "فکری": "فِکری",
    "فکر": "فِکر",
    "سریال": "سِریال",
    "کل": "کُلِ",
    "ده": "دَه",
    "رباتی": "رُباتی",
    "رباتیه": "رُباتیه",
    "مدل": "مُدِل",
    "حکیم": "حَکیم",
    "حکیمه": "حَکیمه",
    "موتور": "موتور",
    "محاوره‌ای": "مُحاوره‌ای",
    "سیستم": "سیستِم",
    "استودیویی": "اِستودیویی",
    "معلومه": "مَعلومه",
    "هنوز": "هَنوز",
    "نگاه": "نِگاه",
    "صبر": "صَبر",
    "جدی": "جِدّی",
    "دقیقاً": "دَقیقاً",
    "کاملاً": "کامِلاً",
    "اضافه": "اِضافه",
    "خراب": "خَراب",
    "چهل": "چِهِل",
    "سی و هشت": "سی و هَشت",
    "طبیعی": "طَبیعی",
    "اجرا": "اِجرا",
    "اولین": "اَوَّلین",
    "خودت": "خُودِت",
    "خود": "خُودِ",
    "گوشی": "گوشی",
    "منو": "مَنو",
    "برای": "بَرایِ",
    "ولی": "وَلی",
    "اما": "اَمّا",
    "ایده": "ایده",
    "ایده‌ی": "ایده‌یِ",
}

_SORTED_KEYS = sorted(PERSIAN_VOWEL_LEXICON.keys(), key=len, reverse=True)
_LEX_RE = re.compile(r"(?<![\u0600-\u06FF])(" + "|".join(re.escape(k) for k in _SORTED_KEYS) + r")(?![\u0600-\u06FF\u064e\u064f\u0650\u0651])")


def apply_persian_diacritics(text: str) -> str:
    """Inject surgical Iranian Persian short vowels on ambiguous words."""
    return _LEX_RE.sub(lambda m: PERSIAN_VOWEL_LEXICON[m.group(1)], text)
