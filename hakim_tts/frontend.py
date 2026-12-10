"""Hakim Modern Persian G2P & Colloquial Frontend.

Combines:
- Modern Persian text normalization (Arabic/Persian forms, digits, punctuation)
- Colloquial Persian & modern loanword pronunciation overrides (a/e/o/ɑ/i/u)
- Neural Persian G2P (persian-g2p-tiny ONNX) with deterministic diacritic support
- Bilingual English code-switching lexicon
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

import numpy as np
import onnxruntime as ort

from .symbols import BOS, EOS, PHONE_SET, PUNCTUATION, REPR1_TO_IPA, SP, SYMBOL_TO_ID, UNK, VOWELS

CHAR_MAP = {
    "\u064a": "\u06cc", "\u0649": "\u06cc", "\u0643": "\u06a9", "\u0629": "\u0647",
    "\u06c0": "\u0647", "\u0623": "\u0627", "\u0625": "\u0627", "\u0671": "\u0627",
    "\u0640": "", "\u200b": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
    "،": ",", "؟": "?", "؛": ";", "«": '"', "»": '"',
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "—", "―": "—",
}

PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

# Colloquial modern Persian & everyday tech/anime loanwords in Repr1 format
# (a=a, A=ɑ, e=e, o=o, i=i, u=u, S=ʃ, Z=ʒ, C=tʃ, j=dʒ, x=x, q=q, ?=ʔ, y=j)
MODERN_PERSIAN_LEXICON: dict[str, str] = {
    "می‌خوام": "mixAm", "میخوام": "mixAm",
    "می‌خوای": "mixAy", "میخوای": "mixAy",
    "می‌خواد": "mixAd", "میخواد": "mixAd",
    "می‌خوایم": "mixAym", "میخوایم": "mixAym",
    "می‌خوان": "mixAn", "میخوان": "mixAn",
    "نمی‌خوام": "nemixAm", "نمیخوام": "nemixAm",
    "نمی‌دونم": "nemidunam", "نمیدونم": "nemidunam",
    "می‌دونم": "midunam", "میدونم": "midunam",
    "می‌دونی": "miduni", "میدونی": "miduni",
    "می‌تونم": "mitunam", "میتونم": "mitunam",
    "می‌تونی": "mituni", "میتونی": "mituni",
    "نمی‌تونم": "nemitunam", "نمیتونم": "nemitunam",
    "میشه": "miSe", "می‌شه": "miSe",
    "نمیشه": "nemiSe", "نمی‌شه": "nemiSe",
    "اگه": "age", "دیگه": "dige", "مگه": "mage",
    "چیه": "Ciye", "کیه": "kiye", "کجاست": "kojAst", "کجاس": "kojAs",
    "چیکار": "CikAr", "چطوره": "Cetore", "چجوری": "Cejuri", "چجوریه": "Cejuriye",
    "اینجوری": "injuri", "اونجوری": "unjuri", "همینجوری": "haminjuri",
    "اینو": "ino", "اونو": "uno", "اونا": "unA", "اینا": "inA", "اون": "un",
    "خونه": "xune", "خیابون": "xiyAbun", "بارون": "bArun", "تهرون": "tehrun",
    "اوکی": "okey", "اوکیه": "okeye", "مرسی": "mersi",
    "خفن": "xafan", "خفنه": "xafane", "باحال": "bAhAl", "باحاله": "bAhAle",
    "دمت": "damet", "چاکریم": "CAkerim", "داداش": "dAdAS",
    "خدایی": "xodAyi", "والا": "vAllA", "اصلاً": "aslan", "اصلا": "aslan",
    "کلاً": "kollan", "کلا": "kollan", "واقعاً": "vAqean", "واقعا": "vAqean",
    "انیمه": "anime", "ویلن": "vilen", "پرامپت": "prAmpt", "مدل": "model",
    "آپدیت": "Apdeyt", "یوتیوب": "yutyub", "پادکست": "pAdkast", "چیل": "Cil",
    "حکیم": "hakim", "حکیمه": "hakime",
    "سه‌بعدی": "sebo?di", "سه بعدی": "sebo?di",
    "صداپیشه": "sedApiSe", "صداپیشه‌ها": "sedApiSehA",
    "دقیقاً": "daqiqan", "دقیقا": "daqiqan",
    "کاملاً": "kAmelan", "کاملا": "kAmelan",
    "حتماً": "hatman", "حتما": "hatman",
    "مثلاً": "masalan", "مثلا": "masalan",
    "معمولاً": "ma?mulan", "تقریباً": "taqriban",
    "منو": "mano", "خودت": "xodet", "خودم": "xodam", "خودش": "xodeS",
    "سرته": "sarete", "سرمه": "sarame", "داره": "dAre", "نداره": "nadAre",
    "استودیویی": "estudiyoyi", "استودیو": "estudiyo",
    "کاراکتر": "kArAkter", "سریال": "seriyAl", "کانال": "kAnAl",
    "ویدیو": "vidiyo", "رباتی": "robAti", "رباتیه": "robAtiye", "رباته": "robAte",
    "تکون": "tekun", "بترکه": "betereke", "پشمام": "paSmAm",
    "گوشی": "guSi", "سیستم": "sistem", "اضافه": "ezAfe",
    "محاوره‌ای": "mohAvere?i", "مصنوعی": "masnu?i", "مصنوعیه": "masnu?iye", "مصنوعی‌ها": "masnu?ihA",
}

EN_LETTERS = {
    "a": "ˈeɪ", "b": "b ˈiː", "c": "s ˈiː", "d": "d ˈiː", "e": "ˈiː", "f": "ˈɛ f",
    "g": "dʒ ˈiː", "h": "ˈeɪ tʃ", "i": "ˈaɪ", "j": "dʒ ˈeɪ", "k": "k ˈeɪ", "l": "ˈɛ l",
    "m": "ˈɛ m", "n": "ˈɛ n", "o": "ˈoʊ", "p": "p ˈiː", "q": "k j ˈuː", "r": "ˈɑːɹ",
    "s": "ˈɛ s", "t": "t ˈiː", "u": "j ˈuː", "v": "v ˈiː", "w": "d ˈʌ b əl j uː",
    "x": "ˈɛ k s", "y": "w ˈaɪ", "z": "z ˈiː",
}

_ONES = ["صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه"]
_TEENS = ["ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده"]
_TENS = ["", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود"]
_HUNDREDS = ["", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد"]

TAG_LINE_RE = re.compile(r"^\s*(?:\[voice:([a-zA-Z0-9_\-]+)\])?\s*(?:\[style:([a-zA-Z0-9_\-]+)\])?\s*(.*)$")


def int_to_persian_words(n: int) -> str:
    if n < 0:
        return "منفی " + int_to_persian_words(-n)
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n - 10]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} و {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return _HUNDREDS[h] if r == 0 else f"{_HUNDREDS[h]} و {int_to_persian_words(r)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        head = "هزار" if th == 1 else f"{int_to_persian_words(th)} هزار"
        return head if r == 0 else f"{head} و {int_to_persian_words(r)}"
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        head = f"{int_to_persian_words(m)} میلیون"
        return head if r == 0 else f"{head} و {int_to_persian_words(r)}"
    return " ".join(_ONES[int(d)] for d in str(n))


def expand_numbers(text: str) -> str:
    text = text.translate(PERSIAN_DIGITS)
    return re.sub(r"\b\d{1,9}\b", lambda m: int_to_persian_words(int(m.group(0))), text)


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = "".join(CHAR_MAP.get(ch, ch) for ch in s)
    s = expand_numbers(s)
    # Keep tanvin fatha (\u064b), short-vowel diacritics (\u064e a, \u064f o, \u0650 e) and tashdid (\u0651).
    s = re.sub(r"[\u064c-\u064d\u0652-\u065f\u0670]", "", s)
    s = re.sub(r"\.{3,}", "…", s)
    s = re.sub(r"-{2,}|\s-\s", "—", s)
    s = re.sub(r"\u200c+", "\u200c", s)
    s = re.sub(r"\s+\u200c|\u200c\s+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_sentences(text: str, max_chars: int = 110) -> list[str]:
    cleaned = re.sub(r"[\s\ufeff]+", " ", text).strip()
    if not cleaned:
        return []
    marked = re.sub(r'([.!؟?…]["\')\]»]?)\s+', r"\1\n", cleaned)
    raw = [
        s.strip()
        for s in marked.split("\n")
        if re.search(r"[\w\u0600-\u06FF]", s)
    ]
    out: list[str] = []
    for s in raw:
        if len(s) <= max_chars:
            out.append(s)
            continue
        clauses = [
            c.strip()
            for c in re.split(r"(?<=[،,؛;:—])\s+", s)
            if re.search(r"[\w\u0600-\u06FF]", c)
        ]
        out.extend(clauses if len(clauses) > 1 else [s])
    return out


def parse_script_lines(script: str, default_voice: str = "mana_natural", default_style: str = "conversational") -> list[tuple[str, str, str]]:
    """Parse multi-line scripts with optional [voice:...] and [style:...] tags."""
    cur_voice, cur_style = default_voice, default_style
    items: list[tuple[str, str, str]] = []
    for raw_line in script.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = TAG_LINE_RE.match(line)
        if m:
            if m.group(1):
                cur_voice = m.group(1)
            if m.group(2):
                cur_style = m.group(2)
            body = m.group(3).strip()
            if body:
                items.append((cur_voice, cur_style, body))
    return items


@dataclass
class PhonemizedSentence:
    symbols: list[str]
    ids: np.ndarray
    stress: np.ndarray
    repr1: str


class HakimFrontend:
    """Modern Persian + English G2P frontend backed by persian-g2p-tiny ONNX + colloquial lexicon."""

    def __init__(self, models_dir: str | Path = "assets/models", custom_lexicon: dict[str, str] | None = None):
        self.models_dir = Path(models_dir)
        g2p_dir = self.models_dir / "g2p"
        self.enc_sess = ort.InferenceSession(str(g2p_dir / "g2p_encoder.onnx"), providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(g2p_dir / "g2p_decoder.onnx"), providers=["CPUExecutionProvider"])

        self.en_lex: dict[str, str] = {}
        lex_path = self.models_dir / "lexicon_en.tsv"
        if lex_path.exists():
            for line in lex_path.read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    w, ipa = line.split("\t", 1)
                    self.en_lex[w] = ipa.strip()

        self.fa_lex: dict[str, str] = dict(MODERN_PERSIAN_LEXICON)
        if custom_lexicon:
            self.fa_lex.update(custom_lexicon)

    @staticmethod
    def _byt5_encode(text: str) -> np.ndarray:
        raw = text.encode("utf-8")
        ids = np.empty(len(raw) + 1, dtype=np.int64)
        for i, b in enumerate(raw):
            ids[i] = b + 3
        ids[-1] = 1
        return ids

    @staticmethod
    def _byt5_decode(ids: list[int]) -> str:
        raw = bytes(i - 3 for i in ids if 3 <= i <= 258)
        return raw.decode("utf-8", errors="ignore").strip()

    def _run_neural_fa_g2p(self, clause: str, max_len: int = 256) -> str:
        in_ids = self._byt5_encode(clause)[None, :]
        attn = np.ones_like(in_ids, dtype=np.int64)
        enc_hidden = self.enc_sess.run(None, {"input_ids": in_ids, "attention_mask": attn})[0]

        dec_ids = [0]
        for _ in range(max_len):
            d_arr = np.array([dec_ids], dtype=np.int64)
            logits = self.dec_sess.run(
                None,
                {
                    "decoder_input_ids": d_arr,
                    "encoder_hidden_states": enc_hidden,
                    "encoder_attention_mask": attn,
                },
            )[0]
            best_id = int(np.argmax(logits[0, -1]))
            if best_id == 1:
                break
            dec_ids.append(best_id)
        return self._byt5_decode(dec_ids[1:])

    def fa_to_repr1(self, span: str) -> str:
        """Convert Persian span to Repr1 using neural G2P + colloquial word overrides."""
        words = span.split()
        neural = self._run_neural_fa_g2p(span).split()
        if len(neural) != len(words):
            # Fallback to word-by-word override when lengths diverge
            out_words = []
            for w in words:
                plain = re.sub(r"[\u064e-\u0651]", "", w)
                if plain in self.fa_lex and not re.search(r"[\u064e-\u0650]", w):
                    out_words.append(self.fa_lex[plain])
                else:
                    out_words.append(self._run_neural_fa_g2p(w))
            return " ".join(out_words)

        merged: list[str] = []
        for orig, pred in zip(words, neural):
            # Honor explicit user diacritics first
            if re.search(r"[\u064e-\u0650]", orig):
                merged.append(pred)
                continue
            ez = ""
            m = re.match(r"^(.*?)-(ye|e)$", pred)
            if m:
                ez = f"-{m.group(2)}"
            if orig in self.fa_lex:
                merged.append(self.fa_lex[orig] + ez)
            else:
                merged.append(pred)
        return " ".join(merged)

    @staticmethod
    def _repr1_to_words(repr1: str) -> list[list[tuple[str, int]]]:
        words: list[list[tuple[str, int]]] = []
        for raw_w in repr1.strip().split():
            m = re.match(r"^(.*?)-(ye|e)$", raw_w)
            stem = (m.group(1) if m and m.group(1) else raw_w).replace("-", "")
            ez = m.group(2) if m and m.group(1) else ""
            if len(stem) >= 2 and stem[0] == "?" and stem[1] in "aAeoiu":
                stem = stem[1:]
            phones: list[tuple[str, int]] = []
            i = 0
            while i < len(stem):
                if i + 1 < len(stem) and stem[i] == "z" and stem[i + 1] == "h":
                    phones.append(("ʒ", 0))
                    i += 2
                    continue
                ipa = REPR1_TO_IPA.get(stem[i])
                if ipa:
                    phones.append((ipa, 0))
                i += 1
            for idx in range(len(phones) - 1, -1, -1):
                if phones[idx][0] in VOWELS:
                    phones[idx] = (phones[idx][0], 1)
                    break
            if ez:
                for ch in ez:
                    ipa = REPR1_TO_IPA.get(ch)
                    if ipa:
                        phones.append((ipa, 2 if ipa in VOWELS else 0))
            if phones:
                words.append(phones)
        return words

    @staticmethod
    def _en_rule_fallback(word: str) -> str:
        out: list[str] = []
        i = 0
        single = {
            "a": "æ", "b": "b", "c": "k", "d": "d", "e": "ɛ", "f": "f", "g": "ɡ", "h": "h",
            "i": "ɪ", "j": "dʒ", "k": "k", "l": "l", "m": "m", "n": "n", "o": "ɑː", "p": "p",
            "q": "k", "r": "ɹ", "s": "s", "t": "t", "u": "ʌ", "v": "v", "w": "w", "x": "k s",
            "y": "j", "z": "z",
        }
        while i < len(word):
            r = word[i:]
            if r.startswith("tion"):
                out.extend(["ʃ", "ə", "n"]); i += 4
            elif r.startswith("ch"):
                out.append("tʃ"); i += 2
            elif r.startswith("sh"):
                out.append("ʃ"); i += 2
            elif r.startswith("th"):
                out.append("θ"); i += 2
            elif r.startswith("ph"):
                out.append("f"); i += 2
            elif r.startswith("ng"):
                out.append("ŋ"); i += 2
            elif r.startswith(("ee", "ea")):
                out.append("iː"); i += 2
            elif r.startswith("oo"):
                out.append("uː"); i += 2
            elif r.startswith(("ou", "ow")):
                out.append("aʊ"); i += 2
            elif r.startswith(("ai", "ay")):
                out.append("eɪ"); i += 2
            elif r.startswith("ck"):
                out.append("k"); i += 2
            else:
                m = single.get(word[i])
                if m:
                    out.extend(m.split())
                i += 1
        return " ".join(out)

    def _english_to_words(self, span: str) -> list[list[tuple[str, int]]]:
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", span)
        words: list[list[tuple[str, int]]] = []
        for match in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", spaced):
            w = match.group(0)
            low = w.lower()
            ipa_str = self.en_lex.get(low)
            if not ipa_str:
                if (2 <= len(w) <= 4 and w.isupper() and not re.search(r"[AEIOU]", w)) or w in {"AI", "UI", "UX", "ID", "OS", "TV", "PC", "OK", "TTS", "G2P"}:
                    ipa_str = " ".join(EN_LETTERS.get(c, "") for c in low if c in EN_LETTERS)
                elif low.endswith("s") and low[:-1] in self.en_lex:
                    ipa_str = self.en_lex[low[:-1]] + " z"
                elif low.endswith("ing") and (low[:-3] in self.en_lex or (low[:-3] + "e") in self.en_lex):
                    ipa_str = self.en_lex.get(low[:-3], self.en_lex.get(low[:-3] + "e", "")) + " ɪ ŋ"
                elif low.endswith("ed") and (low[:-2] in self.en_lex or (low[:-2] + "e") in self.en_lex):
                    ipa_str = self.en_lex.get(low[:-2], self.en_lex.get(low[:-2] + "e", "")) + " d"
                else:
                    ipa_str = self._en_rule_fallback(low)
            units: list[tuple[str, int]] = []
            for u in ipa_str.split():
                lvl = 0
                if u.startswith("ˈ"):
                    lvl, u = 1, u[1:]
                elif u.startswith("ˌ"):
                    lvl, u = 2, u[1:]
                if u in PHONE_SET:
                    units.append((u, lvl))
            if units:
                words.append(units)
        return words

    @staticmethod
    def _split_punct_chunks(text: str) -> list[tuple[bool, str]]:
        pieces: list[tuple[bool, str]] = []
        start = 0
        for i, ch in enumerate(text):
            if ch not in PUNCTUATION:
                continue
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if ch == "'" and prev.isalnum() and nxt.isalnum():
                continue
            if ch in ".,:" and prev.isdigit() and nxt.isdigit():
                continue
            seg = text[start:i].strip()
            if seg:
                pieces.append((False, seg))
            pieces.append((True, ch))
            start = i + 1
        tail = text[start:].strip()
        if tail:
            pieces.append((False, tail))
        return pieces

    @staticmethod
    def _split_lang_spans(piece: str) -> list[tuple[str, str]]:
        has_fa = bool(re.search(r"[\u0600-\u06FF]", piece))
        has_en = bool(re.search(r"[A-Za-z]", piece))
        if has_fa and not has_en:
            return [("fa", piece)]
        if has_en and not has_fa:
            return [("en", piece)]
        if not has_fa and not has_en:
            return [("fa", piece)]
        spans: list[tuple[str, str]] = []
        cur: str | None = None
        buf: list[str] = []
        for tok in piece.split():
            lang = "fa" if re.search(r"[\u0600-\u06FF]", tok) else ("en" if re.search(r"[A-Za-z]", tok) else (cur or "fa"))
            if cur and lang != cur:
                spans.append((cur, " ".join(buf)))
                buf = []
            cur = lang
            buf.append(tok)
        if buf and cur:
            spans.append((cur, " ".join(buf)))
        return spans

    def phonemize(self, sentence: str) -> PhonemizedSentence | None:
        s = sentence.strip()
        if not s:
            return None
        if s[-1] not in ".!؟?…،,;؛:":
            s += "."
        norm = normalize_text(s)
        syms: list[str] = [BOS]
        stress: list[int] = [0]
        repr_parts: list[str] = []

        for is_punct, val in self._split_punct_chunks(norm):
            if is_punct:
                if syms[-1] != val and val in SYMBOL_TO_ID:
                    syms.append(val)
                    stress.append(0)
                continue
            for lang, span in self._split_lang_spans(val):
                if lang == "fa":
                    r1 = self.fa_to_repr1(span)
                    repr_parts.append(r1)
                    words = self._repr1_to_words(r1)
                else:
                    repr_parts.append(span)
                    words = self._english_to_words(span)
                for w in words:
                    prev = syms[-1]
                    if prev in PHONE_SET or prev == UNK:
                        syms.append(SP)
                        stress.append(0)
                    for ph, lvl in w:
                        if ph in PHONE_SET:
                            syms.append(ph)
                            stress.append(lvl)
                        else:
                            syms.append(UNK)
                            stress.append(0)

        syms.append(EOS)
        stress.append(0)
        if not any(sym in PHONE_SET for sym in syms):
            return None
        ids = np.array([SYMBOL_TO_ID[sym] for sym in syms], dtype=np.int64)
        st = np.array(stress, dtype=np.int64)
        return PhonemizedSentence(symbols=syms, ids=ids, stress=st, repr1=" ".join(repr_parts))
