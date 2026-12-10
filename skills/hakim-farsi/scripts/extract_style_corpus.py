"""Extract modern Persian vocabulary, colloquial phrases, and style statistics
from real texts or audio/video transcripts to feed the Hakim Farsi skill.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

PERSIAN_WORD_RE = re.compile(r"[\u0600-\u06FF\u200c]{2,}")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?\n])\s+")

COLLOQUIAL_MARKERS = [
    "می‌خوام", "میخوام", "نمی‌دونم", "نمیدونم", "می‌تونم", "میتونم",
    "اگه", "دیگه", "مگه", "چیه", "چیکار", "اینجوری", "اونجوری",
    "ببین", "راستش", "اصلاً", "اصلا", "کلاً", "کلا", "خدایی",
    "دمت", "خفن", "خفنه", "اوکی", "اوکیه", "باشه", "آره", "نه بابا",
    "دارم", "داره", "میگه", "میگم", "میرم", "میاد", "میشه", "نمیشه",
]


def load_texts(input_path: Path) -> list[str]:
    texts: list[str] = []
    files = [input_path] if input_path.is_file() else sorted(input_path.rglob("*"))
    for fp in files:
        if not fp.is_file():
            continue
        suffix = fp.suffix.lower()
        if suffix in {".txt", ".md", ".srt", ".vtt"}:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            if suffix in {".srt", ".vtt"}:
                lines = [
                    ln.strip()
                    for ln in raw.splitlines()
                    if ln.strip() and "-->" not in ln and not ln.strip().isdigit() and not ln.startswith("WEBVTT")
                ]
                raw = "\n".join(lines)
            texts.append(raw)
        elif suffix == ".jsonl":
            for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                        texts.append(obj["text"])
                except json.JSONDecodeError:
                    continue
    return texts


def analyze_corpus(texts: list[str], top_k: int = 120) -> dict:
    word_counts: Counter[str] = Counter()
    bigram_counts: Counter[str] = Counter()
    marker_counts: Counter[str] = Counter()
    sample_sentences: list[str] = []

    for blob in texts:
        for sent in SENTENCE_SPLIT_RE.split(blob):
            sent = re.sub(r"\s+", " ", sent).strip()
            if len(sent) < 8 or len(sent) > 180:
                continue
            words = PERSIAN_WORD_RE.findall(sent)
            if len(words) < 3:
                continue
            word_counts.update(words)
            for a, b in zip(words, words[1:]):
                bigram_counts[f"{a} {b}"] += 1
            for m in COLLOQUIAL_MARKERS:
                if m in sent:
                    marker_counts[m] += 1
            if len(sample_sentences) < 80:
                sample_sentences.append(sent)

    return {
        "total_tokens": sum(word_counts.values()),
        "unique_tokens": len(word_counts),
        "top_words": word_counts.most_common(top_k),
        "top_bigrams": bigram_counts.most_common(top_k),
        "colloquial_markers": marker_counts.most_common(),
        "sample_sentences": sample_sentences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract modern Persian style corpus for Hakim skill.")
    parser.add_argument("--input", required=True, type=Path, help="File or directory of .txt/.srt/.vtt/.jsonl")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON path")
    parser.add_argument("--top-k", type=int, default=120)
    args = parser.parse_args()

    texts = load_texts(args.input)
    report = analyze_corpus(texts, top_k=args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {report['total_tokens']} Persian tokens ({report['unique_tokens']} unique) -> {args.output}")


if __name__ == "__main__":
    main()
