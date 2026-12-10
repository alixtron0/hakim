"""Download and inspect open Persian speech datasets from Hugging Face for Hakim TTS."""

from __future__ import annotations

import argparse

RECOMMENDED_DATASETS = {
    "mana-tts": {
        "repo": "MahtaFetrat/Mana-TTS",
        "license": "CC0-1.0",
        "notes": "Clean studio Persian female speech (used in tiny-ava v2).",
    },
    "persian-conversational": {
        "repo": "mmahdi-sz/persian-conversational-audio-raw",
        "license": "Check HF card",
        "notes": "751h raw everyday conversational Persian voice messages (great for colloquial speech & text).",
    },
    "persian-speech-clean": {
        "repo": "Thomcles/Persian-Farsi-Speech",
        "license": "Check HF card",
        "notes": "Denoised, DNSMOS-filtered multi-speaker Persian speech.",
    },
    "homorich-g2p": {
        "repo": "MahtaFetrat/HomoRich-G2P-Persian",
        "license": "Check HF card",
        "notes": "Persian homograph & ezafe G2P dataset (a/e/o vowel disambiguation).",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="List or preview open Persian datasets on Hugging Face.")
    parser.add_argument("--list", action="store_true", help="List recommended Persian datasets")
    parser.add_argument("--download", choices=sorted(RECOMMENDED_DATASETS.keys()), help="Stream a small sample to verify access")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    if args.list or not args.download:
        for key, info in RECOMMENDED_DATASETS.items():
            print(f"- {key:22s} | {info['repo']} | {info['notes']}")
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install datasets first: uv pip install datasets huggingface-hub") from exc

    repo = RECOMMENDED_DATASETS[args.download]["repo"]
    print(f"Streaming {args.samples} samples from {repo} ...")
    ds = load_dataset(repo, split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx >= args.samples:
            break
        keys = [k for k in row.keys() if k != "audio"]
        preview = {k: str(row[k])[:80] for k in keys}
        print(f"[{idx}] {preview}")


if __name__ == "__main__":
    main()
