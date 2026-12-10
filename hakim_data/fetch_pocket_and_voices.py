"""Download mehdi-hf/pocket-tts-farsi-v2 model files and built-in voice prompts."""

from __future__ import annotations

from pathlib import Path
import urllib.request

BASE_URL = "https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2/resolve/main"
MODEL_FILES = [
    "model.yaml",
    "model.safetensors",
    "tokenizer_ph.model",
    "normalize_fa.py",
]
PROMPT_FILES = [
    ("samples/prompt_hello.wav", "assets/voices/persian_natural_1.wav"),
    ("samples/prompt_news_paragraph.wav", "assets/voices/persian_narrator.wav"),
    ("samples/prompt_short_sentence.wav", "assets/voices/persian_natural_2.wav"),
]


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"Exists: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"Downloading {url} -> {dst} ...")
    urllib.request.urlretrieve(url, str(dst))
    print(f"Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    model_dir = Path("assets/models/pocket_farsi_v2")
    for fname in MODEL_FILES:
        download(f"{BASE_URL}/{fname}", model_dir / fname)
    for rel, dst in PROMPT_FILES:
        download(f"{BASE_URL}/{rel}", Path(dst))

    # Patch model.yaml so weights_path and tokenizer point to local files cleanly
    yaml_path = model_dir / "model.yaml"
    txt = yaml_path.read_text(encoding="utf-8")
    abs_weights = str((model_dir / "model.safetensors").resolve()).replace("\\", "/")
    abs_tok = str((model_dir / "tokenizer_ph.model").resolve()).replace("\\", "/")
    lines = []
    for ln in txt.splitlines():
        if ln.strip().startswith("weights_path:"):
            lines.append(f"weights_path: {abs_weights}")
        elif ln.strip().startswith("sentencepiece_model:"):
            lines.append(f"  sentencepiece_model: {abs_tok}")
        else:
            lines.append(ln)
    (model_dir / "model_local.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote local config -> {model_dir / 'model_local.yaml'}")


if __name__ == "__main__":
    main()
