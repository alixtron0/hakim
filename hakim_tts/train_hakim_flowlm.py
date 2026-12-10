"""One-command launcher to fine-tune your own Hakim-FlowLM Persian TTS model on RTX 5070."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Hakim-FlowLM neural Persian TTS on CUDA.")
    parser.add_argument("--config", type=Path, default=Path("configs/hakim_rtx5070_finetune.yaml"))
    parser.add_argument("--pocket-repo", type=Path, default=Path("reference/pocket-tts"))
    args = parser.parse_args()

    train_py = args.pocket_repo / "training" / "train.py"
    if not train_py.exists():
        raise SystemExit(f"Pocket-TTS training repo not found at {args.pocket_repo}")

    env_path = str(args.pocket_repo.resolve())
    cmd = [sys.executable, str(train_py.resolve()), str(args.config.resolve())]
    print(f"Launching Hakim-FlowLM training on GPU:\n  PYTHONPATH={env_path}\n  {' '.join(cmd)}")
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = env_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
