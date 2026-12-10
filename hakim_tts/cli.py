"""Command-line interface for Hakim Neural TTS & Reels Studio."""

from __future__ import annotations

import argparse
from pathlib import Path

from .accents import SUPPORTED_ACCENTS
from .frontend import HakimFrontend
from .neural_engine import VOICE_MODES
from .voices import STYLE_PRESETS, VOICE_PRESETS


def main() -> None:
    parser = argparse.ArgumentParser(prog="hakim-tts", description="Hakim Modern Persian Neural TTS & Reels Studio")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_voices = sub.add_parser("voices", help="List available voice prompts and studio modes")
    p_voices.add_argument("--voices-dir", type=Path, default=Path("assets/voices"))
    p_voices.set_defaults(func=_cmd_voices)

    p_g2p = sub.add_parser("g2p", help="Inspect modern Persian G2P (a/e/o vowels & IPA)")
    p_g2p.add_argument("text", help="Persian or bilingual text")
    p_g2p.add_argument("--models-dir", default="assets/models")
    p_g2p.set_defaults(func=_cmd_g2p)

    p_speak = sub.add_parser("speak", help="Synthesize studio-mastered Persian speech to WAV")
    p_speak.add_argument("text", nargs="?", help="Text to speak (or use --script-file)")
    p_speak.add_argument("--script-file", type=Path, help="Multi-voice script file with [voice:...] tags")
    p_speak.add_argument("--backend", default="chatterbox", choices=["chatterbox", "hakim_v2", "omnivoice", "f5", "neural", "tiny"])
    p_speak.add_argument("--accent", default="neutral", choices=list(SUPPORTED_ACCENTS))
    p_speak.add_argument("--voice", default="baritone_narrator", help="Voice name in assets/voices/ OR path to any .wav")
    p_speak.add_argument("--instruct", default=None, help="Optional voice design prompt (e.g. 'male, adult, deep')")
    p_speak.add_argument("--mode", default="reels_viral", choices=sorted(VOICE_MODES.keys()))
    p_speak.add_argument("--speed", type=float, default=None)
    p_speak.add_argument("--temp", type=float, default=None)
    p_speak.add_argument("--decode-steps", type=int, default=None, choices=[1, 2, 3, 4])
    p_speak.add_argument("--best-of", type=int, default=2, choices=[1, 2, 3])
    p_speak.add_argument("--no-mastering", action="store_true")
    p_speak.add_argument("--style", default="conversational", choices=sorted(STYLE_PRESETS.keys()))
    p_speak.add_argument("--model-config", default=None)
    p_speak.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_speak.add_argument("--out", "-o", type=Path, default=Path("outputs/hakim_out.wav"))
    p_speak.add_argument("--models-dir", default="assets/models")
    p_speak.set_defaults(func=_cmd_speak)

    p_serve = sub.add_parser("serve", help="Launch local Hakim Reels & Shorts Web Studio")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8790)
    p_serve.add_argument("--backend", default="chatterbox", choices=["chatterbox", "hakim_v2", "omnivoice", "f5", "neural", "tiny"])
    p_serve.add_argument("--model-config", default=None)
    p_serve.add_argument("--models-dir", default="assets/models")
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args()
    args.func(args)


def _cmd_voices(args: argparse.Namespace) -> None:
    print("Neural Voice Prompts (assets/voices/*.wav — or pass ANY .wav path to clone):")
    if args.voices_dir.exists():
        for p in sorted(args.voices_dir.glob("*.wav")):
            print(f"  - {p.stem:22s} | {p}")
    print("\nStudio Delivery Modes (--mode):")
    for name, m in VOICE_MODES.items():
        print(f"  - {name:16s} | speed={m.speed:.2f} temp={m.temp:.2f} steps={m.decode_steps} | {m.label_fa}")


def _cmd_g2p(args: argparse.Namespace) -> None:
    fe = HakimFrontend(args.models_dir)
    res = fe.phonemize(args.text)
    if res is None:
        print("No pronounceable tokens.")
        return
    print(f"Repr1 : {res.repr1}")
    print(f"IPA   : {' '.join(res.symbols)}")


def _cmd_speak(args: argparse.Namespace) -> None:
    if args.backend in {"hakim_v2", "omnivoice"}:
        from .omnivoice_engine import HakimOmniVoiceTTS

        engine = HakimOmniVoiceTTS(model_id=args.model_config, device=args.device)
        if args.script_file:
            res = engine.synthesize_script(
                args.script_file.read_text(encoding="utf-8"),
                default_voice=args.voice,
                default_mode=args.mode,
                default_accent=args.accent,
                mastering=not args.no_mastering,
            )
        elif args.text:
            res = engine.synthesize(
                args.text,
                voice=args.voice,
                instruct=args.instruct,
                mode=args.mode,
                accent=args.accent,
                speed=args.speed,
                mastering=not args.no_mastering,
            )
        else:
            raise SystemExit("Provide text or --script-file.")
        out = engine.save_wav(args.out, res.audio, res.sample_rate)
        speedup = 1.0 / max(res.rtf, 1e-6)
        print(f"Saved {out} ({res.audio_sec:.2f}s audio in {res.elapsed_sec:.2f}s, {speedup:.1f}x RT, hakim-v2-600m, accent={res.accent}, mode={res.mode}, device={engine.device})")
        return

    if args.backend == "chatterbox":
        from .chatterbox_engine import HakimChatterboxTTS

        engine = HakimChatterboxTTS(device=args.device)
        if args.script_file:
            res = engine.synthesize_script(
                args.script_file.read_text(encoding="utf-8"),
                default_voice=args.voice,
                default_mode=args.mode,
                default_accent=args.accent,
                mastering=not args.no_mastering,
            )
        elif args.text:
            res = engine.synthesize(
                args.text,
                voice=args.voice,
                mode=args.mode,
                accent=args.accent,
                temp=args.temp,
                speed=args.speed,
                mastering=not args.no_mastering,
            )
        else:
            raise SystemExit("Provide text or --script-file.")
        out = engine.save_wav(args.out, res.audio, res.sample_rate)
        speedup = 1.0 / max(res.rtf, 1e-6)
        print(f"Saved {out} ({res.audio_sec:.2f}s audio in {res.elapsed_sec:.2f}s, {speedup:.1f}x RT, chatterbox-536m, accent={res.accent}, mode={res.mode}, device={engine.device})")
        return

    if args.backend == "f5":
        from .f5_engine import HakimF5TTS

        engine = HakimF5TTS(device=args.device)
        if args.script_file:
            res = engine.synthesize_script(
                args.script_file.read_text(encoding="utf-8"),
                default_voice=args.voice,
                default_mode=args.mode,
                default_accent=args.accent,
                mastering=not args.no_mastering,
            )
        elif args.text:
            res = engine.synthesize(
                args.text,
                voice=args.voice,
                mode=args.mode,
                accent=args.accent,
                speed=args.speed,
                mastering=not args.no_mastering,
            )
        else:
            raise SystemExit("Provide text or --script-file.")
        out = engine.save_wav(args.out, res.audio, res.sample_rate)
        speedup = 1.0 / max(res.rtf, 1e-6)
        print(f"Saved {out} ({res.audio_sec:.2f}s audio in {res.elapsed_sec:.2f}s, {speedup:.1f}x RT, f5-335m, accent={res.accent}, mode={res.mode}, device={engine.device})")
        return

    if args.backend == "neural":
        from .neural_engine import HakimNeuralTTS

        engine = HakimNeuralTTS(
            model_config=args.model_config,
            g2p_models_dir=args.models_dir,
            device=args.device,
        )
        if args.script_file:
            res = engine.synthesize_script(
                args.script_file.read_text(encoding="utf-8"),
                default_voice=args.voice,
                default_mode=args.mode,
            )
        elif args.text:
            res = engine.synthesize(
                args.text,
                voice=args.voice,
                mode=args.mode,
                temp=args.temp,
                decode_steps=args.decode_steps,
                speed=args.speed,
                mastering=not args.no_mastering,
                best_of=args.best_of,
            )
        else:
            raise SystemExit("Provide text or --script-file.")
        out = engine.save_wav(args.out, res.audio, res.sample_rate)
        speedup = 1.0 / max(res.rtf, 1e-6)
        print(f"Saved {out} ({res.audio_sec:.2f}s audio in {res.elapsed_sec:.2f}s, {speedup:.1f}x RT, mode={res.mode}, device={engine.device})")
        return

    from .engine import HakimTTS

    engine = HakimTTS(args.models_dir)
    res = engine.synthesize(args.text or "", voice=args.voice, style=args.style)
    out = engine.save_wav(args.out, res.audio, res.sample_rate)
    print(f"Saved {out} ({res.audio_sec:.2f}s audio in {res.elapsed_sec:.2f}s)")


def _cmd_serve(args: argparse.Namespace) -> None:
    from .server import run_server

    run_server(
        host=args.host,
        port=args.port,
        models_dir=args.models_dir,
        backend=args.backend,
        model_config=args.model_config,
    )


if __name__ == "__main__":
    main()
