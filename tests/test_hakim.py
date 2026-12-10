from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

from hakim_tts.engine import HakimTTS
from hakim_tts.frontend import HakimFrontend, int_to_persian_words, normalize_text, parse_script_lines

MODELS_DIR = Path("assets/models")


def test_normalize_and_numbers():
    assert int_to_persian_words(0) == "صفر"
    assert int_to_persian_words(24) == "بیست و چهار"
    assert int_to_persian_words(1405) == "هزار و چهارصد و پنج"
    norm = normalize_text("گُلِ سُرخ ۱۲۳ و كِتاب")
    assert "صد و بیست و سه" in norm
    assert "\u064f" in norm  # damma (o) preserved
    assert "\u0650" in norm  # kasra (e) preserved
    assert "کتاب" in norm.replace("\u0650", "")


def test_modern_persian_g2p_colloquial_and_vowels():
    fe = HakimFrontend(MODELS_DIR)
    colloq = fe.phonemize("راستش نمی‌دونم این مدل AI چیه، ولی خیلی خفنه!")
    assert colloq is not None
    assert "nemidunam" in colloq.repr1
    assert "xafane" in colloq.repr1
    assert "Ciye" in colloq.repr1
    assert len(colloq.ids) == len(colloq.stress) == len(colloq.symbols)

    gol = fe.phonemize("گُل")
    gel = fe.phonemize("گِل")
    assert gol is not None and gel is not None
    assert "o" in gol.symbols
    assert "e" in gel.symbols


def test_script_parser():
    script = """
    [voice:villain_deep] [style:dramatic]
    واقعاً فکر کردی این بازی تموم شده؟
    [voice:soft_female] [style:soft]
    آروم باش، هنوز فرصت هست.
    """
    parsed = parse_script_lines(script)
    assert len(parsed) == 2
    assert parsed[0][:2] == ("villain_deep", "dramatic")
    assert parsed[1][:2] == ("soft_female", "soft")


def test_end_to_end_synthesis_character_voices(tmp_path: Path):
    engine = HakimTTS(MODELS_DIR)
    samples = [
        ("mana_natural", "conversational", "سلام! ببین راستش رو بخوای، این صدا خیلی طبیعی و خودمونی شده."),
        ("villain_deep", "dramatic", "واقعاً فکر کردی... این بازی همین‌جا تموم میشه؟"),
        ("soft_female", "soft", "نگران نباش، همه‌چی آروم آروم درست میشه."),
        ("deep_female", "neutral", "گوش کن، این دفعه قوانین بازی رو من تعیین می‌کنم."),
    ]
    for voice, style, text in samples:
        res = engine.synthesize(text, voice=voice, style=style)
        assert res.sample_rate == 24000
        assert res.audio_sec > 0.8
        rms = float(np.sqrt(np.mean(res.audio ** 2)))
        assert rms > 0.01
        out_wav = tmp_path / f"{voice}.wav"
        engine.save_wav(out_wav, res.audio, res.sample_rate)
        data, sr = sf.read(str(out_wav))
        assert sr == 24000 and len(data) == len(res.audio)


def test_skill_corpus_extractor(tmp_path: Path):
    sample_txt = tmp_path / "chat.txt"
    sample_txt.write_text(
        "ببین راستش نمی‌دونم چرا اینجوری شد.\n"
        "اگه می‌خوای اوکیه، الان دارم میام خونه.\n"
        "دمت گرم خدایی خیلی خفنه این مدل جدید!\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "corpus.json"
    proc = subprocess.run(
        [
            sys.executable,
            "skills/hakim-farsi/scripts/extract_style_corpus.py",
            "--input", str(sample_txt),
            "--output", str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total_tokens"] > 10
    markers = dict(data["colloquial_markers"])
    assert markers.get("نمی‌دونم", 0) >= 1
    assert markers.get("خفنه", 0) >= 1


def test_neural_flowlm_synthesis(tmp_path: Path):
    cfg = Path("assets/models/pocket_farsi_v2/model_local.yaml")
    if not cfg.exists():
        return
    from hakim_tts.neural_engine import HakimNeuralTTS

    engine = HakimNeuralTTS(model_config=cfg, g2p_models_dir=MODELS_DIR)
    res = engine.synthesize("سلام! حالت چطوره؟ این صدا کاملاً طبیعی شده.", voice="persian_natural_1")
    assert res.sample_rate == 24000
    assert res.audio_sec > 1.0
    rms = float(np.sqrt(np.mean(res.audio ** 2)))
    assert rms > 0.01
    out_wav = tmp_path / "neural.wav"
    engine.save_wav(out_wav, res.audio, res.sample_rate)
    assert out_wav.exists()


def test_accents_tehrani_and_isfahani():
    from hakim_tts.accents import apply_accent

    t = apply_accent("اگر می‌خواهم به خانه و تهران بروم دیگر نمی‌دانم.", accent="tehrani")
    assert "اگه" in t and "می‌خوام" in t and "خونه" in t and "تهرون" in t and "نمی‌دونم" in t

    isf = apply_accent("بهش بگو حالش چیه و گوشیش کجاست.", accent="isfahani")
    assert "بِهِس" in isf and "حالِس" in isf and "چِس" in isf and "گوشیس" in isf and "کُجاس" in isf
