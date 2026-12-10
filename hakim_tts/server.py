"""Local RTL Persian Reels & YouTube Shorts Web Studio for Hakim Neural TTS."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
from urllib.parse import quote

import soundfile as sf

from hakim_data.build_clean_v3 import denoise_and_trim_24k
from .accents import SUPPORTED_ACCENTS, apply_accent
from .neural_engine import SAMPLE_RATE, VOICE_MODES, level_chunk_loudness, natural_gap

STUDIO_HTML = """<!doctype html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>حکیم — استودیوی صوتی ریلز و شورتز فارسی</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --line:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: Vazirmatn, Tahoma, system-ui, sans-serif; background:var(--bg); color:var(--text); padding:22px; }
  .wrap { max-width:920px; margin:0 auto; display:grid; gap:16px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; }
  h1 { margin:0 0 6px; font-size:22px; }
  p.sub { margin:0; color:var(--muted); font-size:13.5px; }
  textarea { width:100%; min-height:130px; background:#0b0f14; color:var(--text); border:1px solid var(--line); border-radius:10px; padding:12px; font-size:16px; line-height:1.8; font-family:inherit; resize:vertical; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-top:14px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:6px; }
  select, input[type=range], input[type=text] { width:100%; background:#0b0f14; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:8px; font-family:inherit; }
  button { background:var(--accent); color:#041224; border:none; border-radius:10px; padding:11px 18px; font-weight:700; font-size:15px; cursor:pointer; font-family:inherit; }
  button.sec { background:#21262d; color:var(--text); border:1px solid var(--line); font-size:13px; padding:8px 14px; }
  button:disabled { opacity:.5; cursor:wait; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:14px; }
  .mono { direction:ltr; text-align:left; font-family:ui-monospace,Consolas,monospace; font-size:12px; color:#9ecbff; background:#0b0f14; padding:10px; border-radius:8px; overflow:auto; }
  audio { width:100%; margin-top:12px; }
  .chk { display:flex; align-items:center; gap:8px; font-size:13px; color:var(--text); margin-top:6px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>استودیوی صوتی ریلز و شورتز حکیم (Hakim Studio)</h1>
    <p class="sub">موتور عصبی اختصاصی فارسی امروزی با مسترینگ استودیویی (-14 LUFS) و کلون فوری هر صدا</p>
  </div>
  <div class="card">
    <label for="txt">متن فارسی امروزی (یا اسکریپت چندصدایی با [voice:baritone_narrator] [style:keoxer_youtube])</label>
    <textarea id="txt">سلام بچه‌ها! ببین راستش رو بخوای، این هوش مصنوعی قراره فارسی واقعی امروز رو طوری حرف بزنه که مستقیم بذاری روی ریلز و شورتز!</textarea>
    <div class="grid">
      <div>
        <label for="voice">صدای مرجع (Voice)</label>
        <select id="voice"></select>
      </div>
      <div>
        <label for="accent">لهجه فارسی (Accent)</label>
        <select id="accent">
          <option value="tehrani" selected>تهرانی امروزی (Tehrani)</option>
          <option value="isfahani">اصفهانی (Isfahani)</option>
          <option value="neutral">معیار محاوره‌ای (Neutral)</option>
        </select>
      </div>
      <div>
        <label for="mode">حالت اجرا و مسترینگ (Mode)</label>
        <select id="mode"></select>
      </div>
      <div>
        <label>کیفیت عصبی (Decode Steps): <span id="stVal">2</span></label>
        <input id="steps" type="range" min="1" max="4" step="1" value="2" />
      </div>
      <div>
        <label>سرعت اجرا (Speed): <span id="spVal">1.05</span>x</label>
        <input id="speed" type="range" min="0.85" max="1.25" step="0.02" value="1.05" />
      </div>
      <div>
        <label>حس‌وحال (Expressiveness): <span id="tpVal">0.32</span></label>
        <input id="temp" type="range" min="0.15" max="0.60" step="0.02" value="0.32" />
      </div>
      <div>
        <label>مکث بین جملات: <span id="psVal">0.15</span>s</label>
        <input id="pause" type="range" min="0.06" max="0.40" step="0.02" value="0.15" />
      </div>
    </div>
    <label class="chk"><input id="master" type="checkbox" checked /> مسترینگ استودیویی ریلز / یوتیوب (-14 LUFS + شفافیت وکال)</label>
    <label class="chk"><input id="director" type="checkbox" checked /> کارگردان هوشمند (Director Best-of-2 — انتخاب بهترین برداشت با لحن یکدست)</label>
    <div class="row">
      <button id="go">تولید صدای استودیویی</button>
      <a id="dl" style="display:none;color:var(--ok);font-size:13px;text-decoration:none" download="hakim_reels.wav">دانلود فایل WAV</a>
      <span id="meta" style="font-size:13px;color:var(--muted)"></span>
    </div>
    <audio id="player" controls></audio>
    <div style="margin-top:10px">
      <label>فونتیک فارسی (a / A / e / o / i / u)</label>
      <div id="phones" class="mono">—</div>
    </div>
  </div>
  <div class="card">
    <label>افزودن صدای جدید برای کلون فوری (هر فایل wav/mp3 — خودکار نویزگیری و به ۴.۴ ثانیه برش می‌خورد)</label>
    <div class="row" style="margin-top:8px">
      <input id="vname" type="text" placeholder="نام صدا (انگلیسی مثلاً my_keoxer)" style="max-width:240px" />
      <input id="vfile" type="file" accept="audio/*" />
      <button id="upBtn" class="sec">آپلود و نویزگیری صدا</button>
      <span id="upStatus" style="font-size:13px;color:var(--muted)"></span>
    </div>
  </div>
</div>
<script>
const VOICES = __VOICES_JSON__;
const MODES = __MODES_JSON__;
const vSel = document.getElementById("voice");
const mSel = document.getElementById("mode");
function fillVoices(list, pick) {
  vSel.innerHTML = "";
  for (const v of list) { const o = document.createElement("option"); o.value = v; o.textContent = v; vSel.appendChild(o); }
  if (pick && list.includes(pick)) vSel.value = pick;
  else if (list.includes("baritone_narrator")) vSel.value = "baritone_narrator";
}
fillVoices(VOICES);
for (const m of MODES) { const o = document.createElement("option"); o.value = m.name; o.textContent = m.label_fa; mSel.appendChild(o); }

const steps = document.getElementById("steps"), speed = document.getElementById("speed"), temp = document.getElementById("temp"), pause = document.getElementById("pause");
function syncLabels() {
  document.getElementById("stVal").textContent = steps.value;
  document.getElementById("spVal").textContent = Number(speed.value).toFixed(2);
  document.getElementById("tpVal").textContent = Number(temp.value).toFixed(2);
  document.getElementById("psVal").textContent = Number(pause.value).toFixed(2);
}
mSel.onchange = () => {
  const m = MODES.find(x => x.name === mSel.value);
  if (m) { steps.value = m.decode_steps; speed.value = m.speed; temp.value = m.temp; pause.value = m.pause_sec; syncLabels(); }
};
[steps, speed, temp, pause].forEach(el => el.oninput = syncLabels);
syncLabels();

document.getElementById("go").onclick = async () => {
  const btn = document.getElementById("go"), meta = document.getElementById("meta"), dl = document.getElementById("dl");
  btn.disabled = true; meta.textContent = "در حال تولید صدای استودیویی...";
  try {
    const resp = await fetch("/api/speak", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        text: document.getElementById("txt").value,
        voice: vSel.value,
        accent: document.getElementById("accent").value,
        mode: mSel.value,
        decode_steps: Number(steps.value),
        speed: Number(speed.value),
        temp: Number(temp.value),
        pause_sec: Number(pause.value),
        mastering: document.getElementById("master").checked,
        best_of: document.getElementById("director").checked ? 2 : 1,
      }),
    });
    if (!resp.ok) throw new Error(await resp.text());
    const phones = decodeURIComponent(resp.headers.get("X-Hakim-Phones") || "");
    const stats = resp.headers.get("X-Hakim-Stats") || "";
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const player = document.getElementById("player");
    player.src = url; player.play();
    dl.href = url; dl.style.display = "inline";
    document.getElementById("phones").textContent = phones || "—";
    meta.textContent = stats;
  } catch (e) { meta.textContent = "خطا: " + e.message; }
  finally { btn.disabled = false; }
};

document.getElementById("upBtn").onclick = async () => {
  const f = document.getElementById("vfile").files[0], st = document.getElementById("upStatus");
  const name = (document.getElementById("vname").value || "custom_voice").replace(/[^a-zA-Z0-9_-]/g, "_");
  if (!f) { st.textContent = "یک فایل صوتی انتخاب کن."; return; }
  st.textContent = "در حال نویزگیری و ذخیره...";
  const arr = new Uint8Array(await f.arrayBuffer());
  let bin = ""; for (let i = 0; i < arr.length; i++) bin += String.fromCharCode(arr[i]);
  const resp = await fetch("/api/upload_voice", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ name, audio_b64: btoa(bin) }),
  });
  const data = await resp.json();
  if (!resp.ok) { st.textContent = "خطا: " + (data.error || resp.statusText); return; }
  fillVoices(data.voices, data.saved);
  st.textContent = "صدای '" + data.saved + "' نویزگیری و اضافه شد!";
};
</script>
</body>
</html>
"""


def run_server(
    host: str = "127.0.0.1",
    port: int = 8790,
    models_dir: str | Path = "assets/models",
    backend: str = "chatterbox",
    model_config: str | Path | None = None,
) -> None:
    is_v2 = backend in {"hakim_v2", "omnivoice"}
    is_chatterbox = backend == "chatterbox"
    is_f5 = backend == "f5"
    if is_v2:
        from .omnivoice_engine import HakimOmniVoiceTTS

        engine = HakimOmniVoiceTTS(model_id=model_config)
    elif is_chatterbox:
        from .chatterbox_engine import HakimChatterboxTTS

        engine = HakimChatterboxTTS()
    elif is_f5:
        from .f5_engine import HakimF5TTS

        engine = HakimF5TTS()
    else:
        from .neural_engine import HakimNeuralTTS

        engine = HakimNeuralTTS(model_config=model_config, g2p_models_dir=models_dir)
    modes_payload = [
        {"name": m.name, "label_fa": m.label_fa, "temp": m.temp, "decode_steps": m.decode_steps, "speed": m.speed, "pause_sec": m.pause_sec}
        for m in VOICE_MODES.values()
    ]

    def build_html() -> bytes:
        voices = list(engine.available_voices().keys())
        return (
            STUDIO_HTML
            .replace("__VOICES_JSON__", json.dumps(voices, ensure_ascii=False))
            .replace("__MODES_JSON__", json.dumps(modes_payload, ensure_ascii=False))
            .encode("utf-8")
        )

    class Handler(BaseHTTPRequestHandler):
        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Expose-Headers", "X-Hakim-Phones, X-Hakim-Stats, X-Hakim-Timings")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.end_headers()

        def _send_json(self, payload: dict, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                html_bytes = build_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path == "/api/health":
                if is_v2:
                    total_p = sum(p.numel() for p in engine.model.parameters())
                    params_info = {
                        "backend": "hakim-v2-600m",
                        "total_neural": total_p,
                        "grand_total": total_p,
                    }
                    cfg_str = str(engine.model_id)
                elif is_chatterbox:
                    params_info = {
                        "backend": "chatterbox-536m",
                        "total_neural": 536_000_000,
                        "ezafe_albert": 45_000_000,
                        "grand_total": 581_000_000,
                    }
                    cfg_str = "Chatterbox-Persian-Expressive-V2.5"
                elif is_f5:
                    params_info = {
                        "backend": "f5-335m",
                        "total_neural": 335_000_000,
                        "g2p_byt5": 300_000_000,
                        "grand_total": 635_000_000,
                    }
                    cfg_str = "KiaBush/Persian-IPA-to-Speech-F5"
                else:
                    flow_p = sum(p.numel() for p in engine.model.flow_lm.parameters())
                    mimi_p = sum(p.numel() for p in engine.model.mimi.parameters())
                    params_info = {
                        "backend": "flowlm-109m",
                        "flow_lm": flow_p,
                        "mimi_codec": mimi_p,
                        "total_neural": flow_p + mimi_p,
                        "g2p_onnx": 8_260_000,
                        "grand_total": flow_p + mimi_p + 8_260_000,
                    }
                    cfg_str = str(engine.model_config)
                self._send_json({
                    "status": "ok",
                    "backend": backend,
                    "device": engine.device,
                    "model_config": cfg_str,
                    "params": params_info,
                    "voices_count": len(engine.available_voices()),
                    "accents": list(SUPPORTED_ACCENTS),
                    "modes": list(VOICE_MODES.keys()),
                })
                return
            if self.path == "/api/voices":
                catalog = engine.voice_catalog() if hasattr(engine, "voice_catalog") else []
                self._send_json({
                    "voices": list(engine.available_voices().keys()),
                    "catalog": catalog,
                    "accents": list(SUPPORTED_ACCENTS),
                    "modes": modes_payload,
                })
                return
            self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            if self.path == "/api/upload_voice":
                name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(body.get("name", "custom_voice"))).strip("_") or "custom_voice"
                raw = base64.b64decode(body.get("audio_b64", ""))
                cleaned = denoise_and_trim_24k(raw_bytes=raw)
                if cleaned is None:
                    self._send_json({"error": "Invalid or too-short audio clip"}, status=400)
                    return
                dst = engine.voices_dir / f"{name}.wav"
                sf.write(str(dst), cleaned[: int(4.4 * SAMPLE_RATE)], SAMPLE_RATE, subtype="PCM_16")
                engine.clear_voice_cache()
                self._send_json({"saved": name, "voices": list(engine.available_voices().keys())})
                return

            if self.path == "/api/dialogue":
                turns = body.get("turns", [])
                if not isinstance(turns, list) or not turns:
                    self._send_json({"error": "Provide a non-empty 'turns' array."}, status=400)
                    return
                import numpy as np

                best_of = int(body.get("best_of", 2))
                mastering = bool(body.get("mastering", True))
                turn_waves: list[np.ndarray] = []
                pauses: list[float] = []
                meta_turns: list[dict] = []

                for idx, t in enumerate(turns):
                    txt = str(t.get("text", "")).strip()
                    if not txt:
                        continue
                    spk = str(t.get("speaker") or t.get("voice") or "baritone_narrator")
                    mode = str(t.get("mode", "reels_viral"))
                    accent = str(t.get("accent", body.get("accent", "tehrani")))
                    pause_after = float(t.get("pause_after", 0.25))
                    if is_v2 or is_chatterbox or is_f5:
                        res = engine.synthesize(
                            txt,
                            voice=spk,
                            mode=mode,
                            accent=accent,
                            speed=t.get("speed"),
                            mastering=mastering,
                        )
                    else:
                        res = engine.synthesize(
                            apply_accent(txt, accent=accent),
                            voice=spk,
                            mode=mode,
                            temp=t.get("temp"),
                            decode_steps=t.get("decode_steps"),
                            speed=t.get("speed"),
                            mastering=mastering,
                            best_of=best_of,
                        )
                    turn_waves.append(res.audio)
                    pauses.append(pause_after)
                    meta_turns.append({"index": idx, "speaker": spk, "mode": mode, "accent": accent, "text": txt})

                if not turn_waves:
                    self._send_json({"error": "No valid turns to synthesize."}, status=400)
                    return

                turn_waves = level_chunk_loudness(turn_waves)
                parts: list[np.ndarray] = []
                timings: list[dict] = []
                cursor = 0.0
                for i, (w, meta) in enumerate(zip(turn_waves, meta_turns)):
                    dur = len(w) / SAMPLE_RATE
                    timings.append({
                        **meta,
                        "start_sec": round(cursor, 3),
                        "end_sec": round(cursor + dur, 3),
                        "duration_sec": round(dur, 3),
                    })
                    parts.append(w)
                    cursor += dur
                    if i < len(turn_waves) - 1:
                        gap = natural_gap(pauses[i], SAMPLE_RATE)
                        if gap.size:
                            parts.append(gap)
                            cursor += len(gap) / SAMPLE_RATE

                full = np.concatenate(parts)
                buf = io.BytesIO()
                sf.write(buf, full, SAMPLE_RATE, format="WAV", subtype="PCM_16")
                wav_bytes = buf.getvalue()

                if body.get("format") == "json":
                    self._send_json({
                        "sample_rate": SAMPLE_RATE,
                        "duration_sec": round(len(full) / SAMPLE_RATE, 3),
                        "timings": timings,
                        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                    })
                    return

                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("X-Hakim-Timings", quote(json.dumps(timings, ensure_ascii=False)))
                self.end_headers()
                self.wfile.write(wav_bytes)
                return

            if self.path != "/api/speak":
                self.send_error(404)
                return

            text = str(body.get("text", "")).strip()
            voice = str(body.get("voice", "baritone_narrator"))
            mode = str(body.get("mode", "reels_viral"))
            accent = str(body.get("accent", "tehrani"))
            if is_v2 or is_chatterbox or is_f5:
                if "[voice:" in text:
                    res = engine.synthesize_script(
                        text,
                        default_voice=voice,
                        default_mode=mode,
                        default_accent=accent,
                        mastering=bool(body.get("mastering", True)),
                    )
                else:
                    res = engine.synthesize(
                        text,
                        voice=voice,
                        mode=mode,
                        accent=accent,
                        speed=body.get("speed"),
                        pause_sec=body.get("pause_sec"),
                        mastering=bool(body.get("mastering", True)),
                    )
            elif "[voice:" in text:
                res = engine.synthesize_script(text, default_voice=voice, default_mode=mode)
            else:
                res = engine.synthesize(
                    apply_accent(text, accent=accent),
                    voice=voice,
                    mode=mode,
                    temp=body.get("temp"),
                    decode_steps=body.get("decode_steps"),
                    speed=body.get("speed"),
                    pause_sec=body.get("pause_sec"),
                    mastering=bool(body.get("mastering", True)),
                    best_of=int(body.get("best_of", 2)),
                )

            buf = io.BytesIO()
            sf.write(buf, res.audio, res.sample_rate, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()
            if body.get("format") == "json":
                self._send_json({
                    "sample_rate": res.sample_rate,
                    "duration_sec": round(res.audio_sec, 3),
                    "mode": res.mode,
                    "phonemes": res.phoneme_lines,
                    "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                })
                return

            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("X-Hakim-Phones", quote(" | ".join(res.phoneme_lines)))
            self.send_header("X-Hakim-Stats", f"{res.audio_sec:.2f}s audio in {res.elapsed_sec:.2f}s ({1/max(res.rtf,1e-6):.1f}x RT | {res.mode})")
            self.end_headers()
            self.wfile.write(wav_bytes)

        def log_message(self, fmt: str, *args: object) -> None:
            print(f"[hakim-studio] {fmt % args}")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Hakim Reels Studio running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down Hakim Studio.")
