"""Zero-dependency Python client SDK for Hakim TTS & Multi-Speaker Dialogue API.

Can be copied or imported directly by Motion Studio, Remotion pipelines, or any automation script.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import urllib.request


class HakimClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8790"):
        self.base_url = base_url.rstrip("/")

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict:
        return self._request("/api/health")

    def voices(self) -> dict:
        return self._request("/api/voices")

    def speak(
        self,
        text: str,
        out_wav: str | Path,
        voice: str = "baritone_narrator",
        mode: str = "reels_viral",
        accent: str = "tehrani",
        best_of: int = 2,
        mastering: bool = True,
        speed: float | None = None,
    ) -> dict:
        payload = {
            "text": text,
            "voice": voice,
            "mode": mode,
            "accent": accent,
            "best_of": best_of,
            "mastering": mastering,
            "format": "json",
        }
        if speed is not None:
            payload["speed"] = speed
        res = self._request("/api/speak", payload)
        out = Path(out_wav)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(res["audio_base64"]))
        return {"path": str(out), "duration_sec": res["duration_sec"], "phonemes": res["phonemes"]}

    def dialogue(
        self,
        turns: list[dict],
        out_wav: str | Path,
        out_timings_json: str | Path | None = None,
        accent: str = "tehrani",
        best_of: int = 2,
        mastering: bool = True,
    ) -> dict:
        """Generate a multi-speaker Persian conversation WAV + frame-accurate per-turn timings."""
        res = self._request(
            "/api/dialogue",
            {"turns": turns, "accent": accent, "best_of": best_of, "mastering": mastering, "format": "json"},
        )
        out = Path(out_wav)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(res["audio_base64"]))
        if out_timings_json:
            tp = Path(out_timings_json)
            tp.parent.mkdir(parents=True, exist_ok=True)
            tp.write_text(json.dumps(res["timings"], ensure_ascii=False, indent=2), encoding="utf-8")
        return {"path": str(out), "duration_sec": res["duration_sec"], "timings": res["timings"]}
