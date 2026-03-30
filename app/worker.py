#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from bootstrap_model import ensure_model


PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def fail(message, **extra):
    payload = {"ok": False, "error": message}
    payload.update(extra)
    emit(payload)


def parse_args():
    parser = argparse.ArgumentParser(description="Persistent CosyVoice worker")
    parser.add_argument("--default-prompt-wav", default="")
    parser.add_argument("--default-prompt-text", default="")
    parser.add_argument("--default-speed", type=float, default=0.9)
    return parser.parse_args()


def main():
    args = parse_args()

    model_dir = ensure_model()
    sys.path.insert(0, "/opt/CosyVoice")
    sys.path.insert(0, "/opt/CosyVoice/third_party/Matcha-TTS")

    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel

    cosyvoice = AutoModel(model_dir=model_dir)
    emit(
        {
            "ok": True,
            "event": "ready",
            "model_dir": model_dir,
            "sample_rate": cosyvoice.sample_rate,
            "default_prompt_wav": args.default_prompt_wav,
            "default_speed": args.default_speed,
        }
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            fail("invalid_json", detail=str(exc))
            continue

        cmd = req.get("cmd")
        if cmd == "ping":
            emit({"ok": True, "cmd": "ping", "pong": True})
            continue
        if cmd == "quit":
            emit({"ok": True, "cmd": "quit"})
            break
        if cmd != "synthesize":
            fail("unknown_cmd", cmd=cmd)
            continue

        text = (req.get("text") or "").strip()
        if not text:
            fail("missing_text", cmd=cmd)
            continue

        output_path = req.get("output_path")
        if not output_path:
            fail("missing_output_path", cmd=cmd)
            continue

        prompt_wav = (req.get("prompt_wav") or args.default_prompt_wav or "").strip()
        prompt_text = (req.get("prompt_text") or args.default_prompt_text or "").strip()
        if not prompt_wav or not prompt_text:
            fail("missing_prompt", cmd=cmd)
            continue
        if "<|endofprompt|>" not in prompt_text:
            prompt_text = PROMPT_PREFIX + prompt_text

        speed = float(req.get("speed", args.default_speed))
        stream = bool(req.get("stream", False))

        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            parts = []
            for item in cosyvoice.inference_zero_shot(
                text,
                prompt_text,
                prompt_wav,
                stream=stream,
                speed=speed,
            ):
                parts.append(item["tts_speech"].detach().cpu())

            if not parts:
                fail("no_audio_returned", cmd=cmd, text=text)
                continue

            full = torch.cat(parts, dim=-1)
            torchaudio.save(output_path, full, cosyvoice.sample_rate)
            emit(
                {
                    "ok": True,
                    "cmd": "synthesize",
                    "output_path": output_path,
                    "seconds": round(full.shape[-1] / cosyvoice.sample_rate, 4),
                    "sample_rate": cosyvoice.sample_rate,
                    "speed": speed,
                    "text": text,
                }
            )
        except Exception as exc:
            fail("synthesis_failed", detail=str(exc), cmd=cmd, output_path=output_path)


if __name__ == "__main__":
    main()
