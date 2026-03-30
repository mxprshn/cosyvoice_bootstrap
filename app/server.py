#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bootstrap_model import ensure_model


APP_TITLE = "CosyVoice Inference API"
APP_VERSION = "0.1.0"
DEFAULT_DATA_DIR = Path(os.environ.get("COSYVOICE_API_DATA_DIR", "/data"))
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_WORKER_PYTHON = "python3"
DEFAULT_WORKER_SCRIPT = "/opt/cosyvoice_api/app/worker.py"
PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HealthResponse(BaseModel):
    ok: bool = True
    model: str
    sample_rate: int
    device: str
    worker_count: int = 1


class Voice(BaseModel):
    voice_id: str
    name: str | None = None
    prompt_text: str
    sample_rate: int
    duration_s: float | None = None
    audio_url: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: str


class SpeechRequest(BaseModel):
    voice_id: str
    text: str
    speed: float = 0.9
    format: str = "wav"
    request_id: str | None = None


class SpeechResponse(BaseModel):
    voice_id: str
    text: str
    speed: float
    sample_rate: int
    duration_s: float
    format: str
    audio_url: str
    cache_hit: bool = False


class BatchSpeechItem(BaseModel):
    item_id: str
    text: str


class BatchSpeechRequest(BaseModel):
    voice_id: str
    items: list[BatchSpeechItem]
    speed: float = 0.9
    format: str = "wav"
    request_id: str | None = None


class BatchSpeechResult(BaseModel):
    item_id: str
    text: str
    audio_url: str
    duration_s: float
    sample_rate: int
    cache_hit: bool = False


class BatchSpeechResponse(BaseModel):
    voice_id: str
    speed: float
    format: str
    items: list[BatchSpeechResult]


class WorkerSession:
    def __init__(self, worker_python: str, worker_script: str):
        self.worker_python = worker_python
        self.worker_script = worker_script
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()
        self.ready_payload: dict[str, Any] | None = None

    def _read_json_line(self) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError("CosyVoice worker exited unexpectedly.")
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue

    def start(self) -> None:
        if self.proc is not None:
            return
        self.proc = subprocess.Popen(
            [self.worker_python, self.worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.ready_payload = self._read_json_line()
        if not self.ready_payload.get("ok") or self.ready_payload.get("event") != "ready":
            raise RuntimeError(f"Worker did not become ready: {self.ready_payload}")

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None:
            raise RuntimeError("Worker is not running.")
        assert self.proc.stdin is not None
        with self.lock:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            return self._read_json_line()

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            self.send({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self.proc = None


class Storage:
    def __init__(self, root: Path):
        self.root = root
        self.voices_dir = root / "voices"
        self.speech_dir = root / "speech"
        self.batch_dir = root / "batch"
        for d in [self.root, self.voices_dir, self.speech_dir, self.batch_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def voice_dir(self, voice_id: str) -> Path:
        return self.voices_dir / voice_id

    def voice_meta_path(self, voice_id: str) -> Path:
        return self.voice_dir(voice_id) / "meta.json"

    def save_voice(
        self,
        *,
        voice_id: str,
        prompt_text: str,
        audio_bytes: bytes,
        audio_name: str,
        name: str | None,
        metadata: dict[str, Any] | None,
    ) -> Voice:
        voice_dir = self.voice_dir(voice_id)
        voice_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(audio_name).suffix or ".wav"
        audio_path = voice_dir / f"prompt{ext}"
        audio_path.write_bytes(audio_bytes)
        voice = Voice(
            voice_id=voice_id,
            name=name,
            prompt_text=prompt_text,
            sample_rate=DEFAULT_SAMPLE_RATE,
            audio_url=f"/files/voices/{voice_id}/{audio_path.name}",
            metadata=metadata,
            created_at=utc_now_iso(),
        )
        self.voice_meta_path(voice_id).write_text(
            json.dumps(voice.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return voice

    def load_voice(self, voice_id: str) -> Voice:
        path = self.voice_meta_path(voice_id)
        if not path.exists():
            raise FileNotFoundError(voice_id)
        return Voice.model_validate_json(path.read_text(encoding="utf-8"))

    def list_voices(self) -> list[Voice]:
        return [
            Voice.model_validate_json(meta.read_text(encoding="utf-8"))
            for meta in sorted(self.voices_dir.glob("*/meta.json"))
        ]

    def delete_voice(self, voice_id: str) -> None:
        voice_dir = self.voice_dir(voice_id)
        if not voice_dir.exists():
            raise FileNotFoundError(voice_id)
        shutil.rmtree(voice_dir)


ensure_model()
app = FastAPI(title=APP_TITLE, version=APP_VERSION)
storage = Storage(DEFAULT_DATA_DIR)
worker = WorkerSession(DEFAULT_WORKER_PYTHON, DEFAULT_WORKER_SCRIPT)
auth_token = os.environ.get("COSYVOICE_API_TOKEN")
device_name = os.environ.get("COSYVOICE_DEVICE_NAME", "GPU")


def require_auth(authorization: str | None = Header(default=None)) -> None:
    if not auth_token:
        return
    expected = f"Bearer {auth_token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail={"code": "unauthorized", "message": "Invalid bearer token"})


@app.on_event("startup")
def on_startup() -> None:
    worker.start()


@app.on_event("shutdown")
def on_shutdown() -> None:
    worker.close()


app.mount("/files", StaticFiles(directory=storage.root), name="files")


@app.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    ready = worker.ready_payload or {}
    model_dir = str(ready.get("model_dir", os.environ.get("COSYVOICE_MODEL_DIR", "Fun-CosyVoice3-0.5B")))
    return HealthResponse(
        model=Path(model_dir).name,
        sample_rate=int(ready.get("sample_rate", DEFAULT_SAMPLE_RATE)),
        device=device_name,
    )


@app.get("/v1/voices", dependencies=[Depends(require_auth)])
def list_voices() -> dict[str, list[Voice]]:
    return {"voices": storage.list_voices()}


@app.post("/v1/voices", response_model=Voice, status_code=201, dependencies=[Depends(require_auth)])
async def create_voice(
    audio: UploadFile = File(...),
    prompt_text: str = Form(...),
    name: str | None = Form(default=None),
    metadata: str | None = Form(default=None),
) -> Voice:
    try:
        metadata_obj = json.loads(metadata) if metadata else None
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_metadata_json", "message": str(exc)})
    voice_id = f"voice_{uuid.uuid4().hex[:12]}"
    return storage.save_voice(
        voice_id=voice_id,
        prompt_text=prompt_text,
        audio_bytes=await audio.read(),
        audio_name=audio.filename or "prompt.wav",
        name=name,
        metadata=metadata_obj,
    )


@app.get("/v1/voices/{voice_id}", response_model=Voice, dependencies=[Depends(require_auth)])
def get_voice(voice_id: str) -> Voice:
    try:
        return storage.load_voice(voice_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail={"code": "voice_not_found", "message": f"Voice {voice_id} not found"})


@app.delete("/v1/voices/{voice_id}", status_code=204, dependencies=[Depends(require_auth)])
def delete_voice(voice_id: str) -> Response:
    try:
        storage.delete_voice(voice_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail={"code": "voice_not_found", "message": f"Voice {voice_id} not found"})
    return Response(status_code=204)


def _synthesize_to_path(*, voice: Voice, text: str, out_path: Path, speed: float) -> SpeechResponse:
    prompt_candidates = sorted(storage.voice_dir(voice.voice_id).glob("prompt.*"))
    if not prompt_candidates:
        raise HTTPException(status_code=500, detail={"code": "voice_audio_missing", "message": f"Prompt audio missing for {voice.voice_id}"})
    prompt_text = voice.prompt_text.strip()
    if "<|endofprompt|>" not in prompt_text:
        prompt_text = PROMPT_PREFIX + prompt_text
    result = worker.send(
        {
            "cmd": "synthesize",
            "text": text,
            "output_path": str(out_path),
            "speed": speed,
            "prompt_wav": str(prompt_candidates[0]),
            "prompt_text": prompt_text,
        }
    )
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail={"code": "synthesis_failed", "message": str(result)})
    audio_url = "/files/" + str(out_path.relative_to(storage.root)).replace(os.sep, "/")
    return SpeechResponse(
        voice_id=voice.voice_id,
        text=text,
        speed=speed,
        sample_rate=int(result["sample_rate"]),
        duration_s=float(result["seconds"]),
        format="wav",
        audio_url=audio_url,
        cache_hit=False,
    )


@app.post("/v1/speech", response_model=SpeechResponse, dependencies=[Depends(require_auth)])
def synthesize_speech(req: SpeechRequest) -> SpeechResponse:
    try:
        voice = storage.load_voice(req.voice_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail={"code": "voice_not_found", "message": f"Voice {req.voice_id} not found"})
    speech_id = req.request_id or f"sp_{uuid.uuid4().hex[:12]}"
    return _synthesize_to_path(
        voice=voice,
        text=req.text,
        out_path=storage.speech_dir / f"{speech_id}.wav",
        speed=req.speed,
    )


@app.post("/v1/speech/batch", response_model=BatchSpeechResponse, dependencies=[Depends(require_auth)])
def synthesize_speech_batch(req: BatchSpeechRequest) -> BatchSpeechResponse:
    try:
        voice = storage.load_voice(req.voice_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail={"code": "voice_not_found", "message": f"Voice {req.voice_id} not found"})

    request_id = req.request_id or f"batch_{uuid.uuid4().hex[:12]}"
    batch_dir = storage.batch_dir / request_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    items: list[BatchSpeechResult] = []
    for item in req.items:
        speech = _synthesize_to_path(
            voice=voice,
            text=item.text,
            out_path=batch_dir / f"{item.item_id}.wav",
            speed=req.speed,
        )
        items.append(
            BatchSpeechResult(
                item_id=item.item_id,
                text=item.text,
                audio_url=speech.audio_url,
                duration_s=speech.duration_s,
                sample_rate=speech.sample_rate,
                cache_hit=False,
            )
        )
    return BatchSpeechResponse(voice_id=req.voice_id, speed=req.speed, format=req.format, items=items)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
