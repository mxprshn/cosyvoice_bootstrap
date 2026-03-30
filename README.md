# CosyVoice Inference Service

Self-contained dockerized `CosyVoice 3` server.

Goals:
- bring up a reusable REST API for `CosyVoice 3` with one command
- keep model loading inside a persistent worker process
- expose a clean interface for voice registration and speech synthesis

## Contents

- `Dockerfile` - image with `CosyVoice`, `FastAPI`, and `uvicorn`
- `docker-compose.yml` - local GPU deployment
- `app/server.py` - REST API
- `app/worker.py` - persistent worker that keeps the model loaded
- `app/requirements.txt` - python dependencies
- `app/bootstrap_model.py` - model bootstrap/download on first start

## Quick Start

```bash
cd cosyvoice_docker
docker compose up --build
```

The API will be available at:

```text
http://localhost:8000
```

Health check:

```bash
curl http://localhost:8000/health
```

OpenAPI:

```text
http://localhost:8000/docs
```

## Model Bootstrap

On first start the container downloads:
- the `CosyVoice` repository
- the `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` model

They are stored in mounted directories:
- `./data`
- `./hf_cache`
- `./models`

Repeated restarts should reuse the cached artifacts.

## Environment

Main settings can be overridden via environment variables:

- `COSYVOICE_API_TOKEN`
- `COSYVOICE_DEVICE_NAME`
- `COSYVOICE_MODEL_ID`
- `COSYVOICE_MODEL_DIR`
- `HF_HOME`

Example with bearer token:

```bash
export COSYVOICE_API_TOKEN=your-token
docker compose up --build
```

## API surface

- `GET /health`
- `GET /v1/voices`
- `POST /v1/voices`
- `GET /v1/voices/{voice_id}`
- `DELETE /v1/voices/{voice_id}`
- `POST /v1/speech`
- `POST /v1/speech/batch`

The API intentionally focuses on:
- voice registration
- single speech synthesis
- batch speech synthesis

It does not include pause markup, timeline assembly, music mixing, or post-processing.

## Notes

- This is a first-pass docker bundle. The Python sources were syntax-checked, but the image was not built in this environment.
- Depending on the target GPU server, you may need to adjust the pinned `torch` / CUDA combination.
- `docker-compose.yml` assumes modern Docker Compose with `gpus: all` support.
