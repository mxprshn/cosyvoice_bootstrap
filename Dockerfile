FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf_cache

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    ffmpeg \
    libsndfile1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/cosyvoice_api

COPY app/requirements.txt /opt/cosyvoice_api/requirements.txt

RUN python3 -m pip install --upgrade pip setuptools wheel && \
    python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
      torch==2.5.1 torchaudio==2.5.1 && \
    python3 -m pip install -r /opt/cosyvoice_api/requirements.txt

RUN git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git /opt/CosyVoice

WORKDIR /opt/CosyVoice

RUN python3 -m pip install setuptools==80.9.0 && \
    python3 -m pip install openai-whisper==20231117 --no-build-isolation && \
    python3 -m pip install -r requirements.txt

WORKDIR /opt/cosyvoice_api

COPY app /opt/cosyvoice_api/app

EXPOSE 8000

CMD ["python3", "/opt/cosyvoice_api/app/server.py"]

