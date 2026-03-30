#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def ensure_model() -> str:
    model_id = os.environ.get("COSYVOICE_MODEL_ID", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512")
    model_dir = Path(os.environ.get("COSYVOICE_MODEL_DIR", "/models/Fun-CosyVoice3-0.5B"))
    model_dir.mkdir(parents=True, exist_ok=True)

    cosy_yaml = model_dir / "cosyvoice3.yaml"
    if cosy_yaml.exists():
        return str(model_dir)

    snapshot_download(
        repo_id=model_id,
        local_dir=str(model_dir),
        local_dir_use_symlinks=False,
    )
    return str(model_dir)


if __name__ == "__main__":
    print(ensure_model())

