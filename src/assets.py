"""Download the pretrained model and evaluation data, each pinned to a SHA-256 checksum.

Run:  python -m src.assets           model only (what the API needs)
      python -m src.assets --data    model and evaluation data

MODEL_DIR and SENTIMENT_DATA_DIR override where the files are stored.
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
DATA_DIR = Path(os.getenv("SENTIMENT_DATA_DIR", ROOT / "data" / "raw"))
_HF = ("https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/"
       "resolve/0b6928efcb76139cae2c6881d49cda67fe119f42")
MODEL_FILES = {
    "model_quantized.onnx": (f"{_HF}/onnx/model_quantized.onnx",
                             "79b45c7fd8c2673aa53615aba07caeb2de798f63a95a2393a365982429c94f7f"),
    "tokenizer.json": (f"{_HF}/tokenizer.json",
                       "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
}
DATA_FILES = {
    "SST-2.zip": ("https://dl.fbaipublicfiles.com/glue/data/SST-2.zip",
                  "d67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa"),
    "sentiment_sentences.zip": ("https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip",
                                "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"),
}


def fetch(files: dict[str, tuple[str, str]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in files.items():
        path = folder / name
        if path.exists():
            continue
        print(f"Downloading {name}")
        part = folder / f"{name}.part"
        urllib.request.urlretrieve(url, part)
        actual = hashlib.sha256(part.read_bytes()).hexdigest()
        if actual != expected:
            part.unlink()
            raise RuntimeError(f"Checksum mismatch for {name} ({actual}); file removed.")
        part.replace(path)


if __name__ == "__main__":
    fetch(MODEL_FILES, MODEL_DIR)
    if "--data" in sys.argv:
        fetch(DATA_FILES, DATA_DIR)
