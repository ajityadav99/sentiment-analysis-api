"""DistilBERT sentiment model running on ONNX Runtime (no PyTorch needed)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.assets import MODEL_DIR

MAX_TOKENS = 512
UNCERTAIN_BELOW = 0.90  # see "Knowing when to doubt it" in the README


@dataclass
class Sentiment:
    label: str
    confidence: float
    positive: float
    uncertain: bool
    truncated: bool


class SentimentModel:
    def __init__(self, folder: Path = MODEL_DIR, threads: int = 0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0 = let ONNX Runtime decide
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def predict(self, text: str) -> Sentiment:
        """Score one text.

        Texts run one at a time on purpose: this model's quantisation adapts to each
        batch, so in a shared batch a text's score would depend on its neighbours.
        """
        enc = self.tokenizer.encode(text)
        logits = self.session.run(None, {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64)})[0][0]
        e = np.exp(logits - logits.max())
        positive = float(e[1] / e.sum())
        confidence = max(positive, 1 - positive)
        return Sentiment("positive" if positive >= 0.5 else "negative", confidence, positive,
                         confidence < UNCERTAIN_BELOW, bool(enc.overflowing))
