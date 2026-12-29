"""The two small models: one embeds text, one says whether a sentence backs or denies a claim."""

from functools import lru_cache

import numpy as np
import onnxruntime as ort
from fastembed import TextEmbedding
from tokenizers import Tokenizer

from claimcheck.corpus import ROOT

NLI_DIR = ROOT / "data" / "nli"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def embedder() -> TextEmbedding:
    return TextEmbedding(EMBEDDER, cache_dir=str(ROOT / "data" / "embedder"))


@lru_cache(maxsize=1)
def nli_session() -> tuple[Tokenizer, ort.InferenceSession]:
    tokenizer = Tokenizer.from_file(str(NLI_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(256)
    tokenizer.enable_padding()
    session = ort.InferenceSession(str(NLI_DIR / "model_quantized.onnx"), providers=["CPUExecutionProvider"])
    return tokenizer, session


def nli(pairs: list[tuple[str, str]]) -> np.ndarray:
    """For each (sentence, claim): the chance it contradicts, entails or says nothing."""
    tokenizer, session = nli_session()
    out = []
    for start in range(0, len(pairs), 16):
        batch = tokenizer.encode_batch(pairs[start : start + 16])
        feeds = {
            "input_ids": np.array([e.ids for e in batch]),
            "attention_mask": np.array([e.attention_mask for e in batch]),
        }
        logits = session.run(None, feeds)[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        out.append(exp / exp.sum(axis=1, keepdims=True))
    return np.concatenate(out)
