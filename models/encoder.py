"""Frozen ONNX encoders. Only the small supervised heads use RECCON labels."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.special import softmax
from tokenizers import Tokenizer

# Hartmann's output order, with joy mapped to the RECCON happiness label.
LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]


@lru_cache(maxsize=2)
def open_encoder(name: str) -> tuple:
    """Use CPU inference and explicit thread limits on laptops and CI."""
    folder = Path("data") / name
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=1 if name == "affect" else 0)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(folder / "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def encode(texts: list[str], name: str) -> np.ndarray:
    """Mean-pool MiniLM or return the seven probabilities of DistilRoBERTa."""
    tokenizer, session = open_encoder(name)
    out = []
    # Dynamic quantization can depend on other batch members. Use one text at a time.
    size = 1 if name == "affect" else 32
    for start in range(0, len(texts), size):
        items = tokenizer.encode_batch(texts[start:start+size])
        ids = np.asarray([x.ids for x in items], dtype=np.int64)
        mask = np.asarray([x.attention_mask for x in items], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        states = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0]
        if name == "affect":
            out.append(softmax(states, axis=1))
        else:
            vectors = (states * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            out.append(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9))
    return np.vstack(out).astype(np.float32)


def embeddings(texts: list[str], cache: bool = False) -> dict:
    """Index frozen features by exact text. Never cache user-supplied demo text on disk."""
    unique = sorted(set(texts), key=lambda s: (len(s), s))
    blocks = []
    for name in ("encoder", "affect"):
        path = Path("data/processed") / (name + "-v1.npz")
        if cache and path.exists():
            with np.load(path, allow_pickle=False) as data:
                if data["texts"].tolist() == unique:
                    blocks.append(data["features"])
                    continue
        features = encode(unique, name)
        if cache:
            np.savez(path, texts=unique, features=features)
        blocks.append(features)
    return dict(zip(unique, np.hstack(blocks), strict=True))


def pair_text(source: str, target: str) -> str:
    """Pack a pair for self-attention and reserve room for both messages."""
    return source[:240] + " [SEP] " + target[:240]


def pair_vectors(rows: list, cache: bool = False) -> dict:
    """Encode distant candidate and reaction in one MiniLM pass per distinct pair."""
    from hashlib import sha256

    pairs = {pair_text(t, e.turns[-1][1]) for e in rows for _, t in e.turns[:-2]}
    if not pairs:
        return {}
    texts = sorted(pairs, key=lambda s: (len(s), s))
    digest = sha256("\0".join(texts).encode()).hexdigest()
    path = Path("data/processed/pairs-v1.npz")
    if cache and path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["digest"].item() == digest:
                return dict(zip(texts, saved["matrix"], strict=True))
    matrix = encode(texts, "encoder")
    if cache:
        np.savez(path, digest=digest, matrix=matrix)
    return dict(zip(texts, matrix, strict=True))
