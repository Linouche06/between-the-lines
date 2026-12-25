"""Fetch immutable public ONNX assets and the paper's separate Fold 1 evaluation file."""
from hashlib import sha256
from pathlib import Path

from download import REVISION, fetch

MINI = ("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/"
        "resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/")
AFFECT = ("https://huggingface.co/onnx-community/emotion-english-distilroberta-base-ONNX/"
          "resolve/f4407dc20b99ae081ab2e4f089595e70c1609f59/")
FOLD = (f"https://raw.githubusercontent.com/declare-lab/RECCON/{REVISION}/data/"
        "subtask2/fold1/dailydialog_classification_test_with_context.csv")
FILES = [
    ("encoder/tokenizer.json", MINI + "tokenizer.json",
     "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    ("encoder/model.onnx", MINI + "onnx/model.onnx",
     "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    ("affect/tokenizer.json", AFFECT + "tokenizer.json",
     "4638eb0eae8b1e4dfd58155f9b2a798253ef06da7776a76d295e5c033f429f5a"),
    ("affect/model.onnx", AFFECT + "onnx/model_quantized.onnx",
     "bb7779bc1a2c8019e52446219c00ac183432298578bb240ac241653559be16a4"),
    ("raw/fold1.csv", FOLD,
     "1b06335a771ce7eb5278515dad9341057d7f3b9da0866fc04784c03334b6362b")
]


def download() -> None:
    """Only persist files after their checksum matches the pinned manifest."""
    for filename, url, expected in FILES:
        path = Path("data") / filename
        if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
            continue
        path.parent.mkdir(exist_ok=True, parents=True)
        data = fetch(url)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected file contents for {path}")
        path.write_bytes(data)


if __name__ == "__main__":
    download()
