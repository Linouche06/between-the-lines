"""Fetch just the three RECCON-DD annotation files from a fixed revision."""
from hashlib import sha256
from http.client import IncompleteRead
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen

REVISION = "579ea8a726f6705f7a3a02f7535b8f5595ec35aa"
BASE = f"https://raw.githubusercontent.com/declare-lab/RECCON/{REVISION}/data/original_annotation"
CHECKSUMS = {
    "train": "b05bdc8363a57ecb6f8e7ab5f9e0eba227f0fe24cb9eb70d9e78f96e4a45457a",
    "valid": "e2fdbec102c2463ee86ccc2088d50fdcfe2eba5c6129bf6071476908bf453b1e",
    "test": "0356f0bd2eb8097ff983ff23d9cab5dced525406f3e633d4b24f925f4507c800",
}


def fetch(url: str) -> bytes:
    """Retry temporary network failures with a short increasing delay."""
    for delay in (1, 2, 4, 8, 0):
        try:
            with urlopen(url, timeout=180) as response:
                return response.read()
        except (URLError, TimeoutError, IncompleteRead, ConnectionError):
            if not delay:
                raise
            sleep(delay)


def download() -> None:
    """Reuse verified files and reject incomplete or changed downloads."""
    folder = Path("data/raw")
    folder.mkdir(parents=True, exist_ok=True)
    for split, expected in CHECKSUMS.items():
        path = folder / f"dailydialog_{split}.json"
        if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
            continue
        data = fetch(f"{BASE}/{path.name}")
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected file contents for {path}")
        path.write_bytes(data)


if __name__ == "__main__":
    download()
