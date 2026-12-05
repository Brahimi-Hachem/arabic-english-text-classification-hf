"""Download the Arabic sentiment corpus from the Hugging Face Hub into data/raw/.

Dataset: asas-ai/Arabic_Sentiment_Twitter_Corpus (licence: CDLA-Sharing-1.0).
The files are pinned to a commit so the run is reproducible. No account or token is needed.
Raw data is git-ignored; only this script and the checksums in data/README.md are committed.

Usage:
    python data/download.py
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "asas-ai/Arabic_Sentiment_Twitter_Corpus"
REVISION = "36a4fddbeb19029993871bc286e89e0296f2e558"
FILES = [
    "README.md",
    "data/train-00000-of-00001-be509c50eead48d9.parquet",
    "data/test-00000-of-00001-3b8479288762201e.parquet",
]
RAW_DIR = Path(__file__).resolve().parent / "raw"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        cached = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=name,
                repo_type="dataset",
                revision=REVISION,
            )
        )
        target = RAW_DIR / Path(name).name
        shutil.copyfile(cached, target)
        print(f"{target.name}  sha256={sha256(target)}")


if __name__ == "__main__":
    main()
