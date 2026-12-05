"""Loading, cleaning, de-duplicating and splitting the Arabic sentiment corpus."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TRAIN_FILE = "train-00000-of-00001-be509c50eead48d9.parquet"
TEST_FILE = "test-00000-of-00001-3b8479288762201e.parquet"
LABEL_ORDER = ["neg", "pos"]  # label 0 = negative, 1 = positive
SPLIT_SEED = 42

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_SIGN_RE = re.compile(r"#(?=\w)")
_DIACRITICS_RE = re.compile(r"[ً-ْٰـ]")  # harakat, superscript alef, tatweel
_ELONGATION_RE = re.compile(r"(.)\1{2,}")  # 3+ repeated characters -> 2
_SPACE_RE = re.compile(r"\s+")
_TOKEN_STRIP = ".,!?;:،؛؟\"'()[]{}«»…-"

# Hand-written function words and spellings. Approximate: they flag likely dialect text,
# they do not identify a dialect with certainty, and no native speaker has validated the list.
DIALECT_MARKERS: dict[str, frozenset[str]] = {
    "maghrebi": frozenset(
        ["بزاف", "راني", "راهي", "واش", "كيفاش", "غادي", "ماشي", "درت", "هاذي", "هادي", "تاع"]
    ),
    "egyptian": frozenset(["مش", "عشان", "ازاي", "دلوقتي", "كده", "إزاي"]),
    "gulf": frozenset(["شلون", "ليش", "هالحين", "وايد", "يبغى", "شنو"]),
    "levantine": frozenset(["هيك", "هلق", "كتير"]),
}


def clean_text(text: str) -> str:
    """Remove URLs and @mentions, drop diacritics and tatweel, shorten long elongations.

    The same cleaning is used for the TF-IDF baseline and the transformer, so the
    comparison is fair. Letters such as alef variants are kept as written.
    """
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_SIGN_RE.sub("", text)
    text = _DIACRITICS_RE.sub("", text)
    text = _ELONGATION_RE.sub(r"\1\1", text)
    return _SPACE_RE.sub(" ", text).strip()


def dialect_markers_found(text: str) -> list[str]:
    """Return the dialect groups whose marker words appear in the (cleaned) text."""
    tokens = {tok.strip(_TOKEN_STRIP) for tok in clean_text(text).split()}
    return [group for group, words in DIALECT_MARKERS.items() if tokens & words]


def load_raw() -> pd.DataFrame:
    """Load the original train and test files as one frame with columns text, label."""
    frames = []
    for name in (TRAIN_FILE, TEST_FILE):
        path = RAW_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run `python data/download.py` first.")
        frames.append(pd.read_parquet(path).rename(columns={"tweet": "text"}))
    return pd.concat(frames, ignore_index=True)


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean, drop empty rows, and remove duplicated texts.

    Identical texts (after cleaning) occur many times in this corpus, and the original
    train and test files share texts. Texts that appear with one label only are kept once.
    Texts with conflicting labels are dropped completely. Returns the frame and a count log.
    """
    log = {"raw_rows": len(raw)}
    df = raw.assign(text=raw["text"].astype(str).map(clean_text))
    df = df[df["text"].str.len() > 0]
    log["after_empty_drop"] = len(df)
    label_counts = df.groupby("text")["label"].nunique()
    conflicting = label_counts[label_counts > 1].index
    log["texts_with_conflicting_labels"] = int(len(conflicting))
    df = df[~df["text"].isin(conflicting)]
    df = df.drop_duplicates(subset="text", keep="first")
    log["after_dedup"] = len(df)
    df = df.reset_index(drop=True)
    df["y"] = df["label"].map({name: i for i, name in enumerate(LABEL_ORDER)})
    if df["y"].isna().any():
        raise ValueError(f"unexpected label values: {sorted(df['label'].unique())}")
    return df, log


def stratified_split(
    df: pd.DataFrame, seed: int = SPLIT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split 80 / 10 / 10 into train, validation and test, stratified by label."""
    train, rest = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["y"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Full pipeline: load, clean, de-duplicate, split."""
    df, log = prepare(load_raw())
    train, val, test = stratified_split(df)
    log.update({"train": len(train), "val": len(val), "test": len(test)})
    return train, val, test, log
