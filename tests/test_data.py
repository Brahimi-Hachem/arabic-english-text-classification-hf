import pandas as pd

from arabic_english_nlp.data import (
    clean_text,
    dialect_markers_found,
    prepare,
    stratified_split,
)


def test_clean_text_removes_urls_mentions_and_diacritics():
    raw = "رائع جدا https://t.co/abc @user123 #الهلال ــَ"
    cleaned = clean_text(raw)
    assert "http" not in cleaned and "@" not in cleaned
    assert "ـ" not in cleaned and "َ" not in cleaned
    assert cleaned == "رائع جدا الهلال"


def test_clean_text_shortens_elongation():
    assert clean_text("جميلللللل") == "جميلل"
    assert clean_text("aaaaa") == "aa"


def test_dialect_marker_flags_dialect_but_not_plain_msa():
    assert "maghrebi" in dialect_markers_found("راني نحب هاذ الفيلم بزاف")
    assert dialect_markers_found("الطقس جميل اليوم في المدينة") == []


def _toy_frame(n_per_label: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n_per_label):
        rows.append({"label": "pos", "text": f"نص إيجابي رقم {i}"})
        rows.append({"label": "neg", "text": f"نص سلبي رقم {i}"})
    # duplicates with the same label are kept once
    rows.append({"label": "pos", "text": "نص إيجابي رقم 0"})
    # text with conflicting labels is dropped completely
    rows.append({"label": "pos", "text": "نص متناقض"})
    rows.append({"label": "neg", "text": "نص متناقض"})
    return pd.DataFrame(rows)


def test_prepare_dedupes_and_drops_conflicts():
    df, log = prepare(_toy_frame())
    assert log["texts_with_conflicting_labels"] == 1
    assert not df["text"].duplicated().any()
    assert "نص متناقض" not in set(df["text"])
    assert set(df["y"]) == {0, 1}


def test_stratified_split_is_disjoint_and_balanced():
    df, _ = prepare(_toy_frame(n_per_label=100))
    train, val, test = stratified_split(df, seed=1)
    ids = [set(train["text"]), set(val["text"]), set(test["text"])]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(df)
    assert abs(train["y"].mean() - 0.5) < 0.02
    assert abs(test["y"].mean() - 0.5) < 0.1
