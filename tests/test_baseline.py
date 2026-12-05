import pandas as pd

from arabic_english_nlp.baseline import fit_select_c, predict_proba_pos


def test_baseline_learns_a_clear_signal():
    good = ["ممتاز جدا", "رائع و جميل", "احبه كثيرا", "افضل شيء", "سعيد جدا"] * 8
    bad = ["سيئ جدا", "مقرف و ممل", "اكرهه كثيرا", "اسوأ شيء", "حزين جدا"] * 8
    frame = pd.DataFrame({"text": good + bad, "y": [1] * len(good) + [0] * len(bad)})
    model, scores = fit_select_c(frame.iloc[::2], frame.iloc[1::2])
    proba = predict_proba_pos(model, frame["text"])
    assert ((proba >= 0.5).astype(int) == frame["y"].to_numpy()).mean() > 0.9
    assert len(scores) == 4
