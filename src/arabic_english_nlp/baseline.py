"""TF-IDF character n-grams and logistic regression baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

C_GRID = (0.3, 1.0, 3.0, 10.0)


def build_model(c: float) -> object:
    return make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
            max_features=300_000,
        ),
        LogisticRegression(C=c, max_iter=2000),
    )


def fit_select_c(train: pd.DataFrame, val: pd.DataFrame) -> tuple[object, dict[float, float]]:
    """Fit on train for each C in the grid; keep the C with the best validation macro-F1.

    The test set is not touched here.
    """
    scores: dict[float, float] = {}
    best_model, best_score = None, -1.0
    for c in C_GRID:
        model = build_model(c).fit(train["text"], train["y"])
        score = float(f1_score(val["y"], model.predict(val["text"]), average="macro"))
        scores[c] = score
        if score > best_score:
            best_model, best_score = model, score
    return best_model, scores


def predict_proba_pos(model: object, texts: pd.Series) -> np.ndarray:
    return model.predict_proba(texts)[:, 1]
