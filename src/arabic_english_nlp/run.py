"""Command-line entry points.

    python -m arabic_english_nlp.run baseline      # TF-IDF + logistic regression
    python -m arabic_english_nlp.run transformer   # fine-tune xlm-roberta-base on the GPU
    python -m arabic_english_nlp.run report        # comparison, error slices, figure

Predictions with tweet text go to data/processed/ (git-ignored). Only metrics go to results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import fit_select_c, predict_proba_pos
from .data import DIALECT_MARKERS, LABEL_ORDER, dialect_markers_found, load_splits
from .metrics import paired_bootstrap_diff, summarise

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def _save_predictions(name: str, test: pd.DataFrame, proba: np.ndarray) -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = test[["text", "y"]].copy()
    out["proba_pos"] = proba
    out["pred"] = (proba >= 0.5).astype(int)
    path = PROCESSED / f"{name}_test_predictions.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    return path


def run_baseline() -> None:
    train, val, test, log = load_splits()
    model, c_scores = fit_select_c(train, val)
    proba = predict_proba_pos(model, test["text"])
    pred = (proba >= 0.5).astype(int)
    result = {
        "model": "tfidf_char_logreg",
        "data_log": log,
        "val_macro_f1_by_C": {str(k): v for k, v in c_scores.items()},
        "best_C": float(model.steps[-1][1].C),
        "test": summarise(test["y"].to_numpy(), pred),
    }
    _save_predictions("baseline", test, proba)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baseline.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("best_C", "test")}, indent=2))


def run_transformer(epochs: int = 2) -> None:
    from .transformer import MODEL_NAME, fine_tune

    train, val, test, log = load_splits()
    res = fine_tune(train, val, test, epochs=epochs)
    pred = (res.test_proba_pos >= 0.5).astype(int)
    result = {
        "model": MODEL_NAME,
        "data_log": log,
        "best_epoch": res.best_epoch,
        "val_macro_f1_per_epoch": res.val_macro_f1_per_epoch,
        "train_seconds": round(res.train_seconds, 1),
        "gpu": res.gpu,
        "peak_gpu_mem_gb": round(res.peak_gpu_mem_gb, 2),
        "config": res.config,
        "test": summarise(test["y"].to_numpy(), pred),
    }
    _save_predictions("transformer", test, res.test_proba_pos)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "transformer.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    shown = {k: result[k] for k in ("best_epoch", "val_macro_f1_per_epoch", "test")}
    print(json.dumps(shown, indent=2))


def _slice_error_rates(df: pd.DataFrame, pred_col: str) -> dict[str, dict]:
    """Error rate and count per slice. Slices overlap for dialect groups."""
    wrong = df["y"] != df[pred_col]
    slices = {
        "all": pd.Series(True, index=df.index),
        "any_dialect_marker": df["dialect_groups"].str.len() > 0,
        "no_dialect_marker": df["dialect_groups"].str.len() == 0,
        "contains_latin_letters": df["text"].str.contains("[A-Za-z]"),
        "short_<=30_chars": df["text"].str.len() <= 30,
        "long_>100_chars": df["text"].str.len() > 100,
    }
    for group in DIALECT_MARKERS:
        slices[f"marker_{group}"] = df["dialect_groups"].apply(lambda g, k=group: k in g)
    return {
        name: {
            "n": int(mask.sum()),
            "error_rate": round(float(wrong[mask].mean()), 4) if mask.sum() else None,
        }
        for name, mask in slices.items()
    }


def run_report() -> None:
    base = pd.read_csv(PROCESSED / "baseline_test_predictions.csv")
    trf = pd.read_csv(PROCESSED / "transformer_test_predictions.csv")
    assert (base["text"].values == trf["text"].values).all(), "test rows differ between models"
    y = base["y"].to_numpy()
    diff = paired_bootstrap_diff(y, trf["pred"].to_numpy(), base["pred"].to_numpy())

    df = base[["text", "y"]].copy()
    df["dialect_groups"] = df["text"].map(dialect_markers_found)
    df["baseline_pred"] = base["pred"]
    df["transformer_pred"] = trf["pred"]
    slices = {
        "baseline": _slice_error_rates(df, "baseline_pred"),
        "transformer": _slice_error_rates(df, "transformer_pred"),
    }
    both_wrong = int(((df["y"] != df["baseline_pred"]) & (df["y"] != df["transformer_pred"])).sum())
    report = {
        "test_n": int(len(df)),
        "label_names": LABEL_ORDER,
        "transformer_minus_baseline_macro_f1": diff,
        "both_wrong_n": both_wrong,
        "slices": slices,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["baseline", "transformer", "report"])
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args(argv)
    if args.step == "baseline":
        run_baseline()
    elif args.step == "transformer":
        run_transformer(epochs=args.epochs)
    else:
        run_report()


if __name__ == "__main__":
    main()
