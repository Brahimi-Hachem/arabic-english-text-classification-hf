import numpy as np

from arabic_english_nlp.metrics import bootstrap_ci, macro_f1, paired_bootstrap_diff


def test_macro_f1_known_value():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    # class 0: precision 1, recall 0.5 -> F1 2/3; class 1: precision 2/3, recall 1 -> F1 0.8
    assert abs(macro_f1(y, p) - (2 / 3 + 0.8) / 2) < 1e-9


def test_bootstrap_ci_is_reproducible_and_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.where(rng.random(400) < 0.8, y, 1 - y)
    lo1, hi1 = bootstrap_ci(y, p, n_boot=300, seed=5)
    lo2, hi2 = bootstrap_ci(y, p, n_boot=300, seed=5)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= macro_f1(y, p) <= hi1


def test_paired_diff_is_zero_for_identical_models():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    p = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    res = paired_bootstrap_diff(y, p, p, n_boot=100)
    assert res["diff"] == 0.0 and res["ci_low"] == 0.0 and res["ci_high"] == 0.0
