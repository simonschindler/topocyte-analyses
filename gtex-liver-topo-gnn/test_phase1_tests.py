import numpy as np
import pandas as pd

import phase1_tests as pt


def synthetic(effect, n_sets=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_sets):
        rows.append({"set": f"s{k}", "y": 1, "x": rng.normal(effect), "z": rng.normal()})
        for _ in range(2):
            rows.append({"set": f"s{k}", "y": 0, "x": rng.normal(), "z": rng.normal()})
    return pd.DataFrame(rows)


def test_bootstrap_ci_covers_chance_without_effect_and_excludes_it_with_one():
    lo, hi = pt.boot_sets(synthetic(0.0), lambda b: pt.auroc(b["y"], b["x"]), n=300)
    assert lo < 0.5 < hi
    lo, hi = pt.boot_sets(synthetic(2.0), lambda b: pt.auroc(b["y"], b["x"]), n=300)
    assert lo > 0.75


def test_cv_keeps_matched_sets_together_and_finds_a_real_signal_only():
    d = synthetic(2.0)
    assert pt.auroc(d["y"], pt.cv_predict(d, ["x"], repeats=3)) > 0.85
    assert abs(pt.auroc(d["y"], pt.cv_predict(d, ["z"], repeats=3)) - 0.5) < 0.2


def test_jonckheere_detects_a_trend_and_not_its_absence():
    rng = np.random.default_rng(1)
    groups = np.repeat([0, 1, 2, 4], 20)
    _, p = pt.jonckheere(groups * 0.5 + rng.normal(size=80), groups, n_perm=500)
    assert p < 0.01
    _, p = pt.jonckheere(rng.normal(size=80), groups, n_perm=500)
    assert p > 0.05


def test_the_lrt_adds_a_real_predictor_only():
    d = synthetic(1.5, n_sets=60)
    assert pt.lrt(d, ["z"], ["x"])["p"] < 0.001
    d = synthetic(0.0, n_sets=60)
    assert pt.lrt(d, ["x"], ["z"])["p"] > 0.01
