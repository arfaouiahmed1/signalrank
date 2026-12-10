import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench.stats import bootstrap_ci, paired_bootstrap


def test_ci_brackets_mean_and_is_seeded():
    vals = [0.1, 0.5, 0.9, 0.4, 0.6, 0.3]
    m, lo, hi = bootstrap_ci(vals, n_boot=2000, seed=1)
    assert lo <= m <= hi
    assert bootstrap_ci(vals, n_boot=2000, seed=1) == (m, lo, hi)


def test_paired_bootstrap_detects_clear_gap():
    a = [0.9] * 30
    b = [0.1] * 30
    r = paired_bootstrap(a, b, n_boot=2000)
    assert abs(r["diff"] - 0.8) < 1e-9 and r["low"] > 0 and r["p"] < 0.01


def test_paired_bootstrap_no_gap():
    x = [0.2, 0.8, 0.5, 0.4]
    assert paired_bootstrap(x, x, n_boot=500)["diff"] == 0.0
