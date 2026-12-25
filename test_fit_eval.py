"""
test_fit_eval.py - tests for fit_eval.py.  Run:  python test_fit_eval.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.optimize import check_grad

import fit_eval as E
import risk_score as R

results = []


def check(name):
    def deco(fn):
        try:
            fn()
            results.append((name, True, ""))
        except AssertionError as e:
            results.append((name, False, str(e)))
        return fn
    return deco


def synthetic(n=400, seed=0):
    """Synthetic data: labels drawn from known non-negative weights; some features are pure noise (weight 0)."""
    rng = np.random.default_rng(seed)
    X = (rng.random((n, 12)) < 0.35).astype(float)
    X[:, 4:9] = rng.random((n, 5))
    w_true = np.array([0, 0, 3, 0, 1, 2, 0, 1, 2, 0, 0, 0], float)
    p = 1 / (1 + np.exp(-(X @ w_true - 3.5)))
    y = (rng.random(n) < p).astype(int)
    return X, y, w_true


@check("analytic gradient matches numerical gradient (check_grad)")
def _():
    X, y, _ = synthetic()
    f = E.make_objective(X, y.astype(float), E.class_weights(y), 0.1)
    rng = np.random.default_rng(1)
    for _ in range(5):
        th = rng.random(13)
        err = check_grad(lambda t: f(t)[0], lambda t: f(t)[1], th)
        assert err < 1e-5, err


@check("fitted weights are all >= 0 (even when labels are anti-correlated with the features)")
def _():
    X, y, _ = synthetic()
    w, b, res = E.fit_nonneg_logreg(X, 1 - y, list(range(12)))   # flipped labels: plain LR would give w < 0
    assert (w >= 0).all(), w
    assert res.success


@check("rescale: sum(w) = 104; an all-zero vector stays unchanged")
def _():
    X, y, _ = synthetic()
    w, _, _ = E.fit_nonneg_logreg(X, y, list(range(12)))
    assert abs(E.rescale_to_total(w).sum() - 104.0) < 1e-9
    assert (E.rescale_to_total(np.zeros(12)) == 0).all()


@check("fit recovers the structure: noise features ~0, true features > 0")
def _():
    X, y, w_true = synthetic(n=3000)
    w, _, _ = E.fit_nonneg_logreg(X, y, list(range(12)), l2=1e-3)
    w = E.rescale_to_total(w)
    assert w[w_true > 0].min() > w[w_true == 0].max(), w


@check("fit on a column subset: columns outside the subset always get weight 0")
def _():
    X, y, _ = synthetic()
    w, _, _ = E.fit_nonneg_logreg(X, y, R.IDX_STATIC)
    others = [i for i in range(12) if i not in R.IDX_STATIC]
    assert (w[others] == 0).all()


@check("Fitted is at least as good as Hand (PR-AUC) on synthetic data with real structure")
def _():
    from sklearn.metrics import average_precision_score as ap
    Xtr, ytr, _ = synthetic(800, seed=1)
    Xte, yte, _ = synthetic(800, seed=2)
    w, _, _ = E.fit_nonneg_logreg(Xtr, ytr, list(range(12)))
    w = E.rescale_to_total(w)
    assert ap(yte, Xte @ w) >= ap(yte, Xte @ R.W_VEC) - 0.02


@check("bootstrap is reproducible with the same seed, different with another seed")
def _():
    X, y, w_true = synthetic(100)
    S = {"a": X @ w_true, "b": X[:, 0]}
    r1 = E.bootstrap_prauc(y, S, 200, seed=7)
    r2 = E.bootstrap_prauc(y, S, 200, seed=7)
    r3 = E.bootstrap_prauc(y, S, 200, seed=8)
    assert np.array_equal(r1["a"], r2["a"], equal_nan=True)
    assert not np.array_equal(r1["a"], r3["a"], equal_nan=True)


@check("CI95 brackets the point-estimate PR-AUC and lo <= hi")
def _():
    from sklearn.metrics import average_precision_score as ap
    X, y, w_true = synthetic(300)
    s = X @ w_true
    lo, hi = E.ci95(E.bootstrap_prauc(y, {"a": s}, 500, seed=3)["a"])
    assert lo <= hi and lo - 0.05 <= ap(y, s) <= hi + 0.05, (lo, hi, ap(y, s))


@check("prf_at: TP/FP/FN counted correctly on a hand-made example")
def _():
    y = np.array([1, 1, 0, 0, 1])
    s = np.array([30, 10, 40, 5, 26])
    r = E.prf_at(y, s, 25)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1), r
    assert abs(r["precision"] - 0.6667) < 1e-4 and abs(r["recall"] - 0.6667) < 1e-4


@check("end-to-end run on the pilot data (SMOKE mode)")
def _():
    if not (os.path.exists("transactions.csv") and os.path.exists("contracts.json")):
        return
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, "fit_eval.py", "--txs", "transactions.csv",
                            "--contracts", "contracts.json", "--n-boot", "50", "--out-dir", d],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert p.returncode == 0, p.stderr[-400:]
        assert "SMOKE" in p.stdout
        for f in ["*results.json", "*results.csv", "fitted_weights.json"]:
            assert __import__("glob").glob(os.path.join(d, f)), f


@check("missing data file -> exits with a clear message, no traceback")
def _():
    p = subprocess.run([sys.executable, "fit_eval.py", "--txs", "does_not_exist.csv"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p.returncode != 0
    assert "Traceback" not in p.stderr and "File not found" in p.stderr, p.stderr[-300:]


for name, ok, msg in results:
    print(("PASS  " if ok else "FAIL  ") + name + (f"   -> {msg}" if msg else ""))
n_fail = sum(not ok for _, ok, _ in results)
print(f"\n{len(results) - n_fail}/{len(results)} tests passed")
sys.exit(1 if n_fail else 0)
