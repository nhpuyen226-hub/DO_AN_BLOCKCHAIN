"""
test_risk_features.py - self-tests for the point-in-time / feature-vector functions in risk_score.py.

Put this file next to risk_score.py, transactions.csv and contracts.json, then run:
    python test_risk_features.py
Each test prints PASS / FAIL; the exit code is 1 if any test fails.
"""
import json
import sys

import numpy as np
import pandas as pd

import risk_score as R

txs = pd.read_csv("transactions.csv")
C = json.load(open("contracts.json", encoding="utf-8"))
att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != R.ZERO)]
cr = txs[txs["type"] == "Create"]
delegates = sorted(a for a, c in C.items() if c.get("is_delegate"))
MAXB = int(txs["block"].max())
eoa, ca, comp = R.compute_rule_hits(txs, C)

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


@check("12 features, hand-set weights sum to 104")
def _():
    assert len(R.FEATURE_KEYS) == 12, len(R.FEATURE_KEYS)
    assert abs(R.W_VEC.sum() - 104.0) < 1e-9, R.W_VEC.sum()


@check("vector has shape (12,) and every value lies in [0, 1]")
def _():
    for d in delegates:
        beh = R.behaviour_features(att, cr, d)
        x = R.extract_feature_vector(C[d], beh, d in eoa, d in ca, d in comp)
        assert x.shape == (12,), (d, x.shape)
        assert (x >= 0).all() and (x <= 1).all(), (d, x)


@check("W.x matches score_delegate (rounding error <= 0.05)")
def _():
    for d in delegates:
        beh = R.behaviour_features(att, cr, d)
        sc, _, _ = R.score_delegate(C[d], beh, d in eoa, d in ca, d in comp)
        x = R.extract_feature_vector(C[d], beh, d in eoa, d in ca, d in comp)
        assert abs(R.score_from_vector(x) - sc) <= 0.05, (d, sc, R.score_from_vector(x))


@check("upto_block = last block  ->  identical to behaviour_features")
def _():
    for d in delegates:
        assert R.behaviour_features_upto(att, cr, d, MAXB) == R.behaviour_features(att, cr, d), d


@check("upto_block = first block - 1  ->  no attaches at all")
def _():
    for d in delegates:
        assert R.behaviour_features_upto(att, cr, d, int(txs["block"].min()) - 1)["n_attach"] == 0, d


@check("n_attach never decreases as upto_block grows")
def _():
    bs = np.linspace(txs["block"].min(), MAXB, 8).astype(int)
    for d in delegates:
        ns = [R.behaviour_features_upto(att, cr, d, int(b))["n_attach"] for b in bs]
        assert ns == sorted(ns), (d, ns)


@check("no leakage: editing data AFTER block b does not change the features at b")
def _():
    b = MAXB - (MAXB - int(txs["block"].min())) // 2
    att2 = att.copy()
    att2.loc[att2["block"] > b, "sponsor"] = "0xdeadbeef"
    att2.loc[att2["block"] > b, "from_addr"] = "0xfeedface"
    for d in delegates:
        assert R.behaviour_features_upto(att2, cr, d, b) == R.behaviour_features_upto(att, cr, d, b), d


@check("compute_rule_hits(upto_block=last) = compute_rule_hits()")
def _():
    assert R.compute_rule_hits(txs, C, upto_block=MAXB) == (eoa, ca, comp)


@check("hiding static: zeroing x[IDX_STATIC] removes exactly the static part of the score")
def _():
    for d in delegates:
        beh = R.behaviour_features(att, cr, d)
        x = R.extract_feature_vector(C[d], beh, d in eoa, d in ca, d in comp)
        y = x.copy()
        y[R.IDX_STATIC] = 0
        assert abs((R.W_VEC * x).sum() - (R.W_VEC * y).sum()
                   - (R.W_VEC[R.IDX_STATIC] * x[R.IDX_STATIC]).sum()) < 1e-9


for name, ok, msg in results:
    print(("PASS  " if ok else "FAIL  ") + name + (f"   -> {msg}" if msg else ""))
n_fail = sum(not ok for _, ok, _ in results)
print(f"\n{len(results) - n_fail}/{len(results)} tests passed")
sys.exit(1 if n_fail else 0)
