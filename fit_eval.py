"""
e2_fit_eval.py - Experiment E2 (RQ1): weight fitting and comparison of five scorers.

Scorers (all evaluated on the TEST split, labeled delegates only):
    1. EOA rule        0/1 score (rule_eoa)                   threshold 0.5
    2. Hand            hand-set weights W in risk_score.py    threshold 25
    3. Static only     fitted on the 5 static features        threshold 25
    4. Behaviour only  fitted on the 4 behaviour features     threshold 25
    5. Fitted          fitted on all 12 features              threshold 25

Fitting = logistic regression with non-negative weights (scipy L-BFGS-B), a free
intercept, a light L2 penalty and class balancing (malicious labels are rare).
After fitting, each weight vector is rescaled so that sum(w) = sum of the
hand-set weights = 104, and the intercept is dropped (it does not affect
ranking / PR-AUC). The threshold of 25 therefore lives on the same scale as
the Hand scorer.

Leakage control: TRAIN features only use data with block <= train_end_block
(default: the largest first_seen_block among train delegates); TEST features
use the full history.

Run:
    python e2_fit_eval.py                      # uses *_full files if present, else the pilot data
    python e2_fit_eval.py --txs transactions_full.csv --contracts contracts_full.json
Output: e2_results.json, e2_results.csv, fitted_weights.json (read by E3/E4)

If contracts has no "split" field (as in the pilot data) the script runs in
SMOKE mode: train = test = all labeled delegates. This only checks that the
code runs; do NOT use those numbers in the paper.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score

import risk_score as R

THRESH = 25.0        # MEDIUM threshold
EOA_THRESH = 0.5     # the EOA rule is a 0/1 score
HAND_TOTAL = float(R.W_VEC.sum())   # 104.0


# ----------------------------------------------------------------------------
# Non-negative logistic regression
# ----------------------------------------------------------------------------
def class_weights(y):
    """Class-balanced sample weights: each class contributes the same total weight."""
    n, npos = len(y), float(np.sum(y))
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return np.ones(n)
    return np.where(y == 1, n / (2 * npos), n / (2 * nneg))


def make_objective(Xs, y, sw, l2):
    """Return f(theta) -> (loss, grad), with theta = [w_1..w_k, b]."""
    k = Xs.shape[1]
    sw_sum = sw.sum()

    def f(theta):
        w, b = theta[:k], theta[k]
        z = Xs @ w + b
        loss = np.sum(sw * (np.logaddexp(0.0, z) - y * z)) / sw_sum + l2 * np.dot(w, w)
        gz = sw * (expit(z) - y) / sw_sum
        grad = np.concatenate([Xs.T @ gz + 2 * l2 * w, [gz.sum()]])
        return loss, grad

    return f


def fit_nonneg_logreg(X, y, cols, l2=0.1, balanced=True):
    """Fit LR with w >= 0 on the columns `cols`. Returns (12-dim w, intercept, scipy result)."""
    y = np.asarray(y, float)
    Xs = X[:, cols]
    k = len(cols)
    sw = class_weights(y) if balanced else np.ones(len(y))
    f = make_objective(Xs, y, sw, l2)
    x0 = np.concatenate([np.full(k, 0.1), [0.0]])
    res = minimize(f, x0, jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * k + [(None, None)])
    w = np.zeros(X.shape[1])
    w[cols] = res.x[:k]
    return w, float(res.x[k]), res


def rescale_to_total(w, total=HAND_TOTAL):
    """Scale w so that sum(w) = total (left unchanged if w is all zeros)."""
    s = w.sum()
    return w * (total / s) if s > 0 else w.copy()


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_dataset(txs_path, contracts_path, train_end_block=None):
    txs = pd.read_csv(txs_path)
    C = json.load(open(contracts_path, encoding="utf-8"))
    att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != R.ZERO)]
    creates = txs[txs["type"] == "Create"]

    delegates = sorted(a for a, c in C.items() if c.get("is_delegate"))
    labeled = [d for d in delegates if C[d].get("labeled")]       # unlabeled is NOT treated as benign
    has_split = bool(labeled) and all("split" in C[d] for d in labeled)
    tr = [d for d in labeled if C[d].get("split") == "train"] if has_split else []
    te = [d for d in labeled if C[d].get("split") == "test"] if has_split else []
    smoke = not (tr and te)
    if smoke:
        tr = te = labeled

    boundary = train_end_block
    if boundary is None and not smoke:
        fs = [C[d]["first_seen_block"] for d in tr if "first_seen_block" in C[d]]
        boundary = int(max(fs)) if fs else None

    hits_full = R.compute_rule_hits(txs, C)
    hits_tr = R.compute_rule_hits(txs, C, boundary) if (boundary and not smoke) else hits_full

    def matrix(ds, hits, upto):
        rows = []
        for d in ds:
            beh = (R.behaviour_features(att, creates, d) if upto is None
                   else R.behaviour_features_upto(att, creates, d, upto))
            rows.append(R.extract_feature_vector(C[d], beh, d in hits[0], d in hits[1], d in hits[2]))
        return np.array(rows).reshape(len(ds), len(R.FEATURE_KEYS))

    lab = lambda ds: np.array([int(bool(C[d].get("is_malicious"))) for d in ds])
    return {
        "Xtr": matrix(tr, hits_tr, None if smoke else boundary), "ytr": lab(tr), "dtr": tr,
        "Xte": matrix(te, hits_full, None), "yte": lab(te), "dte": te,
        "smoke": smoke, "boundary": boundary,
        "n_unlabeled": len(delegates) - len(labeled),
    }


# ----------------------------------------------------------------------------
# Evaluation: PR-AUC + bootstrap over delegates, precision/recall at a threshold
# ----------------------------------------------------------------------------
def score_matrix(X, w):
    return np.minimum(X @ w, 100.0)


def bootstrap_prauc(y, scores_by_name, n_boot=2000, seed=42):
    """Bootstrap over delegates; all scorers share the SAME resamples (paired comparison).

    Returns {name: array of PR-AUC values (nan if the resample has no positives)}.
    """
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {name: np.full(n_boot, np.nan) for name in scores_by_name}
    for b in range(n_boot):
        yb = y[idx[b]]
        if yb.sum() == 0:            # no positives -> PR-AUC undefined
            continue
        for name, s in scores_by_name.items():
            out[name][b] = average_precision_score(yb, s[idx[b]])
    return out


def ci95(arr):
    a = arr[~np.isnan(arr)]
    if len(a) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def prf_at(y, s, thr):
    pred = s >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4),
            "n_flagged": tp + fp}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txs", default=None)
    ap.add_argument("--contracts", default=None)
    ap.add_argument("--train-end-block", type=int, default=None)
    ap.add_argument("--l2", type=float, default=0.1)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    txs_path = a.txs or ("transactions_full.csv" if os.path.exists("transactions_full.csv") else "transactions.csv")
    con_path = a.contracts or ("contracts_full.json" if os.path.exists("contracts_full.json") else "contracts.json")
    for p in (txs_path, con_path):
        if not os.path.exists(p):
            sys.exit(f"File not found: '{p}'. If the full dataset from E1 is not available yet, "
                     f"run without arguments to use the pilot data (SMOKE mode).")
    print(f"Data: {txs_path} + {con_path}")

    D = load_dataset(txs_path, con_path, a.train_end_block)
    ytr, yte = D["ytr"], D["yte"]
    print(f"Train: {len(ytr)} delegates ({ytr.sum()} malicious) | Test: {len(yte)} ({yte.sum()} malicious) "
          f"| {D['n_unlabeled']} unlabeled delegates ignored | train_end_block={D['boundary']}")
    if D["smoke"]:
        print("\n!!! SMOKE MODE: contracts has no 'split' field -> train = test. "
              "This only checks that the code runs; do NOT use these numbers in the paper. !!!\n")
    if yte.sum() == 0 or yte.sum() == len(yte):
        sys.exit("The test split needs both malicious and benign delegates to compute PR-AUC.")
    if ytr.sum() == 0 or ytr.sum() == len(ytr):
        sys.exit("The train split needs both classes to fit the model.")

    K = R.FEATURE_KEYS
    all_cols = list(range(len(K)))
    fits = {}
    for name, cols in [("Static only", R.IDX_STATIC), ("Behaviour only", R.IDX_BEHAVIOUR),
                       ("Fitted", all_cols)]:
        w, b, res = fit_nonneg_logreg(D["Xtr"], ytr, cols, l2=a.l2)
        fits[name] = {"w": rescale_to_total(w), "intercept": b, "converged": bool(res.success),
                      "w_raw": w}
        if not res.success:
            print(f"Warning: fit '{name}' did not converge ({res.message})")

    eoa_w = np.zeros(len(K))
    eoa_w[K.index("rule_eoa")] = 1.0
    scorers = {                                # name -> (weight vector, threshold)
        "EOA rule": (eoa_w, EOA_THRESH),
        "Hand": (R.W_VEC.copy(), THRESH),
        "Static only": (fits["Static only"]["w"], THRESH),
        "Behaviour only": (fits["Behaviour only"]["w"], THRESH),
        "Fitted": (fits["Fitted"]["w"], THRESH),
    }
    S = {n: score_matrix(D["Xte"], w) for n, (w, _) in scorers.items()}
    boot = bootstrap_prauc(yte, S, a.n_boot, a.seed)
    n_valid = int(np.sum(~np.isnan(boot["Fitted"])))

    rows = []
    for n, (w, thr) in scorers.items():
        lo, hi = ci95(boot[n])
        rows.append({"scorer": n, "pr_auc": round(float(average_precision_score(yte, S[n])), 4),
                     "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "threshold": thr,
                     **prf_at(yte, S[n], thr)})
    # paired differences
    deltas = {}
    for other in ["Hand", "EOA rule"]:
        d = boot["Fitted"] - boot[other]
        lo, hi = ci95(d)
        deltas[f"Fitted - {other}"] = {
            "mean": round(float(np.nanmean(d)), 4), "ci95": [round(lo, 4), round(hi, 4)]}

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nBootstrap: {a.n_boot} resamples (seed={a.seed}), {n_valid} valid")
    for k_, v in deltas.items():
        print(f"  {k_}: {v['mean']:+.4f}  CI95 {v['ci95']}")

    print(f"\n{'feature':16}{'group':10}{'Hand':>7}{'Fitted':>8}{'Static':>8}{'Behav':>8}")
    grp = {k: ("static" if k in R.STATIC_KEYS else "behav" if k in R.BEHAVIOUR_KEYS else "rule") for k in K}
    for i, k in enumerate(K):
        print(f"{k:16}{grp[k]:10}{R.W_VEC[i]:7.1f}{fits['Fitted']['w'][i]:8.1f}"
              f"{fits['Static only']['w'][i]:8.1f}{fits['Behaviour only']['w'][i]:8.1f}")
    print(f"{'TOTAL':26}{R.W_VEC.sum():7.1f}{fits['Fitted']['w'].sum():8.1f}")

    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(os.path.join(a.out_dir, "e2_results.csv"), index=False)
    json.dump({"smoke": D["smoke"], "n_train": len(ytr), "n_test": len(yte),
               "n_pos_train": int(ytr.sum()), "n_pos_test": int(yte.sum()),
               "train_end_block": D["boundary"], "n_boot": a.n_boot, "seed": a.seed, "l2": a.l2,
               "results": rows, "paired_deltas": deltas},
              open(os.path.join(a.out_dir, "e2_results.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    json.dump({"feature_keys": K, "threshold": THRESH, "total": HAND_TOTAL, "smoke": D["smoke"],
               "hand": R.W_VEC.tolist(),
               "fitted": fits["Fitted"]["w"].tolist(),
               "static_only": fits["Static only"]["w"].tolist(),
               "behaviour_only": fits["Behaviour only"]["w"].tolist(),
               "intercepts": {k: v["intercept"] for k, v in fits.items()}},
              open(os.path.join(a.out_dir, "fitted_weights.json"), "w", encoding="utf-8"), indent=2)
    print(f"\nSaved e2_results.json, e2_results.csv, fitted_weights.json to '{a.out_dir}'")


if __name__ == "__main__":
    main()
