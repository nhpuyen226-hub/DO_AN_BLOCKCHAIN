"""
e4_evasion.py - Experiment E4 (RQ3): evasion tests on MALICIOUS test delegates.
Recall at threshold 25 (same weights as E2; nothing is re-fitted here).
  hide static : zero the static features + rule_eoa for 0/25/50/75/100% of delegates
                (partial levels are averaged over --n-draws random subsets)
  rotation    : split third-party sponsors so each serves <= 3 victims per delegate
  rebind      : every Attach becomes Attach -> Revoke (0x0) -> Attach
  combined    : 100% hidden static + rotation
Run: python e4_evasion.py --txs data/transactions_full.csv --contracts data/contracts_full.json --weights fitted_weights.json
"""
import argparse, json, os
import numpy as np
import pandas as pd
import risk_score as R

THRESH, MAX_VICTIMS = 25.0, 3
SCORERS = ["static_only", "behaviour_only", "fitted", "hand"]
HIDE = R.IDX_STATIC + [R.FEATURE_KEYS.index("rule_eoa")]


def rotate_sponsors(txs, targets, k=MAX_VICTIMS):
    """Return (new txs, old sponsor count, new sponsor count), counted per delegate."""
    t = txs.copy()
    old = new = 0
    for d in targets:
        m = (t["type"] == "Attach") & (t["to_addr"] == d) & (t["from_addr"] != t["sponsor"])
        for s, g in t[m].groupby("sponsor"):
            victims = list(dict.fromkeys(g["from_addr"]))
            old += 1
            new += (len(victims) + k - 1) // k
            # the first chunk keeps the real address, so creator links are not erased
            for i in range(k, len(victims), k):
                rows = g.index[g["from_addr"].isin(victims[i:i + k])]
                t.loc[rows, "sponsor"] = f"{s}#rot{i // k}"
    return t, old, new


def rebind(txs, targets):
    """Insert Revoke + re-Attach right after every Attach to a target delegate."""
    base = txs.assign(_o=np.arange(len(txs)) * 3)
    a = base[(base["type"] == "Attach") & base["to_addr"].isin(targets)]
    extra = pd.concat([base, a.assign(to_addr=R.ZERO, _o=a["_o"] + 1), a.assign(_o=a["_o"] + 2)])
    return extra.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)


def features(txs, C, targets):
    att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != R.ZERO)]
    creates = txs[txs["type"] == "Create"]
    hits = R.compute_rule_hits(txs, C)
    return np.array([R.extract_feature_vector(C[d], R.behaviour_features(att, creates, d),
                     d in hits[0], d in hits[1], d in hits[2]) for d in targets])


def recall(X, w):
    return float(np.mean(np.minimum(X @ w, 100.0) >= THRESH))


def hidden_recall(X, w, frac, n_draws=2000, seed=42):
    n = len(X)
    k = int(round(frac * n))
    Z = X.copy()
    Z[:, HIDE] = 0
    full = np.minimum(X @ w, 100.0) >= THRESH
    hid = np.minimum(Z @ w, 100.0) >= THRESH
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws if 0 < k < n else 1):
        mask = np.zeros(n, bool)
        mask[rng.permutation(n)[:k]] = True
        out.append(np.where(mask, hid, full).mean())
    return float(np.mean(out))


def run_e4(txs, C, targets, weights, n_draws=2000, seed=42):
    X = features(txs, C, targets)
    rot_txs, old, new = rotate_sponsors(txs, targets)
    Xrot, Xreb = features(rot_txs, C, targets), features(rebind(txs, targets), C, targets)
    res = {}
    for s, w in weights.items():
        res[s] = {f"hide_{int(f * 100)}": hidden_recall(X, w, f, n_draws, seed) for f in (0, .25, .5, .75, 1)}
        res[s].update(baseline=recall(X, w), rotation=recall(Xrot, w), rebind=recall(Xreb, w),
                      combined=hidden_recall(Xrot, w, 1, n_draws, seed))
    return res, {"old_sponsors": old, "new_sponsors": new, "cost_factor": round(new / old, 2) if old else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txs", default="data/transactions_full.csv")
    ap.add_argument("--contracts", default="data/contracts_full.json")
    ap.add_argument("--weights", default="fitted_weights.json")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    txs = pd.read_csv(a.txs)
    C = json.load(open(a.contracts, encoding="utf-8"))
    W = json.load(open(a.weights, encoding="utf-8"))
    mal = sorted(d for d, c in C.items() if c.get("is_delegate") and c.get("labeled")
                 and c.get("is_malicious") and c.get("split") == "test")
    if not mal:
        raise SystemExit("No malicious delegates in the test split.")
    res, cost = run_e4(txs, C, mal, {s: np.array(W[s], float) for s in SCORERS})
    df = pd.DataFrame(res).round(4)
    print(f"Malicious test delegates: {len(mal)}\n{df.to_string()}\nSponsor cost: {cost}")
    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(os.path.join(a.out_dir, "e4_results.csv"))
    json.dump({"n_malicious_test": len(mal), "threshold": THRESH, "recall": res, "sponsor_cost": cost},
              open(os.path.join(a.out_dir, "e4_results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
