"""
e3_early_warning.py - Experiment E3 (RQ2): point-in-time early warning.

For every MALICIOUS delegate in the TEST split:
  - walk through the Attach transactions to the delegate in chronological order;
  - at each attach, score the delegate using ONLY what had been observed by
    then (behaviour_features_upto + detector rules cut at that block);
  - the first time the score reaches 25 (the MEDIUM threshold) is the flag time;
  - "victims before the flag" = number of distinct from_addr values among the
    attaches strictly BEFORE the attach that raised the flag (a flag at the very
    first attach means 0 victims).

Four metrics (denominator = all malicious delegates in the test split):
  1. % flagged at the very first attach
  2. % flagged before the 3rd victim (i.e. <= 2 victims signed before the flag)
  3. median number of victims before the flag (over flagged delegates; a
     censored variant counts a never-flagged delegate as its total victims)
  4. % caught only thanks to behaviour signals (flagged, but static + rule
     score alone never reaches the threshold)

Run (needs fitted_weights.json produced by e2_fit_eval.py):
    python e3_early_warning.py                        # Fitted weights
    python e3_early_warning.py --scorers fitted,hand  # also compare with hand-set weights
    python e3_early_warning.py --granularity block    # treat each block as one time step
Output: e3_results.json, e3_per_delegate.csv

Assumption: the row order in transactions*.csv preserves (block, position in
block) as scanned. When several attaches share a block, the default
(granularity=event) uses row order; granularity=block treats the whole block as
one time step (more conservative: a flag can never come earlier).

Detector rules over time: rule_eoa is time-invariant (once an attach to the
delegate exists, the condition depends on the bytecode only); rule_ca and
rule_comp can only switch on as data grows (the detector is monotone), so they
are recomputed per block only for delegates that appear in the full-data
results, and cached per block.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import risk_score as R

THRESH = 25.0
WEIGHT_KEYS = {"fitted": "fitted", "hand": "hand",
               "static_only": "static_only", "behaviour_only": "behaviour_only"}


class RuleContext:
    """Rule 1-5 flags of a delegate at block b, using no data after b."""

    def __init__(self, txs, contracts):
        self.txs, self.C = txs, contracts
        self.full = R.compute_rule_hits(txs, contracts)
        self._cache = {}

    def flags(self, d, b):
        eoa = d in self.full[0]
        ca = comp = False
        if d in self.full[1] or d in self.full[2]:
            if b not in self._cache:
                self._cache[b] = R.compute_rule_hits(self.txs, self.C, b)
            h = self._cache[b]
            ca, comp = d in h[1], d in h[2]
        return eoa, ca, comp

    def final_flags(self, d):
        return d in self.full[0], d in self.full[1], d in self.full[2]


def early_warning(d, C, att, creates, w, ctx, thr=THRESH, granularity="event"):
    """Early-warning result for one delegate. Returns a dict (see keys below)."""
    a = att[att["to_addr"] == d].sort_values("block", kind="stable").reset_index(drop=True)
    cr = creates[creates["to_addr"] == d]
    n = len(a)
    blocks = a["block"].to_numpy()

    # candidates: (index of the attach regarded as "the flagging attach", last attach index visible)
    if granularity == "event":
        cand = [(i, i) for i in range(n)]
    else:
        cand, i = [], 0
        while i < n:
            j = i
            while j + 1 < n and blocks[j + 1] == blocks[i]:
                j += 1
            cand.append((i, j))
            i = j + 1

    flag_idx, flag_score = None, None
    for idx, last in cand:
        b = int(blocks[last])
        beh = R.behaviour_features_upto(a.iloc[:last + 1], cr, d, b)
        x = R.extract_feature_vector(C[d], beh, *ctx.flags(d, b))
        s = min(100.0, float(np.dot(w, x)))
        if s >= thr:
            flag_idx, flag_score = idx, s
            break

    # static + rule score alone at the end of the history (monotone in time)
    beh_full = R.behaviour_features(a, cr, d)
    x_full = R.extract_feature_vector(C[d], beh_full, *ctx.final_flags(d))
    sr_idx = R.IDX_STATIC + R.IDX_RULE
    static_rule_final = float(np.dot(w[sr_idx], x_full[sr_idx]))

    flagged = flag_idx is not None
    return {
        "delegate": d, "n_attach": n, "n_victims_total": int(a["from_addr"].nunique()),
        "flagged": flagged, "flag_attach_index": flag_idx, "flag_score": flag_score,
        "victims_before_flag": int(a["from_addr"].iloc[:flag_idx].nunique()) if flagged else None,
        "first_block": int(blocks[0]) if n else None,
        "flag_block": int(blocks[flag_idx]) if flagged else None,
        "static_rule_score_final": round(static_rule_final, 2),
        "behaviour_only_caught": bool(flagged and static_rule_final < thr),
    }


def summarise(rows):
    N = len(rows)
    fl = [r for r in rows if r["flagged"]]
    vb = [r["victims_before_flag"] for r in fl]
    cens = [r["victims_before_flag"] if r["flagged"] else r["n_victims_total"] for r in rows]
    beh_only = [r for r in rows if r["behaviour_only_caught"]]
    pct = lambda k: round(100.0 * k / N, 1) if N else float("nan")
    return {
        "n_malicious_test": N,
        "n_flagged": len(fl),
        "n_never_flagged": N - len(fl),
        "pct_flagged_first_attach": pct(sum(1 for r in fl if r["flag_attach_index"] == 0)),
        "pct_flagged_before_3rd_victim": pct(sum(1 for r in fl if r["victims_before_flag"] <= 2)),
        "median_victims_before_flag": float(np.median(vb)) if vb else None,
        "median_victims_before_flag_censored": float(np.median(cens)) if cens else None,
        "pct_behaviour_only": pct(len(beh_only)),
        "pct_behaviour_only_of_flagged": round(100.0 * len(beh_only) / len(fl), 1) if fl else None,
    }


def run_e3(txs, C, delegates, w, granularity="event", thr=THRESH):
    att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != R.ZERO)]
    creates = txs[txs["type"] == "Create"]
    ctx = RuleContext(txs, C)
    rows = [early_warning(d, C, att, creates, w, ctx, thr, granularity) for d in delegates]
    return rows, summarise(rows)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txs", default=None)
    ap.add_argument("--contracts", default=None)
    ap.add_argument("--weights", default="fitted_weights.json")
    ap.add_argument("--scorers", default="fitted", help="comma-separated list: "
                    "fitted, hand, static_only, behaviour_only")
    ap.add_argument("--granularity", choices=["event", "block"], default="event")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    txs_path = a.txs or ("transactions_full.csv" if os.path.exists("transactions_full.csv") else "transactions.csv")
    con_path = a.contracts or ("contracts_full.json" if os.path.exists("contracts_full.json") else "contracts.json")
    scorers = [s.strip() for s in a.scorers.split(",") if s.strip()]
    for s in scorers:
        if s not in WEIGHT_KEYS:
            sys.exit(f"Invalid scorer: '{s}'. Choose from {sorted(WEIGHT_KEYS)}.")
    for p in [txs_path, con_path] + ([a.weights] if any(s != "hand" for s in scorers) else []):
        if not os.path.exists(p):
            hint = " Run e2_fit_eval.py first to create it." if p == a.weights else ""
            sys.exit(f"File not found: '{p}'.{hint}")
    print(f"Data: {txs_path} + {con_path}")

    txs = pd.read_csv(txs_path)
    C = json.load(open(con_path, encoding="utf-8"))
    Wf = json.load(open(a.weights, encoding="utf-8")) if os.path.exists(a.weights) else None
    if Wf and Wf["feature_keys"] != R.FEATURE_KEYS:
        sys.exit("fitted_weights.json has a different feature order than risk_score.FEATURE_KEYS. Re-run E2.")

    labeled = [d for d, c in C.items() if c.get("is_delegate") and c.get("labeled")]
    has_split = bool(labeled) and all("split" in C[d] for d in labeled)
    smoke = (not has_split) or not any(C[d].get("split") == "test" for d in labeled)
    pool = labeled if smoke else [d for d in labeled if C[d].get("split") == "test"]
    mal = sorted(d for d in pool if C[d].get("is_malicious"))
    print(f"Malicious delegates in the test split: {len(mal)}")
    if smoke:
        print("\n!!! SMOKE MODE: contracts has no 'split' field -> using all labeled malicious delegates. "
              "Do NOT use these numbers in the paper. !!!\n")
    if Wf and Wf.get("smoke") and any(s != "hand" for s in scorers):
        print("Warning: fitted_weights.json was produced by E2 in SMOKE mode (weights are not reliable).\n")
    if not mal:
        sys.exit("There are no malicious delegates in the test split.")

    all_rows, results = [], {}
    for s in scorers:
        w = np.array(R.W_VEC if s == "hand" else Wf[WEIGHT_KEYS[s]], float)
        rows, summ = run_e3(txs, C, mal, w, a.granularity)
        results[s] = summ
        for r in rows:
            all_rows.append({"scorer": s, **r})
        print(f"--- {s} (granularity={a.granularity}) ---")
        for k, v in summ.items():
            print(f"  {k:38} {v}")
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(os.path.join(a.out_dir, "e3_per_delegate.csv"), index=False)
    json.dump({"smoke": smoke, "granularity": a.granularity, "threshold": THRESH, "results": results},
              open(os.path.join(a.out_dir, "e3_results.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"\nSaved e3_results.json, e3_per_delegate.csv to '{a.out_dir}'")


if __name__ == "__main__":
    main()
