"""
evaluate_labeled.py - run detector.py on pilot or extended data and evaluate properly:
  - Precision/recall/F1 are computed on LABELED delegates only (labeled=True).
  - When a temporal split ("train" / "test") is present, test-split metrics are reported separately.
  - Unlabeled flagged contracts are listed separately for manual inspection.

Usage:
    python evaluate_labeled.py               # pilot: transactions.csv + contracts.json -> ket_qua.json
    python evaluate_labeled.py --full        # extended: data/transactions_full.csv -> data/ket_qua_full.json
"""
import argparse
import json
import os

import pandas as pd

from detector import EIP7702Detector

ZERO = "0x" + "0" * 40


def compute_metrics(addrs, flagged_set, contracts):
    tp = sum(1 for a in addrs if a in flagged_set and contracts[a]["is_malicious"])
    fp = sum(1 for a in addrs if a in flagged_set and not contracts[a]["is_malicious"])
    fn = sum(1 for a in addrs if a not in flagged_set and contracts[a]["is_malicious"])
    tn = sum(1 for a in addrs if a not in flagged_set and not contracts[a]["is_malicious"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": len(addrs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate rule-based detector on labeled delegates.")
    ap.add_argument("--full", action="store_true", help="Evaluate on extended dataset in data/")
    ap.add_argument("--txs", default=None, help="Transactions CSV path")
    ap.add_argument("--contracts", default=None, help="Contracts JSON path")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    if args.full:
        tx_csv = args.txs or "data/transactions_full.csv"
        contracts_json = args.contracts or "data/contracts_full.json"
        out_json = args.out or "data/ket_qua_full.json"
    else:
        tx_csv = args.txs or "transactions.csv"
        contracts_json = args.contracts or "contracts.json"
        out_json = args.out or "ket_qua.json"

    txs = pd.read_csv(tx_csv)
    with open(contracts_json, encoding="utf-8") as f:
        contracts = json.load(f)

    det = EIP7702Detector(txs, contracts)
    eoa = set(det.detect_eoa_targeted())
    ca = det.detect_ca_targeted()
    comp = det.detect_composite()

    delegates = [a for a, c in contracts.items() if c.get("is_delegate")]
    labeled = [a for a in delegates if contracts[a].get("labeled")]
    unlabeled = [a for a in delegates if not contracts[a].get("labeled")]
    test_labeled = [a for a in labeled if contracts[a].get("split") == "test"]

    att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != ZERO)] if args.full else txs[txs["type"] == "Attach"]
    n_att = len(att)
    n_flag = int(att["to_addr"].isin(eoa).sum())

    all_metrics = compute_metrics(labeled, eoa, contracts)
    test_metrics = compute_metrics(test_labeled, eoa, contracts) if test_labeled else None

    print("=== EOA-targeted ===")
    print(f"Delegates: {len(delegates)} | labeled (paper): {len(labeled)} | unlabeled: {len(unlabeled)}")
    print(
        f"All labeled: TP={all_metrics['tp']} FP={all_metrics['fp']} FN={all_metrics['fn']} TN={all_metrics['tn']}  "
        f"->  precision={all_metrics['precision']:.3f} recall={all_metrics['recall']:.3f} F1={all_metrics['f1']:.3f}"
    )
    if test_metrics:
        print(
            f"Test split:  TP={test_metrics['tp']} FP={test_metrics['fp']} FN={test_metrics['fn']} TN={test_metrics['tn']}  "
            f"->  precision={test_metrics['precision']:.3f} recall={test_metrics['recall']:.3f} F1={test_metrics['f1']:.3f}"
        )
    print(
        f"Detector flags {len(eoa & set(delegates))}/{len(delegates)} delegates | "
        f"{n_flag}/{n_att} Attach transactions point to a flagged delegate ({100 * n_flag / max(n_att, 1):.1f}%)"
    )
    print("Flagged but unlabeled (needs manual check):", [a for a in unlabeled if a in eoa])

    print("\n=== CA-targeted ===")
    print("Number of (eoa, ca_1, ca_2) tuples flagged:", len(ca))
    for t in ca[:5]:
        print("  ", t)

    print("\n=== Composite ===")
    print("Number of (victim, attacker, ca_1, ca_2, ca_v) tuples flagged:", len(comp))
    for t in comp[:5]:
        print("  ", t)

    out_dir = os.path.dirname(out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    payload = {
        "dataset_file": tx_csv,
        "contracts_file": contracts_json,
        "n_delegates": len(delegates),
        "n_labeled": len(labeled),
        "n_unlabeled": len(unlabeled),
        "n_attach_nonzero": n_att,
        "n_attach_flagged": n_flag,
        "pct_attach_flagged": round(100.0 * n_flag / max(n_att, 1), 2),
        "eoa_targeted": sorted(eoa),
        "ca_targeted": [list(t) for t in ca],
        "composite": [list(t) for t in comp],
        "eoa_metrics": {k: v for k, v in all_metrics.items() if k != "n"},
        "eoa_metrics_all": all_metrics,
        "eoa_metrics_test": test_metrics,
        "unlabeled_flagged": sorted(a for a in unlabeled if a in eoa),
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
