"""
verify_malicious.py - independently verify ETH-sweeping behaviour on-chain via
eth_call + stateOverrides (zero gas cost) and extract known_benign_relayers.json.

Principle (Wallet Balance Safety Invariant):
  Bind code (0xef0100 || delegate) to a simulated victim EOA VIC (initial balance = 0),
  send 1 ETH from PROBE to VIC with empty calldata, and check BALANCE(VIC):
  - CALL succeeds (ok == 1) and BALANCE(VIC) < 1 ETH -> SWEPT_ETH (active ETH drain).
  - CALL succeeds (ok == 1) and BALANCE(VIC) >= 1 ETH -> SAFE_KEPT_1ETH.
  - CALL reverts  (ok == 0)                           -> CALL_REVERTED.

Usage:
    $env:RPC_URL = "https://eth-mainnet.g.alchemy.com/v2/YOUR_KEY"
    python verify_malicious.py
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

RPC = os.environ.get("RPC_URL", "")
ZERO = "0x" + "0" * 40
PROBE = "0x000000000000000000000000000000000000dead"
VIC = "0x000000000000000000000000000000000000beef"
ONE_ETH = 10 ** 18

# 35-byte EVM probe: CALL(gas, VIC, 1 ETH, 0, 0, 0, 0) -> store ok at 0x00; store BALANCE(VIC) at 0x20 -> RETURN 64 bytes
PROBE_CODE = (
    "0x6000600060006000670de0b6b3a7640000"
    "73" + VIC[2:] + "5af1600052"
    "73" + VIC[2:] + "3160205260406000f3"
)


def probe_eth_sweep(delegate: str, tries: int = 5) -> dict:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_call",
        "params": [
            {"from": PROBE, "to": PROBE},
            "latest",
            {
                PROBE: {"balance": hex(2 * ONE_ETH), "code": PROBE_CODE},
                VIC: {"balance": "0x0", "code": "0xef0100" + delegate[2:]},
            },
        ],
    }
    for k in range(tries):
        try:
            r = requests.post(RPC, json=payload, timeout=30)
            if r.status_code == 429:
                time.sleep(1.5 * (k + 1))
                continue
            j = r.json()
            if "result" in j and len(j["result"]) >= 130:
                res = j["result"][2:]
                ok = int(res[0:64], 16)
                bal = int(res[64:128], 16)
                if ok == 0:
                    return {"status": "CALL_REVERTED", "sweeps_eth": False, "remaining_wei": bal}
                if bal < ONE_ETH:
                    return {"status": "SWEPT_ETH", "sweeps_eth": True, "remaining_wei": bal}
                return {"status": "SAFE_KEPT_1ETH", "sweeps_eth": False, "remaining_wei": bal}
        except Exception:
            time.sleep(1.0 * (k + 1))
    return {"status": "RPC_ERROR", "sweeps_eth": False, "remaining_wei": None}


def main():
    ap = argparse.ArgumentParser(description="Verify delegate ETH-sweeping via eth_call stateOverrides.")
    ap.add_argument("--txs", default="data/transactions_full.csv", help="Transactions CSV")
    ap.add_argument("--contracts", default="data/contracts_full.json", help="Contracts JSON")
    ap.add_argument("--out", default="data/verification_report.json", help="Output verification report JSON")
    ap.add_argument("--relayers", default="data/known_benign_relayers.json", help="Output benign relayers JSON")
    args = ap.parse_args()

    if not RPC:
        raise RuntimeError("Missing RPC_URL environment variable")

    txs = pd.read_csv(args.txs)
    att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != ZERO)]
    with open(args.contracts, encoding="utf-8") as f:
        contracts = json.load(f)

    delegates = sorted(a for a, c in contracts.items() if c.get("is_delegate"))
    print(f"Running 1-ETH stateOverride probe across {len(delegates)} delegates...", flush=True)

    probe_map = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(probe_eth_sweep, d): d for d in delegates}
        for fut in as_completed(futs):
            probe_map[futs[fut]] = fut.result()

    rows, benign_relayers, missed_by_baseline = [], [], []
    for d in delegates:
        info = contracts[d]
        pr = probe_map[d]
        sub = att[att["to_addr"] == d]
        n_att = int(len(sub))
        n_vic = int(sub["from_addr"].nunique())
        n_sp = int(sub["sponsor"].nunique())
        tp_ratio = round(float((sub["from_addr"] != sub["sponsor"]).mean()), 3) if n_att else 0.0
        conc = round((1.0 - n_sp / n_vic) * min(1.0, n_vic / 10.0), 3) if n_vic >= 3 else 0.0

        row = {
            "delegate": d,
            "paper_labeled": bool(info.get("labeled", False)),
            "paper_is_malicious": bool(info.get("is_malicious", False)),
            "split": info.get("split"),
            "probe_status": pr["status"],
            "sweeps_eth": pr["sweeps_eth"],
            "n_attach": n_att,
            "n_victims": n_vic,
            "n_sponsors": n_sp,
            "third_party_ratio": tp_ratio,
            "sponsor_conc": conc,
            "top_sponsors": sub["sponsor"].value_counts().head(3).to_dict() if n_att else {},
        }
        rows.append(row)

        if pr["sweeps_eth"] and not info.get("is_malicious", False):
            missed_by_baseline.append(row)

        if (not pr["sweeps_eth"]) and (not info.get("is_malicious", False)) and n_vic >= 5 and conc >= 0.5:
            benign_relayers.append({
                "delegate": d,
                "n_victims": n_vic,
                "n_sponsors": n_sp,
                "sponsor_conc": conc,
                "probe_status": pr["status"],
                "sponsors": list(sub["sponsor"].value_counts().head(5).index),
            })

    summary = {
        "n_delegates": len(delegates),
        "n_sweeps_eth": sum(1 for r in rows if r["sweeps_eth"]),
        "n_paper_malicious_sweeps_eth": sum(1 for r in rows if r["sweeps_eth"] and r["paper_is_malicious"]),
        "n_missed_by_baseline_sweeps_eth": len(missed_by_baseline),
        "n_benign_relayer_candidates": len(benign_relayers),
        "missed_by_baseline": missed_by_baseline,
        "details": rows,
    }

    for p in (args.out, args.relayers):
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(args.relayers, "w", encoding="utf-8") as f:
        json.dump(benign_relayers, f, indent=2)

    print(f"Verification complete: {summary['n_sweeps_eth']}/{len(delegates)} delegates actively sweep 1 ETH.")
    print(f"  - Matches paper malicious label: {summary['n_paper_malicious_sweeps_eth']}")
    print(f"  - Missed by paper label (sweeps_eth=True, paper_malicious=False): {len(missed_by_baseline)}")
    print(f"  - High-concentration benign relayer candidates: {len(benign_relayers)} -> saved {args.relayers}")
    print(f"Saved full report to {args.out}")


if __name__ == "__main__":
    main()
