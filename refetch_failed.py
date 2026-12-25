"""
refetch_failed.py - re-scan any failed RPC blocks recorded in data/failed_blocks_full.txt
and append recovered transactions into data/transactions_full.csv.

Usage:
    $env:RPC_URL = "https://eth-mainnet.g.alchemy.com/v2/YOUR_KEY"
    python refetch_failed.py
"""
import argparse
import csv
import os
import time

import fetch_txs as ft

BATCH = 5


def main():
    ap = argparse.ArgumentParser(description="Retry failed blocks and append to transactions CSV.")
    ap.add_argument("--txs", default="data/transactions_full.csv", help="Target transactions CSV")
    ap.add_argument("--failed", default="data/failed_blocks_full.txt", help="Failed block list file")
    args = ap.parse_args()

    if not ft.RPC:
        raise RuntimeError("Missing RPC_URL environment variable")
    if not os.path.exists(args.failed):
        print(f"No failed block file found at {args.failed}")
        return

    failed = sorted({int(x) for x in open(args.failed, encoding="utf-8").read().split()})
    if not failed:
        print("No failed blocks to retry.")
        return

    created_by, have_blocks = {}, set()
    with open(args.txs, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            have_blocks.add(int(r["block"]))
            if r["type"] == "Create":
                created_by[r["to_addr"]] = r["from_addr"]
    todo = [b for b in failed if b not in have_blocks]
    print(f"Failed blocks listed: {len(failed)} | remaining to retry: {len(todo)}", flush=True)

    still_failed, n_attach, n_rows = [], 0, 0
    with open(args.txs, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            blocks, made = ft.fetch_chunk(chunk)
            for b, blk in blocks:
                if not blk:
                    still_failed.append(b)
                    continue
                for tx in blk.get("transactions", []):
                    frm, to, h = tx["from"].lower(), tx.get("to"), tx["hash"]
                    if tx.get("type") == "0x4":
                        for a in tx.get("authorizationList", []):
                            auth = ft.authority(a)
                            if auth:
                                w.writerow(["Attach", auth, a["address"].lower(), ft.CHAIN, b, h, frm])
                                n_attach += 1
                                n_rows += 1
                    if to is None:
                        ca = made.get(h)
                        if ca:
                            created_by[ca] = frm
                            w.writerow(["Create", frm, ca, ft.CHAIN, b, h, ""])
                            n_rows += 1
                    elif created_by.get(to.lower()) == frm:
                        w.writerow(["Invoke", frm, to.lower(), ft.CHAIN, b, h, ""])
                        n_rows += 1
            f.flush()
            time.sleep(0.3)

    with open(args.failed, "w", encoding="utf-8") as ff:
        ff.write("\n".join(map(str, still_failed)))
    print(f"Done. Added rows: {n_rows} (Attach: {n_attach}) | still failed: {len(still_failed)}")


if __name__ == "__main__":
    main()
