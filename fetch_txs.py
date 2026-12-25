"""
fetch_txs.py - collect EIP-7702 transactions on-chain via batched JSON-RPC.

Supports both pilot collection (-> transactions.csv) and extended collection
(--full -> data/transactions_full.csv) with automatic resume and 429 backoff.

Usage:
    $env:RPC_URL = "https://eth-mainnet.g.alchemy.com/v2/YOUR_KEY"
    python fetch_txs.py 22500001 22501000                 # pilot -> transactions.csv
    python fetch_txs.py --full                            # extended -> data/transactions_full.csv
    python fetch_txs.py 22495006 22565000 --out data/transactions_full.csv
"""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import rlp
from eth_keys import keys
from eth_utils import keccak

RPC = os.environ.get("RPC_URL", "")
CHAIN, CHAIN_ID = "ethereum", 1
HEADER = ["type", "from_addr", "to_addr", "chain", "block", "tx_hash", "sponsor"]

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "25"))
WORKERS = int(os.environ.get("WORKERS", "4"))


def rpc_batch(payloads, tries=6):
    """Send a JSON-RPC batch request with exponential backoff on 429 / network errors."""
    for k in range(tries):
        try:
            resp = requests.post(RPC, json=payloads, timeout=45)
            if resp.status_code == 429:
                time.sleep(2.0 * (k + 1))
                continue
            data = resp.json()
            if isinstance(data, list):
                by_id = {item.get("id"): item for item in data}
                return [by_id.get(p["id"], {}) for p in payloads]
        except Exception:
            pass
        time.sleep(1.5 * (k + 1))
    return [{} for _ in payloads]


def authority(a):
    """Recover the authorizing EOA from an EIP-7702 authorization tuple."""
    try:
        cid = int(a["chainId"], 16)
        if cid not in (0, CHAIN_ID):
            return None
        payload = rlp.encode([cid, bytes.fromhex(a["address"][2:]), int(a["nonce"], 16)])
        digest = keccak(b"\x05" + payload)
        sig = keys.Signature(vrs=(int(a["yParity"], 16), int(a["r"], 16), int(a["s"], 16)))
        return sig.recover_public_key_from_msg_hash(digest).to_address().lower()
    except Exception:
        return None


def fetch_chunk(block_nums):
    """Fetch a batch of blocks and resolve any contract-creation receipts."""
    payloads = [
        {"jsonrpc": "2.0", "id": idx, "method": "eth_getBlockByNumber", "params": [hex(b), True]}
        for idx, b in enumerate(block_nums)
    ]
    resps = rpc_batch(payloads)
    blocks = []
    create_txs = []
    for b, item in zip(block_nums, resps):
        blk = item.get("result")
        blocks.append((b, blk))
        if blk:
            for tx in blk.get("transactions", []):
                if tx.get("to") is None:
                    create_txs.append(tx["hash"])

    made_map = {}
    if create_txs:
        rc_payloads = [
            {"jsonrpc": "2.0", "id": idx, "method": "eth_getTransactionReceipt", "params": [h]}
            for idx, h in enumerate(create_txs)
        ]
        for i in range(0, len(rc_payloads), 50):
            for item in rpc_batch(rc_payloads[i:i + 50]):
                rc = item.get("result")
                if rc and rc.get("contractAddress") and rc.get("status") == "0x1":
                    made_map[rc["transactionHash"]] = rc["contractAddress"].lower()
    return blocks, made_map


def main():
    ap = argparse.ArgumentParser(description="Collect EIP-7702 transactions via batched JSON-RPC.")
    ap.add_argument("start", nargs="?", type=int, help="Start block number")
    ap.add_argument("end", nargs="?", type=int, help="End block number")
    ap.add_argument("--full", action="store_true", help="Collect extended Pectra dataset into data/transactions_full.csv")
    ap.add_argument("--out", default=None, help="Output CSV path")
    ap.add_argument("--failed-out", default=None, help="File path to record failed blocks")
    args = ap.parse_args()

    if not RPC:
        raise RuntimeError("Missing RPC_URL environment variable")

    if args.full:
        start = args.start if args.start is not None else 22_495_006
        end = args.end if args.end is not None else 22_565_000
        out_csv = args.out or "data/transactions_full.csv"
        failed_txt = args.failed_out or "data/failed_blocks_full.txt"
    else:
        start = args.start if args.start is not None else 22_500_001
        end = args.end if args.end is not None else 22_501_000
        out_csv = args.out or "transactions.csv"
        failed_txt = args.failed_out or ("data/failed_blocks_full.txt" if "data/" in out_csv else "failed_blocks.txt")

    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    created_by = {}
    resume_from = start
    if os.path.exists(out_csv):
        with open(out_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                resume_from = max(resume_from, int(r["block"]) + 1)
                if r["type"] == "Create":
                    created_by[r["to_addr"]] = r["from_addr"]
        print(f"Resuming from block {resume_from} ({len(created_by)} known created contracts)", flush=True)
    else:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(HEADER)

    if resume_from > end:
        print("Requested block range already scanned.")
        return

    all_blocks = list(range(resume_from, end + 1))
    chunks = [all_blocks[i:i + BATCH_SIZE] for i in range(0, len(all_blocks), BATCH_SIZE)]

    failed = []
    n_attach = 0
    t0 = time.time()

    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for i in range(0, len(chunks), WORKERS):
            group = chunks[i:i + WORKERS]
            results_map = {}
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                fut_to_idx = {ex.submit(fetch_chunk, ch): idx for idx, ch in enumerate(group)}
                for fut in as_completed(fut_to_idx):
                    results_map[fut_to_idx[fut]] = fut.result()

            for idx in range(len(group)):
                blocks_list, made = results_map[idx]
                for b, blk in blocks_list:
                    if not blk:
                        failed.append(b)
                        continue
                    for tx in blk.get("transactions", []):
                        frm = tx["from"].lower()
                        to = tx.get("to")
                        h = tx["hash"]

                        if tx.get("type") == "0x4":
                            for a in tx.get("authorizationList", []):
                                auth = authority(a)
                                if auth:
                                    w.writerow(["Attach", auth, a["address"].lower(), CHAIN, b, h, frm])
                                    n_attach += 1

                        if to is None:
                            ca = made.get(h)
                            if ca:
                                created_by[ca] = frm
                                w.writerow(["Create", frm, ca, CHAIN, b, h, ""])
                        elif created_by.get(to.lower()) == frm:
                            w.writerow(["Invoke", frm, to.lower(), CHAIN, b, h, ""])

            last_block = group[-1][-1]
            if (i // WORKERS) % 10 == 0 or last_block >= end:
                f.flush()
                elapsed = time.time() - t0
                done_blocks = last_block - resume_from + 1
                rate = done_blocks / max(elapsed, 0.1)
                print(
                    f"block {last_block}/{end} ({100 * done_blocks / len(all_blocks):.1f}%) | "
                    f"new Attach: {n_attach} | {rate:.1f} blk/s | failed: {len(failed)}",
                    flush=True,
                )

    if failed:
        f_dir = os.path.dirname(failed_txt)
        if f_dir:
            os.makedirs(f_dir, exist_ok=True)
        with open(failed_txt, "w", encoding="utf-8") as ff:
            ff.write("\n".join(map(str, failed)))
    print(f"Done. Output: {out_csv} | New Attach: {n_attach} | Failed blocks: {len(failed)}")


if __name__ == "__main__":
    main()
