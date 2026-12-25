"""
build_contracts.py - download contract bytecode, extract PUSH4 selectors and
anti-evasion opcode metadata, match Zenodo 17895541 ground-truth labels, and
assign temporal train/test splits based on first_seen_block.

Usage:
    $env:RPC_URL = "https://eth-mainnet.g.alchemy.com/v2/YOUR_KEY"
    python build_contracts.py                 # pilot: transactions.csv -> contracts.json
    python build_contracts.py --full          # extended: data/transactions_full.csv -> data/contracts_full.json
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from eth_utils import keccak

RPC = os.environ.get("RPC_URL", "")
LABEL_CANDIDATES = [
    "data/zenodo_artifact/analysis_information/sa_contract_malicious.xlsx",
    "zenodo_artifact/analysis_information/sa_contract_malicious.xlsx",
]
ZERO = "0x" + "0" * 40
DEAD = "0x000000000000000000000000000000000000dead"


def rpc(method, params, tries=5):
    for k in range(tries):
        try:
            r = requests.post(
                RPC,
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
                timeout=30,
            )
            if r.status_code == 429:
                time.sleep(1.5 * (k + 1))
                continue
            return r.json()
        except Exception:
            time.sleep(1.0 * (k + 1))
    return {"error": "request failed"}


def get_code(addr):
    r = rpc("eth_getCode", [addr, "latest"]).get("result", "0x") or "0x"
    try:
        return bytes.fromhex(r[2:])
    except ValueError:
        return b""


def accepts_eth(addr):
    """Send 1 wei with empty calldata via eth_call to test receive()/fallback()."""
    j = rpc(
        "eth_call",
        [
            {"from": DEAD, "to": addr, "value": "0x1", "data": "0x"},
            "latest",
            {DEAD: {"balance": "0xde0b6b3a7640000"}},
        ],
    )
    return "result" in j


def sel(sig):
    return keccak(text=sig)[:4].hex()


HOOKS = {
    "onERC721Received": "onERC721Received(address,address,uint256,bytes)",
    "onERC1155Received": "onERC1155Received(address,address,uint256,uint256,bytes)",
    "onERC1155BatchReceived": "onERC1155BatchReceived(address,address,uint256[],uint256[],bytes)",
    "tokensReceived": "tokensReceived(address,address,address,uint256,bytes,bytes)",
    "onFlashLoan": "onFlashLoan(address,address,uint256,uint256,bytes)",
    "callFunction": "callFunction(address,(address,uint256),bytes)",
    "uniswapV2Call": "uniswapV2Call(address,uint256,uint256,bytes)",
    "uniswapV3FlashCallback": "uniswapV3FlashCallback(uint256,uint256,bytes)",
    "receiveFlashLoan": "receiveFlashLoan(address[],uint256[],uint256[],bytes)",
}
EXEC_OP = [
    "executeOperation(address[],uint256[],uint256[],address,bytes)",
    "executeOperation(address,uint256,uint256,address,bytes)",
]
OUT = {
    "transfer": "transfer(address,uint256)",
    "transferFrom": "transferFrom(address,address,uint256)",
    "safeTransferFrom": "safeTransferFrom(address,address,uint256)",
}
HOOK_SEL = {sel(s): n for n, s in HOOKS.items()}
HOOK_SEL.update({sel(s): "executeOperation" for s in EXEC_OP})
OUT_SEL = {sel(s): n for n, s in OUT.items()}


def scan(code):
    """Disassemble bytecode for PUSH4 selectors and anti-evasion opcode patterns."""
    i, push4 = 0, set()
    has_call = False
    has_delegatecall = False
    has_balance_op = False
    has_create = False

    while i < len(code):
        op = code[i]
        n = op - 0x5F if 0x60 <= op <= 0x7F else 0
        if op == 0x63:  # PUSH4
            push4.add(code[i + 1:i + 5].hex())
        elif op == 0xF1:  # CALL
            has_call = True
        elif op in (0xF2, 0xF4):  # CALLCODE / DELEGATECALL
            has_call = True
            has_delegatecall = True
        elif op in (0x31, 0x47):  # BALANCE / SELFBALANCE
            has_balance_op = True
        elif op in (0xF0, 0xF5):  # CREATE / CREATE2
            has_create = True
        i += 1 + n

    return {
        "push4": push4,
        "has_call": has_call,
        "has_delegatecall": has_delegatecall,
        "eth_drain_pattern": bool(has_balance_op and has_call),
        "has_create": has_create,
    }


def load_labels(custom_path=None):
    paths = [custom_path] if custom_path else LABEL_CANDIDATES
    for path in paths:
        if path and os.path.exists(path):
            lab = pd.read_excel(path)
            if "chain" in lab.columns:
                lab = lab[lab["chain"] == "ethereum"].copy()
            lab["addr"] = lab["delegated_address"].str.lower()
            return lab.groupby("addr")["matched"].apply(lambda s: bool((s == "matched").any())).to_dict()
    print("Warning: Zenodo label file not found -> all contracts will have labeled=False")
    return {}


def inspect_target(addr, first_seen_map, delegates, labels):
    code = get_code(addr)
    if not code or code[:3] == b"\xef\x01\x00":
        return addr, None
    sc = scan(code)
    push4 = sc["push4"]
    hooks = sorted({n for s, n in HOOK_SEL.items() if s in push4})
    calls = [n for s, n in OUT_SEL.items() if s in push4]
    if sc["has_call"]:
        calls.append("call")
    if accepts_eth(addr):
        hooks.append("receive")

    return addr, {
        "hooks": hooks,
        "external_calls": calls,
        "has_delegatecall": sc["has_delegatecall"],
        "eth_drain_pattern": sc["eth_drain_pattern"],
        "has_create": sc["has_create"],
        "labeled": addr in labels,
        "is_malicious": bool(labels.get(addr, False)),
        "is_delegate": addr in delegates,
        "first_seen_block": int(first_seen_map[addr]) if addr in first_seen_map else None,
    }


def main():
    ap = argparse.ArgumentParser(description="Build contract metadata and labels from collected transactions.")
    ap.add_argument("--full", action="store_true", help="Process extended dataset in data/")
    ap.add_argument("--txs", default=None, help="Input transactions CSV")
    ap.add_argument("--out", default=None, help="Output contracts JSON")
    ap.add_argument("--nocode", default=None, help="Output no-code delegates JSON")
    ap.add_argument("--labels", default=None, help="Path to sa_contract_malicious.xlsx")
    ap.add_argument("--all-related", action="store_true", help="Also scan related Create contracts in --full mode")
    args = ap.parse_args()

    if not RPC:
        raise RuntimeError("Missing RPC_URL environment variable")

    if args.full:
        tx_csv = args.txs or "data/transactions_full.csv"
        out_json = args.out or "data/contracts_full.json"
        out_nocode = args.nocode or "data/no_code_delegates_full.json"
        delegates_only = not args.all_related
    else:
        tx_csv = args.txs or "transactions.csv"
        out_json = args.out or "contracts.json"
        out_nocode = args.nocode or "no_code_delegates.json"
        delegates_only = False

    tx = pd.read_csv(tx_csv)
    att = tx[(tx["type"] == "Attach") & (tx["to_addr"] != ZERO)]
    delegates = set(att["to_addr"])
    first_seen_map = att.groupby("to_addr")["block"].min().to_dict()

    if delegates_only:
        targets = sorted(delegates)
    else:
        cre = tx[tx["type"] == "Create"]
        n_created = cre.groupby("from_addr")["to_addr"].transform("count")
        related = set(cre[(n_created >= 2) | cre["from_addr"].isin(set(att["from_addr"]))]["to_addr"])
        targets = sorted(delegates | related)

    print(f"Targets to inspect: {len(targets)} (delegates={len(delegates)}, delegates_only={delegates_only})")
    labels = load_labels(args.labels)

    contracts, no_code = {}, []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(inspect_target, a, first_seen_map, delegates, labels) for a in targets]
        for k, fut in enumerate(as_completed(futs), 1):
            addr, info = fut.result()
            if info is None:
                no_code.append(addr)
            else:
                contracts[addr] = info
            if k % 50 == 0 or k == len(targets):
                print(f"Processed {k}/{len(targets)} contracts...", flush=True)

    # Temporal split: first 2/3 of block span = train, final 1/3 = test
    seen_blocks = [
        c["first_seen_block"]
        for c in contracts.values()
        if c.get("is_delegate") and c.get("first_seen_block") is not None
    ]
    if seen_blocks:
        min_b, max_b = min(seen_blocks), max(seen_blocks)
        split_block = min_b + int((max_b - min_b) * (2.0 / 3.0))
        for info in contracts.values():
            fb = info.get("first_seen_block")
            if info.get("is_delegate") and fb is not None:
                info["split"] = "train" if fb <= split_block else "test"
            else:
                info["split"] = None

    for p in (out_json, out_nocode):
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(contracts, f, indent=2)
    with open(out_nocode, "w", encoding="utf-8") as f:
        json.dump(sorted(no_code), f, indent=2)

    dels = [c for c in contracts.values() if c["is_delegate"]]
    lab_n = sum(c["labeled"] for c in dels)
    mal_n = sum(c["is_malicious"] for c in dels)
    tr_n = sum(1 for c in dels if c.get("labeled") and c.get("split") == "train")
    te_n = sum(1 for c in dels if c.get("labeled") and c.get("split") == "test")
    print(
        f"{out_json}: {len(contracts)} contracts | delegates={len(dels)} | "
        f"labeled={lab_n} (malicious={mal_n}, train={tr_n}, test={te_n}) | no_code={len(no_code)}"
    )


if __name__ == "__main__":
    main()
