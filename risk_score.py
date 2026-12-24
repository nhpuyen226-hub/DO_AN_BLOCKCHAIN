"""
risk_score.py - risk scoring (0-100) for EIP-7702 delegate contracts.

Reuses the existing data and detector:
    transactions.csv, contracts.json  +  detector.EIP7702Detector

Score = weighted sum of three signal groups (capped at 100):
    A. Static    - bytecode capabilities (asset-receiving hooks, outbound transfers, flash loans)
    B. Behaviour - how the delegate is used on-chain (sponsor, burst, creator)
    C. Rules     - whether the delegate is flagged by detector rules 1-5

Every point comes with a human-readable reason ("explain") for use in the report.

Run:   python risk_score.py
Out:   risk_scores.json, risk_scores.csv, eoa_exposure.csv
"""
import json
import math

import numpy as np
import pandas as pd

from detector import EIP7702Detector, FLASHLOAN_HOOKS

ZERO = "0x" + "0" * 40

# ----------------------------------------------------------------------------
# Hand-set weights (chosen by the designers, NOT fitted from labels; edit here if needed)
# ----------------------------------------------------------------------------
W = {
    # A. Static
    "inbound_hook":   6,    # has receive / a hook that accepts ETH, NFTs or tokens
    "token_callback": 4,    # additional ERC721/1155/777 hook (accepts arbitrary NFTs/tokens)
    "token_out":     16,    # explicit token-transfer selector (transfer/transferFrom/safeTransferFrom)
    "generic_call":   4,    # only a generic CALL/DELEGATECALL (many benign wallets have it too)
    "flashloan":      8,    # has a flash-loan hook
    # B. Behaviour
    "sponsor_conc":  14,    # one sponsor behind many distinct victims
    "sponsored":      6,    # share of authorizations submitted by a third party
    "burst":          6,    # attaches clustered in a short time window
    "creator_ctrl":  10,    # the delegate's creator also submits/signs attaches to it
    # C. Rules
    "rule_eoa":       6,
    "rule_ca":       12,
    "rule_comp":     12,
}
TOKEN_CB = {"onERC721Received", "onERC1155Received", "onERC1155BatchReceived", "tokensReceived"}
TOKEN_OUT = {"transfer", "transferFrom", "safeTransferFrom", "safeTransfer"}
BURST_WINDOW = 20      # burst window size in blocks
MIN_N_BEHAVIOUR = 3    # fewer attaches than this -> behaviour signals are not evaluated (too little evidence)

TIERS = [(50, "HIGH"), (25, "MEDIUM"), (0, "LOW")]


def tier_of(score: float) -> str:
    for thr, name in TIERS:
        if score >= thr:
            return name
    return "LOW"


# ----------------------------------------------------------------------------
# Behaviour features from transactions.csv
# ----------------------------------------------------------------------------
def behaviour_features(att: pd.DataFrame, creates: pd.DataFrame, delegate: str) -> dict:
    a = att[att["to_addr"] == delegate]
    n = len(a)
    victims = a["from_addr"].nunique()
    sponsors = a["sponsor"].nunique()
    third_party = (a["from_addr"] != a["sponsor"]).sum()

    # sponsor concentration: 1 - (#sponsors / #victims), scaled by a size factor
    conc = 0.0
    if victims >= MIN_N_BEHAVIOUR:
        conc = (1 - sponsors / victims) * min(1.0, victims / 10)

    # burst: share of attaches inside the densest BURST_WINDOW-block window
    burst = 0.0
    if n >= MIN_N_BEHAVIOUR:
        blocks = sorted(a["block"].tolist())
        best, j = 0, 0
        for i, b in enumerate(blocks):
            while b - blocks[j] > BURST_WINDOW:
                j += 1
            best = max(best, i - j + 1)
        burst = best / n

    # does the delegate's creator take part in attaching to it?
    creator = creates.loc[creates["to_addr"] == delegate, "from_addr"]
    controlled = False
    if len(creator):
        c = creator.iloc[0]
        controlled = bool(((a["from_addr"] == c) | (a["sponsor"] == c)).any())

    return {
        "n_attach": int(n),
        "n_victims": int(victims),
        "n_sponsors": int(sponsors),
        "third_party_ratio": round(float(third_party / n), 3) if n else 0.0,
        "sponsor_conc": round(conc, 3),
        "burst": round(burst, 3),
        "creator_ctrl": controlled,
    }


# ----------------------------------------------------------------------------
# Point-in-time: only use data with block <= upto_block (no look-ahead leakage)
# ----------------------------------------------------------------------------
def behaviour_features_upto(att_df: pd.DataFrame, creates_df: pd.DataFrame,
                            delegate: str, upto_block: int) -> dict:
    """Like behaviour_features, but only considers transactions with block <= upto_block.

    Used by E3 (early warning): at each attach, the score is computed from what
    had been observed up to that block and nothing later.
    """
    a = att_df[att_df["block"] <= upto_block]
    c = creates_df[creates_df["block"] <= upto_block]
    return behaviour_features(a, c, delegate)


def compute_rule_hits(txs: pd.DataFrame, contracts: dict, upto_block=None):
    """Run detector rules 1-5 and return three sets of flagged delegates: (eoa, ca, comp).

    If upto_block is given, the detector only sees transactions with block <= upto_block.
    """
    if upto_block is not None:
        txs = txs[txs["block"] <= upto_block]
    det = EIP7702Detector(txs, contracts)
    eoa_hits = set(det.detect_eoa_targeted())
    ca_hits, comp_hits = set(), set()
    for _, c1, c2 in det.detect_ca_targeted():
        ca_hits.update([c1, c2])
    for _, _, c1, c2, _ in det.detect_composite():
        comp_hits.update([c1, c2])
    return eoa_hits, ca_hits, comp_hits


# ----------------------------------------------------------------------------
# 12-dimensional feature vector (Table I), each component in [0, 1]
#   score = W_VEC . x  (capped at 100)  -> consistent with score_delegate()
# ----------------------------------------------------------------------------
STATIC_KEYS = ["inbound_hook", "token_callback", "token_out", "generic_call", "flashloan"]
BEHAVIOUR_KEYS = ["sponsor_conc", "sponsored", "burst", "creator_ctrl"]
RULE_KEYS = ["rule_eoa", "rule_ca", "rule_comp"]
FEATURE_KEYS = STATIC_KEYS + BEHAVIOUR_KEYS + RULE_KEYS
assert set(FEATURE_KEYS) == set(W) and len(FEATURE_KEYS) == 12

W_VEC = np.array([W[k] for k in FEATURE_KEYS], dtype=float)   # hand-set weights, sum = 104
IDX_STATIC = [FEATURE_KEYS.index(k) for k in STATIC_KEYS]
IDX_BEHAVIOUR = [FEATURE_KEYS.index(k) for k in BEHAVIOUR_KEYS]
IDX_RULE = [FEATURE_KEYS.index(k) for k in RULE_KEYS]


def feature_dict(info: dict, beh: dict, hit_eoa: bool = False,
                 hit_ca: bool = False, hit_comp: bool = False) -> dict:
    """The 12 signals as a dict {name: value in [0, 1]}."""
    hooks, calls = set(info.get("hooks", [])), set(info.get("external_calls", []))
    token_out = bool(calls & TOKEN_OUT)
    enough = beh["n_attach"] >= MIN_N_BEHAVIOUR       # same condition as score_delegate
    return {
        # A. Static (0/1)
        "inbound_hook":   float(bool(hooks & ({"receive"} | TOKEN_CB))),
        "token_callback": float(bool(hooks & TOKEN_CB)),
        "token_out":      float(token_out),
        "generic_call":   float((not token_out) and "call" in calls),
        "flashloan":      float(bool(hooks & FLASHLOAN_HOOKS)),
        # B. Behaviour (already in [0, 1])
        "sponsor_conc":   float(min(1.0, max(0.0, beh["sponsor_conc"]))),
        "sponsored":      float(beh["third_party_ratio"]) if enough else 0.0,
        "burst":          float(min(1.0, max(0.0, beh["burst"]))),
        "creator_ctrl":   float(bool(beh["creator_ctrl"])),
        # C. Rules (0/1)
        "rule_eoa":       float(bool(hit_eoa)),
        "rule_ca":        float(bool(hit_ca)),
        "rule_comp":      float(bool(hit_comp)),
    }


def extract_feature_vector(info: dict, beh: dict, hit_eoa: bool = False,
                           hit_ca: bool = False, hit_comp: bool = False) -> np.ndarray:
    """numpy vector of shape (12,) in FEATURE_KEYS order, values in [0, 1]."""
    d = feature_dict(info, beh, hit_eoa, hit_ca, hit_comp)
    return np.array([d[k] for k in FEATURE_KEYS], dtype=float)


def score_from_vector(x: np.ndarray, w: np.ndarray = None, cap: float = 100.0) -> float:
    """Score = w . x, capped at 100. Defaults to the hand-set weights W_VEC."""
    w = W_VEC if w is None else w
    return float(min(cap, np.dot(w, x)))


# ----------------------------------------------------------------------------
# Score a single delegate
# ----------------------------------------------------------------------------
def score_delegate(info: dict, beh: dict, hit_eoa: bool, hit_ca: bool, hit_comp: bool):
    hooks, calls = set(info.get("hooks", [])), set(info.get("external_calls", []))
    pts, why = {}, []

    def add(key, value, reason):
        if value > 0:
            pts[key] = round(value, 2)
            why.append(f"+{value:.1f} {reason}")

    # A. Static
    if hooks & ({"receive"} | TOKEN_CB):
        add("inbound_hook", W["inbound_hook"], "has a hook that receives assets")
    if hooks & TOKEN_CB:
        add("token_callback", W["token_callback"], "receives NFTs/tokens via callback")
    if calls & TOKEN_OUT:
        add("token_out", W["token_out"], f"explicit token-transfer call ({', '.join(sorted(calls & TOKEN_OUT))})")
    elif "call" in calls:
        add("generic_call", W["generic_call"], "only a generic CALL")
    if hooks & FLASHLOAN_HOOKS:
        add("flashloan", W["flashloan"], "has a flash-loan hook")

    # B. Behaviour
    add("sponsor_conc", W["sponsor_conc"] * beh["sponsor_conc"],
        f"{beh['n_victims']} victims but only {beh['n_sponsors']} sponsor(s)")
    if beh["n_attach"] >= MIN_N_BEHAVIOUR:
        add("sponsored", W["sponsored"] * beh["third_party_ratio"],
            f"{beh['third_party_ratio']:.0%} of authorizations submitted by a third party")
    add("burst", W["burst"] * beh["burst"], f"{beh['burst']:.0%} of attaches within a {BURST_WINDOW}-block window")
    if beh["creator_ctrl"]:
        add("creator_ctrl", W["creator_ctrl"], "the delegate's creator also attaches/sponsors to it")

    # C. Rules
    if hit_eoa:
        add("rule_eoa", W["rule_eoa"], "flagged by Rule 1 (EOA-targeted)")
    if hit_ca:
        add("rule_ca", W["rule_ca"], "part of a CA-targeted chain (Rules 2-3)")
    if hit_comp:
        add("rule_comp", W["rule_comp"], "part of a composite chain (Rules 4-5)")

    score = min(100.0, sum(pts.values()))
    return round(score, 1), pts, why


# ----------------------------------------------------------------------------
def main():
    txs = pd.read_csv("transactions.csv")
    contracts = json.load(open("contracts.json", encoding="utf-8"))
    eoa_hits, ca_hits, comp_hits = compute_rule_hits(txs, contracts)

    att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != ZERO)]
    creates = txs[txs["type"] == "Create"]
    delegates = sorted(a for a, c in contracts.items() if c.get("is_delegate"))

    rows = []
    for d in delegates:
        beh = behaviour_features(att, creates, d)
        score, pts, why = score_delegate(contracts[d], beh, d in eoa_hits, d in ca_hits, d in comp_hits)
        rows.append({
            "delegate": d, "score": score, "tier": tier_of(score),
            "labeled": contracts[d].get("labeled", False),
            "is_malicious": contracts[d].get("is_malicious", False),
            **beh, "components": pts, "explain": why,
        })
    rows.sort(key=lambda r: r["score"], reverse=True)

    json.dump(rows, open("risk_scores.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    flat = pd.DataFrame(rows).drop(columns=["components", "explain"])
    flat.to_csv("risk_scores.csv", index=False)

    # Exposure of each EOA = highest score among the delegates it has attached to
    sc = {r["delegate"]: r["score"] for r in rows}
    exp = att.assign(delegate_score=att["to_addr"].map(sc)).dropna(subset=["delegate_score"])
    exp = (exp.groupby("from_addr")["delegate_score"].max().rename("max_delegate_score")
              .reset_index().sort_values("max_delegate_score", ascending=False))
    exp["tier"] = exp["max_delegate_score"].map(tier_of)
    exp.to_csv("eoa_exposure.csv", index=False)

    # Print results
    print(f"{'delegate':44} {'score':>5} {'tier':6} {'label':9} victims sponsors")
    for r in rows:
        lab = "MAL" if r["is_malicious"] else ("benign" if r["labeled"] else "unlabeled")
        print(f"{r['delegate']:44} {r['score']:5.1f} {r['tier']:6} {lab:9} {r['n_victims']:7} {r['n_sponsors']:8}")
        for w in r["explain"]:
            print("      ", w)

    lab = [r for r in rows if r["labeled"]]
    pos = [r["score"] for r in lab if r["is_malicious"]]
    neg = [r["score"] for r in lab if not r["is_malicious"]]
    if pos and neg:
        wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        print(f"\nAUC (quick sanity check only, {len(pos)} positive / {len(neg)} negative): {wins / (len(pos) * len(neg)):.3f}")
        flagged = [r for r in lab if r["tier"] == "HIGH"]
        tp = sum(r["is_malicious"] for r in flagged)
        print(f"HIGH threshold (>=50): flagged {len(flagged)} | TP={tp} FP={len(flagged) - tp}")


if __name__ == "__main__":
    main()
