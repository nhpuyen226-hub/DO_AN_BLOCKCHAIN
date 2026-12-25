"""
test_early_warning.py - tests for early_warning.py using synthetic data with known answers.
Run:  python test_early_warning.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

import early_warning as E
import risk_score as R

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


def tx(kind, frm, to, block, sponsor=""):
    return {"type": kind, "from_addr": frm, "to_addr": to, "chain": "ethereum",
            "block": block, "tx_hash": f"0x{abs(hash((kind, frm, to, block))):x}", "sponsor": sponsor}


# Delegates with weak static signals (empty hooks/calls) can only be caught through behaviour
# (one sponsor behind many victims).
A, A2, B, Cc = "0xaaaa", "0xaaa2", "0xbbbb", "0xcccc"
INFO_WEAK = {"hooks": [], "external_calls": [], "is_delegate": True, "labeled": True, "is_malicious": True}
INFO_STRONG = {"hooks": ["receive"], "external_calls": ["transfer"], "is_delegate": True,
               "labeled": True, "is_malicious": True}
C = {A: dict(INFO_WEAK), A2: dict(INFO_WEAK), B: dict(INFO_STRONG), Cc: dict(INFO_WEAK)}

rows = []
for i in range(6):                                   # A: 6 victims, 1 sponsor, one attach per block
    rows.append(tx("Attach", f"0xv{i}", A, 100 + i, "0xS"))
for i in range(6):                                   # A2: same as A but two attaches per block
    rows.append(tx("Attach", f"0xw{i}", A2, 100 + i // 2, "0xS"))
for i in range(3):                                   # B: strong static signals
    rows.append(tx("Attach", f"0xb{i}", B, 120 + i, f"0xT{i}"))
for i in range(5):                                   # C: distinct sponsors -> never any behaviour signal
    rows.append(tx("Attach", f"0xc{i}", Cc, 130 + i, f"0xU{i}"))
TXS = pd.DataFrame(rows)

W_BEH = np.zeros(12)
W_BEH[R.FEATURE_KEYS.index("sponsor_conc")] = 100.0   # only sponsor_conc carries weight
ATT = TXS[(TXS["type"] == "Attach") & (TXS["to_addr"] != R.ZERO)]
CR = TXS[TXS["type"] == "Create"]
CTX = E.RuleContext(TXS, C)


def run(d, w, txs=TXS, gran="event"):
    ctx = CTX if txs is TXS else E.RuleContext(txs, C)
    att = txs[(txs["type"] == "Attach") & (txs["to_addr"] != R.ZERO)]
    return E.early_warning(d, C, att, txs[txs["type"] == "Create"], w, ctx, granularity=gran)


@check("behaviour-only delegate: flagged at the 4th victim, 3 victims signed before the flag")
def _():
    r = run(A, W_BEH)
    assert r["flagged"] and r["flag_attach_index"] == 3, r
    assert r["victims_before_flag"] == 3, r
    assert r["behaviour_only_caught"], r


@check("strong-static delegate: flagged at the first attach, 0 victims before, not 'behaviour only'")
def _():
    r = run(B, R.W_VEC)
    assert r["flag_attach_index"] == 0 and r["victims_before_flag"] == 0, r
    assert r["static_rule_score_final"] >= 25 and not r["behaviour_only_caught"], r


@check("delegate with no signals is never flagged")
def _():
    r = run(Cc, W_BEH)
    assert not r["flagged"] and r["victims_before_flag"] is None and not r["behaviour_only_caught"], r


@check("no leakage: truncating the data at the flag block gives the same result")
def _():
    full = run(A, W_BEH)
    cut = TXS[TXS["block"] <= full["flag_block"]]
    assert run(A, W_BEH, txs=cut)["flag_attach_index"] == full["flag_attach_index"]


@check("no leakage: rewriting all data AFTER the flag block does not move the flag")
def _():
    full = run(A, W_BEH)
    t2 = TXS.copy()
    fut = (t2["to_addr"] == A) & (t2["block"] > full["flag_block"])
    t2.loc[fut, "sponsor"] = "0xOTHER"
    t2.loc[fut, "from_addr"] = "0xnew"
    r = run(A, W_BEH, txs=t2)
    assert r["flag_attach_index"] == full["flag_attach_index"] and \
        r["victims_before_flag"] == full["victims_before_flag"]


@check("granularity=block: flag lands on the first attach of the block (more conservative)")
def _():
    ev, bl = run(A2, W_BEH, gran="event"), run(A2, W_BEH, gran="block")
    assert ev["flag_attach_index"] == 3 and ev["victims_before_flag"] == 3, ev
    assert bl["flag_attach_index"] == 2 and bl["victims_before_flag"] == 2, bl


@check("summarise: the 4 metrics are correct on 3 delegates (A, B, C)")
def _():
    rs = [run(A, W_BEH), run(B, R.W_VEC), run(Cc, W_BEH)]
    S = E.summarise(rs)
    assert S["n_malicious_test"] == 3 and S["n_flagged"] == 2 and S["n_never_flagged"] == 1, S
    assert S["pct_flagged_first_attach"] == 33.3, S            # only B
    assert S["pct_flagged_before_3rd_victim"] == 33.3, S       # B (0 victims); A has 3 -> not counted
    assert S["median_victims_before_flag"] == 1.5, S           # median(3, 0)
    assert S["median_victims_before_flag_censored"] == 3.0, S  # median(3, 0, 5)
    assert S["pct_behaviour_only"] == 33.3 and S["pct_behaviour_only_of_flagged"] == 50.0, S


@check("rule_eoa is time-invariant; delegates absent from the ca/comp results never get those flags")
def _():
    assert CTX.flags(B, 120) == (True, False, False)
    assert CTX.flags(B, 125) == (True, False, False)
    assert CTX.flags(A, 100) == (False, False, False)


@check("CLI: missing fitted_weights.json -> message pointing to fit_eval, no traceback")
def _():
    p = subprocess.run([sys.executable, "early_warning.py", "--weights", "not_there.json"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p.returncode != 0 and "Traceback" not in p.stderr and "fit_eval" in p.stderr, p.stderr[-300:]


@check("CLI end-to-end on the pilot data (SMOKE mode, hand-set weights)")
def _():
    if not (os.path.exists("transactions.csv") and os.path.exists("contracts.json")):
        return
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, "early_warning.py", "--txs", "transactions.csv",
                            "--contracts", "contracts.json", "--scorers", "hand", "--out-dir", d],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert p.returncode == 0, p.stderr[-400:]
        assert "SMOKE" in p.stdout
        for f in ["*results.json", "*per_delegate.csv"]:
            assert __import__("glob").glob(os.path.join(d, f)), f


for name, ok, msg in results:
    print(("PASS  " if ok else "FAIL  ") + name + (f"   -> {msg}" if msg else ""))
n_fail = sum(not ok for _, ok, _ in results)
print(f"\n{len(results) - n_fail}/{len(results)} tests passed")
sys.exit(1 if n_fail else 0)
