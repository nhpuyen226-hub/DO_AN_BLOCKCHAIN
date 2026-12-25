import numpy as np, pandas as pd
import risk_score as R, evasion as E

D = "0xd"
T = pd.DataFrame([["Attach", f"v{i}", D, 1, 100 + i, f"h{i}", "s"] for i in range(10)],
                 columns="type,from_addr,to_addr,chain,block,tx_hash,sponsor".split(","))
r, old, new = E.rotate_sponsors(T, [D])
assert r.groupby("sponsor")["from_addr"].nunique().max() <= 3 and (old, new) == (1, 4)
assert (T["sponsor"] == "s").all(); print("PASS  rotation: <= 3 victims per sponsor, input untouched")
b = E.rebind(T, [D])
assert len(b) == 30 and (b["to_addr"] == R.ZERO).sum() == 10 and list(b["to_addr"][:3]) == [D, R.ZERO, D]
print("PASS  rebind: Attach -> Revoke -> Attach, in order")
X = np.ones((4, 12)); w = np.zeros(12); w[R.IDX_STATIC[0]] = 30
assert E.hidden_recall(X, w, 0) == 1 and E.hidden_recall(X, w, 1) == 0 and abs(E.hidden_recall(X, w, .5) - .5) < 1e-9
print("PASS  hiding static removes exactly the hidden share")
print("\n3/3 tests passed")
