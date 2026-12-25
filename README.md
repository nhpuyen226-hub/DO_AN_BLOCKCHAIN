# Detecting Malicious EIP-7702 Delegations (Pipeline Replication + Risk Scoring)

Blockchain course project. It partially replicates the pipeline of the paper
*Revealing the Dark Side of Smart Accounts: An Empirical Study of EIP-7702 Incurred Risks in Blockchain Ecosystem*
(Huang et al., USENIX Security 2026) and adds an improvement: an explainable 0–100 risk score for each delegate contract.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `fetch_txs.py` | Scans blocks via batched JSON-RPC, collects Attach / Create / Invoke transactions, recovers the authorizing EOA from the signature → `transactions.csv` / `data/transactions_full.csv` |
| 1b | `refetch_failed.py` | Retries any failed RPC blocks from `data/failed_blocks_full.txt` and appends recovered transactions |
| 2 | `build_contracts.py` | Downloads bytecode, scans hook / transfer selectors and anti-evasion opcodes, matches Zenodo labels, assigns temporal `train` / `test` split → `contracts.json` / `data/contracts_full.json` |
| 2b | `verify_malicious.py` | Independently probes delegates with a 1-ETH `eth_call` `stateOverrides` invariant check and extracts `data/known_benign_relayers.json` → `data/verification_report.json` |
| 3 | `detector.py` | Rules 1–5: EOA-targeted, CA-targeted, Composite |
| 4 | `evaluate_labeled.py` | Precision / Recall / F1 on labeled delegates (pilot & extended `test` split) → `ket_qua.json` / `data/ket_qua_full.json` |
| 5 | `risk_score.py` | **Improvement:** 0–100 risk score (static + on-chain behaviour + detector rules), with a reason for every point → `risk_scores.json`, `risk_scores.csv`, `eoa_exposure.csv` |
| 6 | `fit_eval.py` | Fits non-negative weights on the train split and compares 5 scorers (PR-AUC, bootstrap) → `fitted_weights.json` |
| 7 | `early_warning.py` | Early warning: scores at each attach using only the data available at that point |
| 8 | `evasion.py` | Evasion tests: hiding static signals, sponsor rotation, rebinding |

## Data

**Pilot (root folder):** Ethereum mainnet, blocks 22,500,001 – 22,501,000.

- `transactions.csv`: 774 transactions (179 Attach · 157 Create · 438 Invoke).
- `contracts.json`: 79 contracts with bytecode, 7 of which are delegates (2 malicious, 5 benign).
- `no_code_delegates.json`: target addresses without code (including the zero address = revocation).
- `eoa_exposure.csv`: the highest score among the delegates each EOA has attached to.

**Extended (`data/`):** blocks 22,495,006 – 22,565,000 (about 10 days).

- `transactions_full.csv`, `contracts_full.json` (with `first_seen_block`, anti-evasion opcode flags, and a temporal `train` / `test` `split` field), `no_code_delegates_full.json`.
- `ket_qua_full.json` (rule-based baseline metrics on all 97 and 30 test delegates), `verification_report.json` (1-ETH `eth_call` sweeper probe results), `known_benign_relayers.json`.
- Labeled delegates: 67 train (17 malicious), 30 test (15 malicious).

Labels come from the paper’s artifact (zenodo.org/records/17895541). Unlabeled delegates are not treated as benign.

## Results

### Pilot

- Rule-based detector: Precision 0.286 · Recall 1.0 · F1 0.444.
- Risk scoring (threshold ≥ 25): Precision 0.667 · Recall 1.0 · AUC 0.80.
- Tiers: HIGH ≥ 50 · MEDIUM ≥ 25 · LOW < 25.

### Ranking on the test split (threshold 25; the EOA rule is a 0/1 score)

| Scorer | PR-AUC | Precision | Recall |
|---|---|---|---|
| EOA rule | 0.538 | 0.563 | 0.600 |
| Hand | 0.626 | 0.706 | 0.800 |
| Static only | 0.518 | 0.579 | 0.733 |
| Behaviour only | 0.726 | 0.545 | 0.800 |
| Fitted | 0.545 | 0.611 | 0.733 |

The test split is small and the confidence intervals overlap. Fitted is not shown to be better than Hand.

### Early warning (Fitted)

73.3% of malicious delegates are flagged at their first attach; 4 of 15 are never flagged.

### Evasion (Recall)

| Scenario | Static only | Behaviour only | Fitted | Hand |
|---|---|---|---|---|
| No evasion | 73.3% | 80% | 73.3% | 80% |
| 100% static hidden | 0% | 80% | 0% | 46.7% |
| Sponsor rotation (≤ 3 victims) | 73.3% | 80% | 73.3% | 80% |
| Rebinding | 73.3% | 80% | 73.3% | 86.7% |
| Static hidden + rotation | 0% | 80% | 0% | 46.7% |

These are simulations on collected data and have not been validated with real evasive contracts.

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt scipy numpy
```

**Evaluate on the pilot data (no RPC needed):**

```bash
python evaluate_labeled.py   # baseline: Precision / Recall / F1 -> ket_qua.json
python risk_score.py         # risk scoring -> risk_scores.json, risk_scores.csv, eoa_exposure.csv
```

**Experiments on the extended data (run `fit_eval.py` first):**

```bash
python evaluate_labeled.py --full
python fit_eval.py --txs data/transactions_full.csv --contracts data/contracts_full.json
python early_warning.py --txs data/transactions_full.csv --contracts data/contracts_full.json
python evasion.py
```

**Tests:**

```bash
python test_risk_features.py
python test_fit_eval.py
python test_early_warning.py
python test_evasion.py
```

**Collect the pilot data from scratch (needs an Ethereum mainnet RPC, e.g. Alchemy / Infura):**

```bash
# Linux / macOS
export RPC_URL="https://eth-mainnet.g.alchemy.com/v2/YOUR_KEY"
# Windows PowerShell:  $env:RPC_URL = "https://eth-mainnet.g.alchemy.com/v2/YOUR_KEY"

python fetch_txs.py 22500001 22501000   # -> transactions.csv (use --full for data/transactions_full.csv)
python refetch_failed.py                # retry any failed blocks in data/failed_blocks_full.txt
python build_contracts.py               # -> contracts.json, no_code_delegates.json (use --full for data/*_full.json)
python verify_malicious.py              # -> data/verification_report.json, data/known_benign_relayers.json
python evaluate_labeled.py
python risk_score.py
```
