# Phát hiện delegation độc hại EIP-7702 (tái lập pipeline + risk scoring)

Đồ án môn Blockchain. Tái lập một phần pipeline của bài báo
*Revealing the Dark Side of Smart Accounts: An Empirical Study of EIP-7702 Incurred Risks in Blockchain Ecosystem*
(Huang et al., USENIX Security 2026) và bổ sung phần cải tiến: chấm điểm rủi ro 0–100 có giải thích cho từng delegate contract.

## Pipeline

| Bước | Tệp | Việc làm |
|---|---|---|
| 1 | `fetch_txs.py` | Quét block qua JSON-RPC, thu giao dịch Attach / Create / Invoke, khôi phục địa chỉ EOA ký authorization từ chữ ký → `transactions.csv` |
| 2 | `build_contracts.py` | Tải bytecode, quét selector hook / transfer và opcode CALL, đối chiếu nhãn của paper → `contracts.json`, `no_code_delegates.json` |
| 3 | `detector.py` | Luật 1–5: EOA-targeted, CA-targeted, Composite |
| 4 | `evaluate_labeled.py` | Precision / Recall / F1 trên delegate có nhãn → `ket_qua.json` |
| 5 | `risk_score.py` | **Cải tiến:** điểm rủi ro 0–100 (static + hành vi on-chain + luật detector), mỗi điểm kèm lý do → `risk_scores.json`, `risk_scores.csv`, `eoa_exposure.csv` |

## Dữ liệu đi kèm

- Chain: Ethereum mainnet, block 22,500,001 – 22,501,000.
- `transactions.csv`: 774 giao dịch (179 Attach · 157 Create · 438 Invoke).
- `contracts.json`: 79 contract có bytecode, trong đó 7 là delegate.
- `no_code_delegates.json`: các địa chỉ đích không có code (gồm địa chỉ 0 = thu hồi).
- Nhãn lấy từ artifact của paper (zenodo.org/records/17895541): 2 delegate độc hại, 5 lành.
- `eoa_exposure.csv`: điểm cao nhất mà mỗi EOA từng bị gắn vào.

## Kết quả

**Baseline (detector luật):** TP = 2, FP = 5, FN = 0, TN = 0 → Precision 0,286 · Recall 1,0 · F1 0,444.
Detector báo 175/179 Attach nên quá nhạy: mọi ví hợp lệ đều có `call()` chung chung.

**Risk scoring:** ngưỡng MEDIUM ≥ 25 báo 3 delegate (TP = 2, FP = 1) → Precision 0,667, Recall giữ 1,0; AUC = 0,80.
Ba mức: HIGH ≥ 50 · MEDIUM ≥ 25 · LOW < 25. Hiện chưa có delegate nào đạt HIGH.

**Phân tích tấn công / né tránh:** (1) EOA-targeted qua sponsor: cả 3 authorization tới 2 delegate độc hại đều do bên thứ ba gửi;
(2) thu hồi / gắn lại delegate (rebinding); thêm ablation giả lập né bytecode.

## Cách chạy

Yêu cầu Python 3.10+.

```bash
pip install -r requirements.txt
```

**Chạy lại phần đánh giá và risk scoring từ dữ liệu có sẵn (không cần RPC):**

```bash
python evaluate_labeled.py   # baseline: Precision / Recall / F1 -> ket_qua.json
python risk_score.py         # risk scoring -> risk_scores.json, risk_scores.csv, eoa_exposure.csv
```

**Thu thập lại dữ liệu từ đầu (cần RPC của Ethereum mainnet, ví dụ Alchemy / Infura):**

```bash
# Linux / macOS
export RPC_URL="https://eth-mainnet.g.alchemy.com/v2/KEY_CUA_BAN"
# Windows PowerShell:  $env:RPC_URL = "https://eth-mainnet.g.alchemy.com/v2/KEY_CUA_BAN"

python fetch_txs.py 22500001 22501000   # -> transactions.csv
python build_contracts.py               # -> contracts.json, no_code_delegates.json
python evaluate_labeled.py
python risk_score.py
```

## Khác với paper

Paper dùng Gigahorse (decompiler) + Datalog; nhóm quét selector PUSH4 và opcode CALL nên là phép xấp xỉ nhẹ hơn.
`receive()` được suy ra bằng `eth_call` gửi 1 wei.

## Hạn chế

- Chỉ 1.000 block và 7 delegate có nhãn → các chỉ số chỉ mang tính minh hoạ, chưa đủ kết luận thống kê.
- CA-targeted và Composite không phát hiện được ca nào trong cửa sổ này.
- Trọng số risk scoring đặt tay, không fit từ nhãn; tín hiệu hành vi chỉ tính khi delegate có ≥ 3 attach.
- Delegate `0xcda3…` (nhãn lành) đứng đầu bảng điểm (41,5) vì có 27 nạn nhân chỉ qua 1 sponsor.

## Hướng phát triển

Mở rộng số block và số chain, fit trọng số từ dữ liệu có nhãn lớn hơn, dùng decompiler như paper.
