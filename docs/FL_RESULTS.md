# 成員 B — Federated Learning 實驗紀錄

程式：`src/models/federated.py` (client 切分、MLP、FLClient、FedAvg / FedProx)、
`scripts/make_fl_splits.py` (產生固定 client 切分)、`scripts/train_federated.py` (訓練 + 輸出預測)。
分析：`notebooks/05_federated.ipynb`。每 round 的 val 曲線存在 `results/fl_history/<method>/`。

## 方法

- **場景**：4 個 ICS 場域 (client) 各自持有部分 train 資料，不共享原始資料，只上傳模型參數。
- **Client 切分** (`data/splits/fl_<partition>_v1.csv`，seed 42，只從 `episode_block_v1` 的 train 切出，以 `block_id` 為單位，同一次攻擊事件不拆開)：

  | partition | 說明 |
  |-----------|------|
  | `iid` | 每種 block 類型各自打散後輪流分配，每個 client 都有全部 6 類，比例接近 |
  | `non_iid_attack` | label skew：每種攻擊只給 2 個 client (ddos→0,1；ip-scan→2,3；mitm→0,2；port-scan→1,3；replay→1,2)，Normal block 平均分配。**client 0、1 沒有 ip-scan** |

  Non-IID 各 client 的攻擊 flow 數：

  | client | Normal | ddos | ip-scan | mitm | port-scan | replay |
  |---|---:|---:|---:|---:|---:|---:|
  | 0 | 3,781 | 479 | 0 | 651 | 0 | 0 |
  | 1 | 5,040 | 490 | 0 | 0 | 524 | 587 |
  | 2 | 4,408 | 0 | 48 | 644 | 0 | 587 |
  | 3 | 3,830 | 0 | 48 | 0 | 479 | 0 |

- **本地模型**：逐筆 MLP 52 → 128 → 64 → C (ReLU, dropout 0.1，約 15k 參數)。輸入 = `load_split()` 的特徵，與 RF / ANN 基線相同。
- **本地訓練**：Adam lr 1e-3、batch 256、cross-entropy；每 round 5 local epochs，4 個 client 全部參與。
- **聚合**：FedAvg = 依樣本數加權平均；FedProx = server 端相同，client loss 加上 μ/2‖w − w_global‖² (μ = 0.01)。
- **Rounds**：200；每 round 後全域模型在 **全域 val** 上評分，取 val 最佳的 round (記在 meta 的 `best_round`)。
- **對照組** (同架構、同 optimizer)：
  - `centralized_mlp`：全部 train 集中訓練，最多 100 epochs，patience 10 (early stopping 看 val)。
  - `local_mlp_<iid|noniid>_client<k>`：只用 client k 的資料訓練 (local-only)，同樣在全域 val 上 early stopping、在全域 test 上評估。
- **Detection**：另外訓練二元模型 (`detection_from = separate`)。
- **實作**：client 介面 (`get_parameters / fit / evaluate`) 與 Flower `NumPyClient` 相同，`to_flower_client()` 可直接接上 Flower server。
  實驗用 `run_federated()` 在單一行程內依序模擬，原因是 Flower 的多 client 模擬需要 Ray，而 Ray 不支援目前環境 (Windows + Python 3.14)；
  依序模擬也讓結果完全可重現。

## 第 4 週檢查：要不要做 FL-LSTM？

規則 (`EVALUATION_PROTOCOL.md` §5)：若 A 的 LSTM 在 val macro-F1 明顯勝過 ANN，第 5 週改用 FL-LSTM 當代表變體。

| method | val macro-F1 | val detection F1 |
|--------|-----:|-----:|
| `lstm_attn_global_w10_bs64_ep80` (A 的代表) | 0.8828 ± 0.0038 | 0.9899 ± 0.0006 |
| `ann_baseline` | 0.8837 ± 0.0007 | 0.9852 ± 0.0018 |

LSTM 在 val macro-F1 上 **沒有** 勝過 ANN (detection 只高 0.005)，因此 **以 FL-MLP 為代表**，第 5 週繼續做 Non-IID 分析。
`train_federated.py --local-model lstm` 保留 FL-LSTM 的程式路徑 (沿用 A 的 LSTM 架構與 global causal window)，但沒有跑正式實驗。

## 調參 (只看 val，seed 0)

| 調整 | 設定 | val | 結論 |
|------|------|----:|------|
| rounds (FedAvg, non-IID, ident.) | 50 / 100 / 200 | 0.816 / 0.839 / 0.860 | 200 round 時仍緩慢上升 → 用 200 |
| local epochs (FedAvg, non-IID, 200 rounds) | 1 / 2 / 5 | ident. 0.826 / 0.843 / **0.860**；det. 0.937 / 0.925 / **0.945** | 用 5 |
| FedProx μ (non-IID, ident., 100 rounds) | 0.01 / 0.1 / 1.0 | **0.844** / 0.824 / 0.612 | 用 0.01；μ = 1 嚴重拖慢收斂 |
| centralized MLP vs ANN (ident.) | — | 0.8834 vs 0.8837 | 本地 MLP 與論文 ANN 等價，可當 centralized 對照 |

## 代表變體 (依 val 選出)

所有 FL 變體的 val 分數 (5 seeds)：

| method | val detection F1 | val ident. macro-F1 |
|--------|-----:|-----:|
| **`fl_mlp_fedprox_iid`** | **0.9820 ± 0.0006** | **0.8812 ± 0.0009** |
| `fl_mlp_fedavg_iid` | 0.9815 ± 0.0004 | 0.8810 ± 0.0003 |
| `fl_mlp_fedprox_noniid` | 0.9728 ± 0.0032 | 0.8655 ± 0.0024 |
| `fl_mlp_fedavg_noniid` | 0.9206 ± 0.0248 | 0.8605 ± 0.0033 |

兩個任務的代表變體都是 **`fl_mlp_fedprox_iid`** (與 FedAvg-IID 的差距在雜訊內)。
在 Non-IID (較接近真實多場域) 設定下，最佳的是 `fl_mlp_fedprox_noniid`，報告中一併列出。

## Test 結果 (`scripts/evaluate.py`，5 seeds mean ± std)

### Detection

| method | F1 | PR-AUC | FPR | recall | precision |
|--------|---:|---:|---:|---:|---:|
| rf_baseline | 0.9803 ± 0.0006 | 0.9938 | 0.0082 | 0.9944 | 0.9667 |
| ann_baseline | 0.9779 ± 0.0014 | 0.9906 | 0.0061 | 0.9812 | 0.9747 |
| centralized_mlp | 0.9751 ± 0.0012 | 0.9912 | 0.0051 | 0.9715 | 0.9787 |
| **fl_mlp_fedprox_iid** | **0.9726 ± 0.0006** | 0.9923 | 0.0066 | 0.9728 | 0.9725 |
| fl_mlp_fedavg_iid | 0.9733 ± 0.0010 | 0.9865 | 0.0066 | 0.9739 | 0.9726 |
| fl_mlp_fedprox_noniid | 0.9637 ± 0.0022 | 0.9848 | 0.0055 | 0.9513 | 0.9765 |
| fl_mlp_fedavg_noniid | 0.9053 ± 0.0283 | 0.9695 | 0.0041 | 0.8423 | 0.9799 |
| local-only IID (4 clients 平均) | 0.951 | 0.968 | 0.010 | 0.944 | 0.958 |
| local-only Non-IID (4 clients 平均) | 0.773 | 0.811 | 0.008 | 0.685 | 0.947 |

### Identification

| method | macro-F1 | Normal | ddos | ip-scan | mitm | port-scan | replay |
|--------|---:|---:|---:|---:|---:|---:|---:|
| rf_baseline | 0.8801 ± 0.0003 | — | — | 0.531 | 0.903 | — | 0.923 |
| ann_baseline | 0.8693 ± 0.0019 | 0.995 | 0.948 | 0.529 | 0.922 | 0.921 | 0.900 |
| centralized_mlp | 0.8737 ± 0.0027 | 0.994 | 0.992 | 0.520 | 0.916 | 0.921 | 0.899 |
| **fl_mlp_fedprox_iid** | **0.8725 ± 0.0018** | 0.993 | 0.981 | 0.526 | 0.908 | 0.927 | 0.900 |
| fl_mlp_fedavg_iid | 0.8725 ± 0.0027 | 0.993 | 0.984 | 0.528 | 0.907 | 0.925 | 0.898 |
| fl_mlp_fedprox_noniid | 0.8539 ± 0.0036 | 0.991 | 0.975 | 0.527 | 0.880 | 0.927 | 0.823 |
| fl_mlp_fedavg_noniid | 0.8474 ± 0.0023 | 0.990 | 0.987 | 0.529 | 0.836 | 0.928 | 0.814 |
| local_mlp_iid_client0–3 | 0.753–0.845 | 0.985–0.990 | 0.959–0.985 | 0.09–0.48 | 0.883–0.896 | 0.858–0.901 | 0.742–0.840 |
| local_mlp_noniid_client0 | 0.4038 | 0.966 | 0.644 | *0.000* | 0.813 | *0.000* | *0.000* |
| local_mlp_noniid_client1 | 0.5997 | 0.964 | 0.976 | *0.000* | *0.000* | 0.847 | 0.811 |
| local_mlp_noniid_client2 | 0.4692 | 0.988 | *0.000* | 0.491 | 0.823 | *0.000* | 0.513 |
| local_mlp_noniid_client3 | 0.3475 | 0.923 | *0.000* | 0.396 | *0.000* | 0.767 | *0.000* |

斜體 = 該 client 的訓練資料中沒有這個類別。

### 效率 (meta)

| method | 參數量 | 訓練時間 (CPU，平均) | 通訊量 |
|--------|---:|---:|---:|
| centralized_mlp | 15,430 | ~50 s | 需集中全部原始資料 |
| fl_mlp_* | 15,430 | ~540 s (8 個實驗並行，200 rounds) | 200 rounds × 4 clients × 上傳 + 下載 ≈ 99 MB (float32) |

## 分析

1. **Federated ≈ centralized (IID)**：FL-MLP (IID) 與同架構 centralized MLP 的差距在 identification 只有 0.001 (macro-F1 0.8725 vs 0.8737)，detection 0.002，
   與 ANN 基線也在同一水準。這呼應原作者 (Dehlaghi-Ghadim et al., ICMLA 2023) 的結論：聯邦模型可以達到集中式的表現。
2. **Federated ≫ local-only**：IID 下單一 client 只有 1/4 資料，macro-F1 掉到 0.75–0.85、ip-scan 掉到 0.09–0.48；
   Non-IID 下 local-only 對沒看過的攻擊 F1 = 0，macro-F1 只剩 0.35–0.60。FL 讓每個場域都能偵測自己從未遇過的攻擊。
3. **Non-IID 的代價**：label skew 讓 FL macro-F1 下降約 0.02 (0.873 → 0.854)，主要損失在 **mitm (0.91 → 0.84–0.88) 與 replay (0.90 → 0.82)**。
   這兩類本來就最容易互相混淆，而 Non-IID 下 mitm 與 replay 的資料分散在不同 client 組合 (只有 client 2 同時擁有兩者)，聚合時決策邊界被拉扯。
   **ip-scan 不受影響** (0.527–0.529)：雖然 client 0、1 沒有 ip-scan，聚合後的全域模型仍保有 client 2、3 學到的知識。
4. **FedProx 在 Non-IID 下明顯有幫助**：detection F1 0.905 ± 0.028 → 0.964 ± 0.002 (FedAvg 的全域模型在 round 間大幅擺盪，recall 只有 0.84)，
   identification macro-F1 0.847 → 0.854、mitm 0.836 → 0.880。IID 下兩者沒有差別 (符合預期：client drift 只在資料異質時出現)。
5. **收斂速度**：IID 約 100–150 rounds 就接近 centralized；Non-IID 到 200 rounds 仍在緩慢上升，且 val 曲線震盪明顯 (見 notebook §3)。
6. **ip-scan 仍是瓶頸**：所有逐筆 MLP (centralized / FL / ANN / RF) 的 ip-scan F1 都卡在約 0.53。ip-scan 是 ARP flow，逐筆特徵與正常 ARP 幾乎無法區分，
   需要上下文 (A 的 LSTM 0.61、C 的 GNN 0.95)。這是本地模型架構的限制，不是聯邦學習造成的。

## 限制與後續

- 只模擬 4 個 client、全部參與每一 round；沒有模擬 client 掉線 (`--fraction-fit` 已支援部分參與)、通訊延遲或差分隱私 (Opacus)。
- 由於 LSTM 沒有在 val 上勝過 ANN，FL-LSTM 沒有跑正式實驗；若之後 A 的 LSTM 變體在 val 上明顯較好，可直接用 `--local-model lstm --window 10 --batch-size 64` 執行。
- C 的結果顯示上下文特徵 (同時間窗口的其他 flow) 是 ip-scan 改善的關鍵；把窗口聚合特徵加進 FL 的本地模型是最可能讓 FL 也提升 ip-scan 的方向。

## 重現

```bash
python scripts/make_fl_splits.py        # 切分已 commit，已存在時不會覆蓋
python scripts/train_federated.py --mode centralized
python scripts/train_federated.py --mode local --partition iid
python scripts/train_federated.py --mode local --partition non_iid_attack
for s in fedavg fedprox; do for p in iid non_iid_attack; do
  python scripts/train_federated.py --mode fl --strategy $s --partition $p
done; done
python scripts/evaluate.py
```
