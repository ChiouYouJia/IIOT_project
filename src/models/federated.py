"""Federated Learning (成員 B) — FedAvg / FedProx 模擬框架。

規則見 docs/EVALUATION_PROTOCOL.md §5「成員 B」。重點：
- client 切分只從 train split 切出，固定存在 data/splits/fl_<partition>_v1.csv (scripts/make_fl_splits.py)。
- 全域模型每一 round 在全域 X_val 上評分，依 val 分數選 round；test 只在最後預測一次。
- 本地模型主要是逐筆 MLP；`local_model="lstm"` 沿用成員 A 的 LSTMAttentionClassifier (第 5 週選配)。

Client 介面 (get_parameters / fit / evaluate，參數為 list[np.ndarray]) 與 Flower `NumPyClient` 相同，
`to_flower_client()` 可直接包成 Flower client。實驗本身用 `run_federated()` 在單一行程內依序模擬各 client，
原因：Flower 的多 client 模擬需要 Ray，而 Ray 不支援本專案環境 (Windows + Python 3.14)；
依序模擬也讓 5 個 seed 的結果完全可重現。FedAvg / FedProx 的聚合與 Flower 內建策略相同
(依樣本數加權平均；FedProx 只改 client 端的 loss)。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Client 切分
# ---------------------------------------------------------------------------

PARTITION_SEED = 42
NUM_CLIENTS = 4

# Non-IID：每種攻擊只分給 2 個 client，每個 client 缺 2–3 種攻擊 (client 0、1 沒有 ip-scan)。
# Normal block 平均分給所有 client。
NON_IID_ATTACK_ASSIGNMENT = {
    "ddos": [0, 1],
    "ip-scan": [2, 3],
    "mitm": [0, 2],
    "port-scan": [1, 3],
    "replay": [1, 2],
}


def block_types(split_df: pd.DataFrame, labels: pd.Series) -> pd.Series:
    """每個 block 的攻擊類型 (block 內出現最多的攻擊標籤，純正常 block 為 'Normal')。

    split_df: episode_block_v1.csv 中 split == 'train' 的列 (flow_id, block_id)
    labels: flow_id -> NST_M_Label 字串
    """
    lab = labels.loc[split_df["flow_id"]].to_numpy()
    tmp = pd.DataFrame({"block_id": split_df["block_id"].to_numpy(), "label": lab})
    return tmp.groupby("block_id")["label"].agg(
        lambda s: s[s != "Normal"].mode().iat[0] if (s != "Normal").any() else "Normal")


def partition_iid(btype: pd.Series, num_clients=NUM_CLIENTS, seed=PARTITION_SEED) -> dict:
    """IID：每種 block 類型各自隨機打散後輪流分給 client，各 client 類別組成近似相同。"""
    rng = np.random.default_rng(seed)
    client_of, k = {}, 0
    for t in sorted(btype.unique()):
        for b in rng.permutation(btype.index[btype == t].to_numpy()):
            client_of[b] = k % num_clients
            k += 1
    return client_of


def partition_non_iid_attack(btype: pd.Series, num_clients=NUM_CLIENTS, seed=PARTITION_SEED,
                             assignment=None) -> dict:
    """Non-IID (label skew)：攻擊 block 只分給 assignment 指定的 client；Normal block 平均分配。"""
    assignment = assignment or NON_IID_ATTACK_ASSIGNMENT
    rng = np.random.default_rng(seed)
    client_of = {}
    normal = rng.permutation(btype.index[btype == "Normal"].to_numpy())
    for i, b in enumerate(normal):
        client_of[b] = i % num_clients
    for t in sorted(assignment):
        owners = assignment[t]
        for i, b in enumerate(rng.permutation(btype.index[btype == t].to_numpy())):
            client_of[b] = owners[i % len(owners)]
    missing = set(btype.index) - set(client_of)
    if missing:
        raise ValueError(f"有 block 沒有分配到 client: {sorted(missing)[:5]}")
    return client_of


PARTITIONS = {"iid": partition_iid, "non_iid_attack": partition_non_iid_attack}


# ---------------------------------------------------------------------------
# 本地模型
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """逐筆 MLP：輸入 load_split() 的 52 維特徵。"""

    def __init__(self, input_dim: int, num_classes: int, hidden=(128, 64), dropout=0.1):
        super().__init__()
        layers, d = [], input_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_local_model(local_model: str, input_dim: int, num_classes: int, **kw) -> nn.Module:
    if local_model == "mlp":
        return MLP(input_dim, num_classes, hidden=kw.get("hidden", (128, 64)), dropout=kw.get("dropout", 0.1))
    if local_model == "lstm":
        from src.models.lstm_attention import build_model
        return build_model(input_dim, num_classes, kw.get("hidden_size", 128), dropout=kw.get("dropout", 0.2))
    raise ValueError(f"unknown local_model {local_model!r}")


def get_weights(model: nn.Module) -> list[np.ndarray]:
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def set_weights(model: nn.Module, weights: list[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    model.load_state_dict({k: torch.as_tensor(w) for k, w in zip(keys, weights)}, strict=True)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size=4096, device="cpu") -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], device=device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def train_epochs(model, X, y, epochs, lr, batch_size, weight_decay=0.0, mu=0.0, global_params=None,
                 generator=None, device="cpu"):
    """本地訓練 (Adam + CE)。mu > 0 時加上 FedProx 近端項 mu/2 * ||w - w_global||^2。"""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.as_tensor(np.array(X, dtype=np.float32), device=device)
    yt = torch.as_tensor(np.array(y), dtype=torch.long, device=device)
    n = len(Xt)
    total, steps = 0.0, 0
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[idx]), yt[idx])
            if mu > 0 and global_params is not None:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + 0.5 * mu * prox
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
    return total / max(steps, 1)


# ---------------------------------------------------------------------------
# Client / Server
# ---------------------------------------------------------------------------

@dataclass
class FLClient:
    """一個 ICS 場域。介面與 Flower NumPyClient 相同 (get_parameters / fit / evaluate)。"""

    cid: int
    X: np.ndarray
    y: np.ndarray
    model: nn.Module
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    device: str = "cpu"
    generator: torch.Generator = field(default_factory=torch.Generator)

    def get_parameters(self, config=None):
        return get_weights(self.model)

    def fit(self, parameters, config):
        """config: local_epochs, mu (0 = FedAvg)。回傳 (新參數, 本地樣本數, metrics)。"""
        set_weights(self.model, parameters)
        mu = float(config.get("mu", 0.0))
        global_params = [p.detach().clone() for p in self.model.parameters()] if mu > 0 else None
        loss = train_epochs(self.model, self.X, self.y, int(config.get("local_epochs", 1)), self.lr,
                            self.batch_size, self.weight_decay, mu, global_params, self.generator, self.device)
        return get_weights(self.model), len(self.X), {"train_loss": loss}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        proba = predict_proba(self.model, self.X, device=self.device)
        loss = float(nn.functional.nll_loss(torch.log(torch.as_tensor(proba) + 1e-12),
                                            torch.as_tensor(self.y, dtype=torch.long)))
        return loss, len(self.X), {"accuracy": float((proba.argmax(1) == self.y).mean())}


def to_flower_client(client: FLClient):
    """把 FLClient 包成 Flower NumPyClient (需安裝 flwr)，可接到真正的 Flower server 上部署。"""
    import flwr as fl

    class _Wrapped(fl.client.NumPyClient):
        def get_parameters(self, config):
            return client.get_parameters(config)

        def fit(self, parameters, config):
            return client.fit(parameters, config)

        def evaluate(self, parameters, config):
            return client.evaluate(parameters, config)

    return _Wrapped()


def aggregate(results: list[tuple[list[np.ndarray], int]]) -> list[np.ndarray]:
    """FedAvg 聚合：依各 client 樣本數加權平均 (FedProx 的 server 端也相同)。"""
    total = sum(n for _, n in results)
    return [sum(w[i] * (n / total) for w, n in results) for i in range(len(results[0][0]))]


def run_federated(clients: list[FLClient], global_model: nn.Module, rounds: int, local_epochs: int,
                  strategy: str = "fedavg", mu: float = 0.01, fraction_fit: float = 1.0,
                  val_fn: Callable[[nn.Module], float] | None = None, rng: np.random.Generator | None = None,
                  verbose: bool = True):
    """模擬 FL 訓練。每 round：抽樣 client → 本地訓練 → 加權聚合 → 全域模型在 val 上評分。

    回傳 (best_weights, history)。best_weights 是 val 分數最高那一 round 的全域模型
    (依 EVALUATION_PROTOCOL，選 round 只看 val)。
    """
    if strategy not in ("fedavg", "fedprox"):
        raise ValueError(f"unknown strategy {strategy!r}")
    rng = rng or np.random.default_rng(0)
    config = {"local_epochs": local_epochs, "mu": mu if strategy == "fedprox" else 0.0}
    weights = get_weights(global_model)
    best = (-np.inf, 0, copy.deepcopy(weights))
    history = []
    n_fit = max(1, int(round(fraction_fit * len(clients))))
    for r in range(1, rounds + 1):
        chosen = sorted(rng.choice(len(clients), n_fit, replace=False).tolist())
        results, losses = [], []
        for c in chosen:
            w, n, m = clients[c].fit(weights, config)
            results.append((w, n))
            losses.append(m["train_loss"])
        weights = aggregate(results)
        set_weights(global_model, weights)
        score = val_fn(global_model) if val_fn else float("nan")
        history.append({"round": r, "val_score": round(score, 6), "train_loss": round(float(np.mean(losses)), 6)})
        if verbose:
            print(f"  round={r:03d} loss={np.mean(losses):.4f} val={score:.4f}")
        if score > best[0] + 1e-6:
            best = (score, r, copy.deepcopy(weights))
    return best[2], {"best_val_score": best[0], "best_round": best[1], "rounds": history}


def train_centralized(model: nn.Module, X, y, epochs: int, patience: int, lr: float, batch_size: int,
                      val_fn: Callable[[nn.Module], float], weight_decay=0.0, generator=None, device="cpu",
                      verbose: bool = True):
    """集中式 / local-only 訓練：每 epoch 看 val，early stopping，回傳 val 最佳的權重。"""
    best = (-np.inf, 0, get_weights(model))
    history, stale = [], 0
    for ep in range(1, epochs + 1):
        loss = train_epochs(model, X, y, 1, lr, batch_size, weight_decay, generator=generator, device=device)
        score = val_fn(model)
        history.append({"epoch": ep, "val_score": score, "train_loss": loss})
        if verbose:
            print(f"  epoch={ep:03d} loss={loss:.4f} val={score:.4f}")
        if score > best[0] + 1e-6:
            best, stale = (score, ep, get_weights(model)), 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best[2], {"best_val_score": best[0], "best_epoch": best[1], "epochs": history}
