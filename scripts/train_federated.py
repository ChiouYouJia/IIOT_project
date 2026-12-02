"""Federated Learning 實驗 (成員 B)：FL / centralized / local-only，輸出標準預測檔。

三種模式 (本地模型、optimizer、batch size 完全相同，只差資料怎麼被使用)：
    fl           各 client 在自己的資料上訓練，server 以 FedAvg / FedProx 聚合 → method fl_mlp_<strategy>_<part>
    centralized  把所有 train 資料集中訓練 (FL 的上界對照)                    → method centralized_mlp
    local        每個 client 只用自己的資料，不參與聯邦                        → method local_mlp_<part>_client<k>

選 round / epoch 一律看全域 val (detection: F1，identification: macro-F1)；test 只在最後預測一次。

用法:
    python scripts/train_federated.py --mode fl --strategy fedavg --partition non_iid_attack
    python scripts/train_federated.py --mode centralized
    python scripts/train_federated.py --mode local --partition non_iid_attack
    python scripts/train_federated.py --mode fl --strategy fedprox --partition iid --tasks identification --seeds 0
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loader import SPLIT_DIR, load_split, sort_by_time  # noqa: E402
from src.models.federated import (  # noqa: E402
    FLClient, build_local_model, n_params, predict_proba, run_federated, set_weights, train_centralized,
)
from src.utils.metrics import RESULTS_DIR, detection_metrics, identification_metrics, save_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
PART_SHORT = {"iid": "iid", "non_iid_attack": "noniid"}
HISTORY_DIR = RESULTS_DIR / "fl_history"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def method_name(args, client=None):
    arch = args.local_model
    if args.method:
        return args.method if client is None else f"{args.method}_client{client}"
    if args.mode == "centralized":
        return f"centralized_{arch}"
    part = PART_SHORT[args.partition]
    if args.mode == "local":
        return f"local_{arch}_{part}_client{client}"
    return f"fl_{arch}_{args.strategy}_{part}"


def val_score(task, y_true, proba):
    y_pred = proba.argmax(1)
    if task == "detection":
        return detection_metrics(y_true, y_pred, proba[:, 1])["f1"]
    return identification_metrics(y_true, y_pred)["macro_f1"]


def build_windows(data, window):
    """與成員 A 相同的 global causal window (只在 local_model=lstm 時使用)。回傳 flow_id -> (W, F) 的取值函式。"""
    order = sort_by_time(data["df"]).index.to_numpy()
    X = data["X_all"].loc[order].to_numpy(np.float32)
    pos = pd.Series(np.arange(len(order)), index=order)
    Xpad = np.vstack([np.zeros((window - 1, X.shape[1]), np.float32), X])
    return lambda ids: np.stack([Xpad[i:i + window] for i in pos.loc[ids].to_numpy()])


def run_one(task, seed, args, data, part_df):
    set_seed(seed)
    num_classes = 2 if task == "detection" else 6
    if args.local_model == "lstm":
        feats = build_windows(data, args.window)
    else:
        feats = lambda ids: data["X_all"].loc[ids].to_numpy(np.float32)  # noqa: E731

    X_val, y_val = feats(data["X_val"].index), data["y_val"].to_numpy()
    y_all = data["y_all"]

    def new_model():
        return build_local_model(args.local_model, data["X_all"].shape[1], num_classes,
                                 hidden=tuple(args.hidden), dropout=args.dropout, hidden_size=args.hidden[0])

    def vfn(m):
        return val_score(task, y_val, predict_proba(m, X_val))

    gen = torch.Generator().manual_seed(seed)
    model = new_model()
    common = dict(local_model=args.local_model, notes_extra="")
    runs = []  # (method, model, meta_extra, history)

    t0 = time.time()
    if args.mode == "fl":
        clients = []
        for cid in sorted(part_df["client"].unique()):
            ids = part_df.loc[part_df["client"] == cid, "flow_id"].to_numpy()
            clients.append(FLClient(cid, feats(ids), y_all.loc[ids].to_numpy(), new_model(),
                                    batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                                    generator=torch.Generator().manual_seed(seed * 100 + int(cid))))
        best_w, hist = run_federated(clients, model, args.rounds, args.local_epochs, args.strategy, args.mu,
                                     args.fraction_fit, vfn, np.random.default_rng(seed), verbose=args.verbose)
        set_weights(model, best_w)
        meta = {"partition": args.partition, "num_clients": len(clients), "rounds": args.rounds,
                "local_epochs": args.local_epochs, "strategy": args.strategy,
                "best_round": hist["best_round"],
                "notes": (f"hidden={args.hidden}, dropout={args.dropout}, Adam lr={args.lr}, "
                          f"wd={args.weight_decay}, batch={args.batch_size}, fraction_fit={args.fraction_fit}, "
                          + (f"mu={args.mu}, " if args.strategy == "fedprox" else "")
                          + f"best_round={hist['best_round']} (chosen on val), "
                          f"best_val_score={hist['best_val_score']:.6f}")}
        runs.append((method_name(args), model, meta, hist, time.time() - t0))
    elif args.mode == "centralized":
        ids = data["X_train"].index
        best_w, hist = train_centralized(model, feats(ids), y_all.loc[ids].to_numpy(), args.epochs, args.patience,
                                         args.lr, args.batch_size, vfn, args.weight_decay, gen,
                                         verbose=args.verbose)
        set_weights(model, best_w)
        meta = {"partition": "centralized", "num_clients": 1, "rounds": 0, "local_epochs": hist["best_epoch"],
                "strategy": "centralized",
                "notes": (f"hidden={args.hidden}, dropout={args.dropout}, Adam lr={args.lr}, wd={args.weight_decay}, "
                          f"batch={args.batch_size}, max_epochs={args.epochs}, patience={args.patience}, "
                          f"best_epoch={hist['best_epoch']}, best_val_score={hist['best_val_score']:.6f}")}
        runs.append((method_name(args), model, meta, hist, time.time() - t0))
    else:  # local
        for cid in sorted(part_df["client"].unique()):
            set_seed(seed)
            t1 = time.time()
            m = new_model()
            ids = part_df.loc[part_df["client"] == cid, "flow_id"].to_numpy()
            best_w, hist = train_centralized(m, feats(ids), y_all.loc[ids].to_numpy(), args.epochs, args.patience,
                                             args.lr, args.batch_size, vfn, args.weight_decay,
                                             torch.Generator().manual_seed(seed), verbose=args.verbose)
            set_weights(m, best_w)
            meta = {"partition": args.partition, "num_clients": 1, "rounds": 0, "local_epochs": hist["best_epoch"],
                    "strategy": "local_only", "client": int(cid), "n_train": int(len(ids)),
                    "notes": (f"local-only client {cid} of {args.partition}; hidden={args.hidden}, "
                              f"dropout={args.dropout}, Adam lr={args.lr}, wd={args.weight_decay}, "
                              f"batch={args.batch_size}, max_epochs={args.epochs}, patience={args.patience}, "
                              f"best_epoch={hist['best_epoch']}, best_val_score={hist['best_val_score']:.6f}")}
            runs.append((method_name(args, int(cid)), m, meta, hist, time.time() - t1))

    X_test = None
    for method, m, meta, hist, train_time in runs:
        vp = predict_proba(m, X_val)
        save_predictions(method, task, seed, data["X_val"].index, vp.argmax(1),
                         vp[:, 1] if task == "detection" else vp, split_name=args.split, part="val")
        if X_test is None:
            X_test = feats(data["X_test"].index)
        t1 = time.time()
        tp = predict_proba(m, X_test)
        infer_time = time.time() - t1
        save_predictions(
            method, task, seed, data["X_test"].index, tp.argmax(1), tp[:, 1] if task == "detection" else tp,
            meta={"member": "B", **({"detection_from": "separate"} if task == "detection" else {}),
                  "n_params": n_params(m), "train_time_s": train_time, "infer_time_s": infer_time,
                  "hardware": "cpu", "local_model": args.local_model,
                  **({"sequence": "global", "window": args.window} if args.local_model == "lstm" else {}),
                  **meta},
            split_name=args.split)
        out = HISTORY_DIR / method / args.split
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{task}_seed{seed}.json").write_text(json.dumps(hist, separators=(",", ":")))
        print(f"{method} {task} seed={seed}: best_val={hist['best_val_score']:.4f} ({train_time:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fl", "centralized", "local"], default="fl")
    ap.add_argument("--strategy", choices=["fedavg", "fedprox"], default="fedavg")
    ap.add_argument("--partition", choices=list(PART_SHORT), default="non_iid_attack")
    ap.add_argument("--tasks", nargs="+", choices=["detection", "identification"],
                    default=["detection", "identification"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--split", default="episode_block_v1")
    ap.add_argument("--method", default=None, help="覆寫自動產生的 method 名稱")
    ap.add_argument("--local-model", choices=["mlp", "lstm"], default="mlp")
    ap.add_argument("--hidden", nargs="+", type=int, default=[128, 64])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=10, help="local_model=lstm 時的窗口 (與成員 A 相同)")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--local-epochs", type=int, default=5)
    ap.add_argument("--fraction-fit", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=0.01, help="FedProx 近端項係數")
    ap.add_argument("--epochs", type=int, default=100, help="centralized / local 最多 epoch")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    part_df = None
    if args.mode != "centralized":
        part_df = pd.read_csv(SPLIT_DIR / f"fl_{args.partition}_v1.csv")
    for task in args.tasks:
        data = load_split(task=task, split_name=args.split)
        if part_df is not None and not set(part_df["flow_id"]) <= set(data["X_train"].index):
            raise ValueError("client 切分含有非 train 的 flow")
        for seed in args.seeds:
            run_one(task, seed, args, data, part_df)


if __name__ == "__main__":
    main()
