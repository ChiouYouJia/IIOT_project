"""產生 FL client 切分 (成員 B)：data/splits/fl_<partition>_v1.csv，欄位 flow_id, client。

- 只從 episode_block_v1 的 train split 切出；以 block_id 為單位分配 (同一次攻擊事件不拆開)。
- seed 42，只產生一次並 commit；5 個 model seed 共用同一份切分。已存在時不覆蓋 (除非 --force)。

用法:
    python scripts/make_fl_splits.py
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loader import SPLIT_DIR, load_raw  # noqa: E402
from src.models.federated import NUM_CLIENTS, PARTITION_SEED, PARTITIONS, block_types  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-split", default="episode_block_v1")
    ap.add_argument("--partitions", nargs="+", default=list(PARTITIONS))
    ap.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    ap.add_argument("--force", action="store_true", help="覆蓋已存在的切分檔 (正常情況不要用)")
    args = ap.parse_args()

    split = pd.read_csv(SPLIT_DIR / f"{args.base_split}.csv")
    train = split[split["split"] == "train"].reset_index(drop=True)
    labels = load_raw()["NST_M_Label"]
    btype = block_types(train, labels)

    for name in args.partitions:
        out = SPLIT_DIR / f"fl_{name}_v1.csv"
        if out.exists() and not args.force:
            print(f"{out.relative_to(ROOT)} 已存在，略過 (切分固定，不可重切)")
            continue
        client_of = PARTITIONS[name](btype, num_clients=args.num_clients, seed=PARTITION_SEED)
        part = pd.DataFrame({"flow_id": train["flow_id"], "client": train["block_id"].map(client_of).astype(int)})
        part.sort_values("flow_id").to_csv(out, index=False)

        lab = labels.loc[part["flow_id"]].to_numpy()
        print(f"\n{out.relative_to(ROOT)}  ({len(part)} train flows)")
        print(pd.crosstab(part["client"].to_numpy(), lab, rownames=["client"], colnames=["label"],
                          margins=True).to_string())


if __name__ == "__main__":
    main()
