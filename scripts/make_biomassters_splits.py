"""Write the {train,val,test}_Data_list.csv files PANGAEA's BioMassters loader expects (D15).

The official test set is the test split. The official training set is split 90/10 into
train/val with a fixed seed, since PANGAEA does not ship its lists.

    python scripts/make_biomassters_splits.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eoup.paths import DATA_ROOT

SEED = 0
VAL_FRACTION = 0.1


def main() -> None:
    root = DATA_ROOT / "biomassters"
    train_ids = pd.read_csv(root / "The_BioMassters_-_train_agbm_metadata.csv.csv")["chip_id"].astype(str)
    train_ids = np.sort(train_ids.unique())
    rng = np.random.default_rng(SEED)
    is_val = np.zeros(len(train_ids), bool)
    is_val[rng.choice(len(train_ids), int(round(VAL_FRACTION * len(train_ids))), replace=False)] = True
    test_ids = sorted(p.name.split("_")[0] for p in (root / "test_agbm").glob("*_agbm.tif"))
    if not test_ids:
        raise FileNotFoundError("extract the archives first: bash scripts/extract_biomassters.sh")
    for split, ids in [("train", train_ids[~is_val]), ("val", train_ids[is_val]), ("test", test_ids)]:
        pd.DataFrame({"chip_id": ids}).to_csv(root / f"{split}_Data_list.csv", index=False)
        print(f"{split}: {len(ids)} chips")


if __name__ == "__main__":
    main()
