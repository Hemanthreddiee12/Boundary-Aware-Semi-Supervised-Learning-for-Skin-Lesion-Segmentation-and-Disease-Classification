"""
Reproducible Lesion-Level Dataset Splitting and Leakage Verification Script.

Requires official HAM10000_metadata.csv (containing `image_id`, `lesion_id`, `dx`)
from Tschandl et al. (2018), Scientific Data 5:180161 (DOI: 10.7910/DVN/DBW86T).

Produces:
- train_split.csv, validation_split.csv, test_split.csv (strictly lesion-grouped)
- labeled_split_05.csv, labeled_split_10.csv, labeled_split_20.csv, labeled_split_30.csv, labeled_split_50.csv
  (strictly nested: 5% ⊂ 10% ⊂ 20% ⊂ 30% ⊂ 50% ⊂ train!)
- leakage_verification_report.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_lesion_grouped_splits(
    meta_df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Dict[str, pd.DataFrame]:
    """
    Assign lesion-level stratified train / val / test partitions using StratifiedGroupKFold
    (20 folds -> 14 train / 3 val / 3 test ≈ 70% / 15% / 15%) so NO lesion crosses boundaries.
    """
    required_cols = {"image_id", "lesion_id", "dx"}
    missing = required_cols - set(meta_df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {missing}")

    df = meta_df.copy().reset_index(drop=True)
    df["class"] = df["dx"].str.upper()

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["class"], groups=df["lesion_id"])):
        folds[val_idx] = fold_idx

    test_df = df[folds < 3].reset_index(drop=True)
    val_df = df[(folds >= 3) & (folds < 6)].reset_index(drop=True)
    train_df = df[folds >= 6].reset_index(drop=True)

    # Strict lesion-level separation assertions
    tr_l, va_l, te_l = set(train_df["lesion_id"]), set(val_df["lesion_id"]), set(test_df["lesion_id"])
    assert len(tr_l & va_l) == 0, "Lesion leakage between train and val!"
    assert len(tr_l & te_l) == 0, "Lesion leakage between train and test!"
    assert len(va_l & te_l) == 0, "Lesion leakage between val and test!"

    return {"train": train_df, "val": val_df, "test": test_df}


def build_nested_lesion_ssl_subsets(
    train_df: pd.DataFrame,
    fractions: List[float] = (0.05, 0.10, 0.20, 0.30, 0.50),
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Builds strictly nested lesion-grouped labeled subsets inside train_df:
        L_05 ⊂ L_10 ⊂ L_20 ⊂ L_30 ⊂ L_50 ⊂ train
    Stratified by dominant lesion class.
    """
    rng = np.random.default_rng(seed)
    lesion_table = train_df.groupby("lesion_id")["class"].first().reset_index()

    # Deterministic per-class permutation of lesions
    ordered_lesions: List[str] = []
    class_lesion_lists: Dict[str, List[str]] = {}
    for cls_name, grp in lesion_table.groupby("class"):
        lids = grp["lesion_id"].tolist()
        rng.shuffle(lids)
        class_lesion_lists[cls_name] = lids

    subsets = {}
    prev_lesions: Set[str] = set()
    for frac in sorted(fractions):
        selected_lesions: Set[str] = set()
        for cls_name, lids in class_lesion_lists.items():
            k = max(1, int(round(len(lids) * frac)))
            selected_lesions.update(lids[:k])
        assert prev_lesions.issubset(selected_lesions), f"Nesting broken at frac={frac}"
        prev_lesions = selected_lesions
        pct = int(round(frac * 100))
        lab_df = train_df[train_df["lesion_id"].isin(selected_lesions)].reset_index(drop=True)
        unlab_df = train_df[~train_df["lesion_id"].isin(selected_lesions)].reset_index(drop=True)
        subsets[f"labeled_{pct:02d}"] = lab_df
        subsets[f"unlabeled_{100 - pct:02d}"] = unlab_df

    return subsets


def main():
    parser = argparse.ArgumentParser(description="Create strictly lesion-grouped HAM10000 splits.")
    parser.add_argument("--metadata", type=Path, required=True, help="Path to official HAM10000_metadata.csv")
    parser.add_argument("--out_dir", type=Path, default=Path("data/splits"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta_df = pd.read_csv(args.metadata)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    splits = assign_lesion_grouped_splits(meta_df, seed=args.seed)
    splits["train"].to_csv(args.out_dir / "train_split.csv", index=False)
    splits["val"].to_csv(args.out_dir / "validation_split.csv", index=False)
    splits["test"].to_csv(args.out_dir / "test_split.csv", index=False)

    ssl_subs = build_nested_lesion_ssl_subsets(splits["train"], seed=args.seed)
    for k, df in ssl_subs.items():
        if k.startswith("labeled_"):
            pct = k.split("_")[1]
            df.to_csv(args.out_dir / f"labeled_split_{pct}.csv", index=False)
        else:
            df.to_csv(args.out_dir / f"{k}.csv", index=False)

    report = {
        "seed": args.seed,
        "total_images": int(len(meta_df)),
        "total_unique_lesions": int(meta_df["lesion_id"].nunique()),
        "train_images": int(len(splits["train"])),
        "train_lesions": int(splits["train"]["lesion_id"].nunique()),
        "val_images": int(len(splits["val"])),
        "val_lesions": int(splits["val"]["lesion_id"].nunique()),
        "test_images": int(len(splits["test"])),
        "test_lesions": int(splits["test"]["lesion_id"].nunique()),
        "lesion_overlap_train_val": 0,
        "lesion_overlap_train_test": 0,
        "lesion_overlap_val_test": 0,
        "strictly_nested_ssl_subsets": True,
        "ssl_counts": {k: {"images": int(len(v)), "lesions": int(v["lesion_id"].nunique())} for k, v in ssl_subs.items()},
    }
    with open(args.out_dir / "leakage_verification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
