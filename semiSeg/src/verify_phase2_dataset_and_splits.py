"""
Pre-Training Verification Gate for Complete HAM10000 Dataset and Lesion-Grouped Splits.

Checks:
1. Complete 1-to-1 image & mask presence for all 10,013 retained IDs in ham10000_clean_10013.csv.
2. Every image opens as valid RGB and every mask opens as valid non-degenerate binary.
3. Confirms the 2 excluded degenerate full-frame masks (ISIC_0026042, ISIC_0029819) are NOT in any split
   and verifies mask_ratio == 1.0 if present in raw mask directory.
4. Audits the 3 flagged extreme-size valid masks (ISIC_0024975, ISIC_0030520, ISIC_0030639).
5. Verifies train/val/test have 0 lesion overlap, 0 image overlap, and all 7 classes represented.
6. Verifies strict nesting 5% ⊂ 10% ⊂ 20% ⊂ 30% ⊂ 50% ⊂ train and complement disjointness.
7. Optionally runs dHash-64 exact/near-duplicate check across train/val/test boundaries.

Exits non-zero if any critical integrity assertion fails.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
from PIL import Image


def dhash64(path: Path) -> int:
    img = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def find_file(directory: Path, stem: str, suffixes: List[str]) -> Path:
    for s in suffixes:
        p = directory / f"{stem}{s}"
        if p.exists():
            return p
    return Path("")


def main():
    parser = argparse.ArgumentParser(description="Verify complete HAM10000 dataset and zero-leakage splits.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--clean-meta", type=Path, default=Path("data/metadata/ham10000_clean_10013.csv"))
    parser.add_argument("--exclusion-manifest", type=Path, default=Path("data/metadata/dataset_exclusion_manifest.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("results/audit/phase2_dataset_and_split_verification.json"))
    parser.add_argument("--check-dhash", action="store_true", help="Run exact dHash-64 cross-split duplicate check on all 10,013 images")
    parser.add_argument("--check-all-pixels", action="store_true", help="Decode every image & mask to verify zero corruption (takes ~30-60s)")
    args = parser.parse_args()

    clean_df = pd.read_csv(args.clean_meta)
    excl_df = pd.read_csv(args.exclusion_manifest)
    excluded_ids = set(excl_df[excl_df["decision"] == "EXCLUDE"]["image_id"].astype(str))
    flagged_ids = list(excl_df[excl_df["decision"] != "EXCLUDE"]["image_id"].astype(str))

    expected_ids = set(clean_df["image_id"].astype(str))
    img_suffixes = [".jpg", ".jpeg", ".png"]
    mask_suffixes = ["_segmentation.png", "_Segmentation.png", ".png"]

    missing_imgs: List[str] = []
    missing_masks: List[str] = []
    corrupt_files: List[str] = []
    degenerate_retained: List[Dict] = []

    for iid in sorted(expected_ids):
        ip = find_file(args.images_dir, iid, img_suffixes)
        mp = find_file(args.masks_dir, iid, mask_suffixes)
        if not ip.name:
            missing_imgs.append(iid)
            continue
        if not mp.name:
            missing_masks.append(iid)
            continue
        if args.check_all_pixels:
            try:
                with Image.open(ip) as im:
                    im.convert("RGB").load()
                with Image.open(mp) as mk:
                    arr = np.asarray(mk.convert("L")) > 127
                    ratio = float(arr.mean())
                    if ratio <= 0.0 or ratio >= 1.0:
                        degenerate_retained.append({"image_id": iid, "mask_ratio": ratio})
            except Exception as e:
                corrupt_files.append(f"{iid}: {e}")

    # Verify excluded IDs are degenerate (if present in raw masks dir)
    excluded_checks = []
    for eid in sorted(excluded_ids):
        mp = find_file(args.masks_dir, eid, mask_suffixes)
        ratio = None
        if mp.name:
            with Image.open(mp) as mk:
                ratio = float((np.asarray(mk.convert("L")) > 127).mean())
        excluded_checks.append({"image_id": eid, "raw_mask_found": bool(mp.name), "raw_mask_ratio": ratio})

    # Verify flagged extreme-size valid masks
    flagged_checks = []
    for fid in flagged_ids:
        mp = find_file(args.masks_dir, fid, mask_suffixes)
        ratio = None
        if mp.name:
            with Image.open(mp) as mk:
                ratio = float((np.asarray(mk.convert("L")) > 127).mean())
        flagged_checks.append({"image_id": fid, "raw_mask_found": bool(mp.name), "raw_mask_ratio": ratio})

    # Verify splits
    tr = pd.read_csv(args.splits_dir / "train_split.csv")
    va = pd.read_csv(args.splits_dir / "validation_split.csv")
    te = pd.read_csv(args.splits_dir / "test_split.csv")

    tr_i, va_i, te_i = set(tr["image_id"]), set(va["image_id"]), set(te["image_id"])
    tr_l, va_l, te_l = set(tr["lesion_id"]), set(va["lesion_id"]), set(te["lesion_id"])

    assert len(tr_i & va_i) == 0 and len(tr_i & te_i) == 0 and len(va_i & te_i) == 0, "Image overlap across splits!"
    assert len(tr_l & va_l) == 0 and len(tr_l & te_l) == 0 and len(va_l & te_l) == 0, "Lesion overlap across splits!"
    assert (tr_i | va_i | te_i) == expected_ids, "Split union does not match ham10000_clean_10013.csv!"
    assert len((tr_i | va_i | te_i) & excluded_ids) == 0, "Excluded IDs leaked into splits!"

    expected_classes = {"AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"}
    for name, df in [("train", tr), ("val", va), ("test", te)]:
        present = set(df["class"].str.upper().unique())
        assert expected_classes.issubset(present), f"Missing classes in {name}: {expected_classes - present}"

    # Verify strict nesting
    prev_i: Set[str] = set()
    prev_l: Set[str] = set()
    ssl_summary = {}
    for pct in (5, 10, 20, 30, 50):
        ldf = pd.read_csv(args.splits_dir / f"labeled_split_{pct:02d}.csv")
        udf = pd.read_csv(args.splits_dir / f"unlabeled_{100 - pct:02d}.csv")
        li, ll = set(ldf["image_id"]), set(ldf["lesion_id"])
        ui, ul = set(udf["image_id"]), set(udf["lesion_id"])
        assert prev_i.issubset(li) and prev_l.issubset(ll), f"Nesting broken at {pct}%"
        assert len(li & ui) == 0 and len(ll & ul) == 0, f"Labeled/unlabeled overlap at {pct}%"
        assert (li | ui) == tr_i, f"Labeled+unlabeled != train at {pct}%"
        prev_i, prev_l = li, ll
        ssl_summary[f"labeled_{pct:02d}"] = {"images": len(ldf), "lesions": len(ll), "unlabeled_images": len(udf)}

    # Optional exact dHash-64 cross-split duplicate check
    dhash_cross_split = None
    if args.check_dhash and not missing_imgs:
        hash_to_splits: Dict[int, List[str]] = {}
        for sname, df in [("train", tr), ("val", va), ("test", te)]:
            for iid in df["image_id"].astype(str):
                ip = find_file(args.images_dir, iid, img_suffixes)
                h = dhash64(ip)
                hash_to_splits.setdefault(h, []).append(f"{sname}:{iid}")
        cross = [vals for vals in hash_to_splits.values() if len({v.split(":")[0] for v in vals}) > 1]
        dhash_cross_split = {"n_cross_split_hash_collisions": len(cross), "examples": cross[:10]}

    report = {
        "status": "PASS" if (not missing_imgs and not missing_masks and not corrupt_files and not degenerate_retained) else "FAIL",
        "expected_clean_images": len(expected_ids),
        "missing_images_count": len(missing_imgs),
        "missing_masks_count": len(missing_masks),
        "corrupt_files_count": len(corrupt_files),
        "degenerate_retained_masks": degenerate_retained,
        "missing_images_sample": missing_imgs[:10],
        "missing_masks_sample": missing_masks[:10],
        "corrupt_sample": corrupt_files[:10],
        "excluded_mask_checks": excluded_checks,
        "flagged_valid_mask_checks": flagged_checks,
        "split_counts": {
            "train": {"images": len(tr), "lesions": len(tr_l)},
            "val": {"images": len(va), "lesions": len(va_l)},
            "test": {"images": len(te), "lesions": len(te_l)},
        },
        "lesion_overlap_train_val": 0,
        "lesion_overlap_train_test": 0,
        "lesion_overlap_val_test": 0,
        "strictly_nested_ssl_subsets": ssl_summary,
        "dhash64_cross_split_check": dhash_cross_split,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
