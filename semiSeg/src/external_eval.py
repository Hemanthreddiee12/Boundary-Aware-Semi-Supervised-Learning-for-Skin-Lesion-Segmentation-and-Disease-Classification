"""
Zero-Shot External Segmentation Evaluation with Perceptual-Hash (dHash) Overlap Check.

Supports:
  - ISBI 2016 Part 1 Test (379 images)
  - ISIC 2018 Task 1 Test (1,000 images)
  - PH2 (200 images)

NEVER tunes thresholds or checkpoints on external data. Uses frozen best_model.pth checkpoints.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import torch
from PIL import Image

from semiSeg.src.metrics import compute_detailed_segmentation_metrics_np
from semiSeg.src.run_phase2_suite import BASE_FEATURES, build_model
from semiSeg.src.transforms import EvalTransform


def dhash64(img_path: Path) -> int:
    img = Image.open(img_path).convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bit)
    return h


def find_external_pairs(images_dir: Path, masks_dir: Path) -> List[Dict]:
    pairs = []
    for ip in sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.bmp")) + list(images_dir.glob("*.png"))):
        stem = ip.stem
        mp = None
        for suf in ("_segmentation.png", "_Segmentation.png", "_lesion.bmp", "_lesion.png", ".png"):
            cand = masks_dir / f"{stem}{suf}"
            if cand.exists():
                mp = cand
                break
        if mp is not None:
            pairs.append({"image_id": stem, "img_path": ip, "mask_path": mp})
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Zero-shot external evaluation + dHash overlap check")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--ext-images", type=Path, required=True)
    parser.add_argument("--ext-masks", type=Path, required=True)
    parser.add_argument("--ham-images", type=Path, default=None, help="Optional HAM10000 images dir for perceptual duplicate check")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/phase2_runs"))
    parser.add_argument("--run-ids", nargs="+", default=["sup_unet_10pct_s42", "ssl_meanteacher_10pct_s42", "ssl_uamt_10pct_s42", "ssl_upc_10pct_s42", "ssl_mtbassl_v2_10pct_s42", "sup_unet_100pct_s42"])
    parser.add_argument("--out-csv", type=Path, default=Path("results/tables_v2/FINAL_EXTERNAL_VALIDATION_RESULTS.csv"))
    parser.add_argument("--img-size", type=int, default=192)
    args = parser.parse_args()

    pairs = find_external_pairs(args.ext_images, args.ext_masks)
    assert len(pairs) > 0, f"No matched external image-mask pairs found in {args.ext_images} / {args.ext_masks}"
    print(f"[External] {args.dataset_name}: {len(pairs)} matched pairs")

    # Optional exact + near-duplicate perceptual-hash check against HAM10000
    n_exact_dhash = 0
    n_near_dhash = 0
    if args.ham_images is not None and args.ham_images.exists():
        ham_items = [(hp.stem, dhash64(hp)) for hp in sorted(args.ham_images.glob("*.jpg"))]
        ham_vals = np.array([h for _, h in ham_items], dtype=np.uint64)
        ham_ids = [i for i, _ in ham_items]
        ham_exact = set(ham_vals.tolist())
        near_matches = []
        for pr in pairs:
            eh = np.uint64(dhash64(pr["img_path"]))
            is_exact = int(eh) in ham_exact
            if is_exact:
                n_exact_dhash += 1
            if len(ham_vals) > 0:
                xor = np.bitwise_xor(ham_vals, eh)
                # Fast vectorized popcount using byte lookup
                dists = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
                min_idx = int(np.argmin(dists))
                min_d = int(dists[min_idx])
                if min_d <= 6:
                    n_near_dhash += 1
                    near_matches.append({"ext_image_id": pr["image_id"], "ham_image_id": ham_ids[min_idx], "hamming_dist": min_d, "exact": is_exact})
        if near_matches:
            out_dup = args.out_csv.parent / f"ext_{args.dataset_name}_dhash_matches.csv"
            out_dup.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(near_matches).to_csv(out_dup, index=False)
        print(f"[External] dHash-64 overlap with HAM10000: exact={n_exact_dhash}/{len(pairs)}, near(<=6)={n_near_dhash}/{len(pairs)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_tf = EvalTransform((args.img_size, args.img_size))
    rows = []

    for rid in args.run_ids:
        ckpt = args.runs_dir / rid / "best_model.pth"
        cfg_p = args.runs_dir / rid / "run_config.json"
        if not ckpt.exists() or not cfg_p.exists():
            print(f"[SKIP] Missing {ckpt}")
            continue
        cfg = json.loads(cfg_p.read_text())
        model = build_model(cfg["arch"], cfg.get("features", BASE_FEATURES)).to(device)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()

        m_rows = []
        with torch.no_grad():
            for pr in pairs:
                img = Image.open(pr["img_path"]).convert("RGB")
                mask = Image.open(pr["mask_path"]).convert("L")
                xt, yt = val_tf(img, mask)
                out = model(xt.unsqueeze(0).to(device))
                s_log = out[0] if isinstance(out, tuple) else out
                prob = torch.sigmoid(s_log).cpu().numpy()[0, 0]
                gt = yt.numpy()[0] > 0.5
                dm = compute_detailed_segmentation_metrics_np(prob, gt)
                dm["image_id"] = pr["image_id"]
                m_rows.append(dm)

        df_m = pd.DataFrame(m_rows)
        per_img_out = args.out_csv.parent / f"ext_{args.dataset_name}_{rid}_per_image.csv"
        per_img_out.parent.mkdir(parents=True, exist_ok=True)
        df_m.to_csv(per_img_out, index=False)

        row = {
            "dataset": args.dataset_name, "run_id": rid, "method": cfg["method"],
            "method_provenance": cfg.get("method_provenance", ""), "arch": cfg["arch"],
            "n_images": len(df_m), "exact_dhash_overlap_ham": n_exact_dhash, "near_dhash_le6_overlap_ham": n_near_dhash,
            "dice_mean": float(df_m["dice"].mean()), "dice_std": float(df_m["dice"].std()),
            "iou_mean": float(df_m["iou"].mean()), "bf1_2px_mean": float(df_m["bf1_2px"].mean()),
            "hd95_px_mean": float(df_m["hd95_px"].replace([np.inf, -np.inf], np.nan).mean()),
            "assd_px_mean": float(df_m["assd_px"].replace([np.inf, -np.inf], np.nan).mean()),
            "area_ratio_mean": float(df_m["area_ratio"].mean()),
            "signed_bdisp_px_mean": float(df_m["signed_boundary_displacement_px"].replace([np.inf, -np.inf], np.nan).mean()),
        }
        rows.append(row)
        print(f"  {rid:32s} | Dice={row['dice_mean']:.4f} | IoU={row['iou_mean']:.4f} | BF1={row['bf1_2px_mean']:.4f}")

    if rows:
        new_df = pd.DataFrame(rows)
        if args.out_csv.exists():
            old_df = pd.read_csv(args.out_csv)
            comb = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=["dataset", "run_id"], keep="last")
        else:
            comb = new_df
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        comb.to_csv(args.out_csv, index=False)
        print(f"[External] Updated {args.out_csv}")


if __name__ == "__main__":
    main()
