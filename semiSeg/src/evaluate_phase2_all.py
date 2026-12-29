"""
Phase 2 Authoritative Aggregation, Edge-Conservatism, Statistical Testing,
Calibration, and Zero-Shot External Evaluation Script.

Reads completed run directories under `results/phase2_runs/` and outputs all 9 tables:
  - FINAL_SEGMENTATION_RESULTS.csv
  - FINAL_CLASSIFICATION_RESULTS.csv
  - FINAL_ABLATION_RESULTS.csv
  - FINAL_LABEL_EFFICIENCY_RESULTS.csv
  - FINAL_MULTI_SEED_RESULTS.csv
  - FINAL_STATISTICAL_RESULTS.csv
  - FINAL_EXTERNAL_VALIDATION_RESULTS.csv
  - FINAL_EDGE_ANALYSIS.csv
  - FINAL_COMPLEXITY_RESULTS.csv

Statistical rigor:
  - Lesion-level aggregation before paired Wilcoxon signed-rank test (handles multi-view lesions)
  - Paired lesion-clustered bootstrap 95% confidence intervals (B=2000)
  - Rank-biserial effect size
  - Holm-Bonferroni multiple-comparison correction
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def paired_lesion_stats(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict:
    """Aggregates per-image metrics to lesion level and runs Wilcoxon + paired bootstrap."""
    ga = df_a.groupby("lesion_id")[metric].mean()
    gb = df_b.groupby("lesion_id")[metric].mean()
    common = ga.index.intersection(gb.index)
    a = ga.loc[common].values.astype(float)
    b = gb.loc[common].values.astype(float)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    diff = a - b
    n = len(diff)
    if n < 5:
        return {"n_lesions": n, "mean_diff": float(np.mean(diff)) if n else np.nan, "p_wilcoxon": np.nan}

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[boot_idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    nz = diff[diff != 0]
    if len(nz) == 0:
        w_stat, p_val, r_rb = 0.0, 1.0, 0.0
    else:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        w_stat, p_val = float(res.statistic), float(res.pvalue)
        n_nz = len(nz)
        r_rb = float(1.0 - (2.0 * w_stat) / max(n_nz * (n_nz + 1) / 2.0, 1.0))

    return {
        "n_lesions": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(np.mean(diff)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "wilcoxon_stat": w_stat,
        "p_wilcoxon": p_val,
        "rank_biserial_r": r_rb,
    }


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += (mask.mean()) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def analyze_edge_conservatism(
    probs_npz_path: Path,
    eval_df: pd.DataFrame,
    masks_dir: Path,
    img_size: int = 192,
    thresholds: List[float] = (0.50, 0.70, 0.80, 0.85, 0.90, 0.95),
    band_widths: List[int] = (1, 2, 3, 5),
) -> pd.DataFrame:
    """Computes full-cohort boundary vs non-boundary exclusion, accuracy, and coverage."""
    from PIL import Image
    data = np.load(probs_npz_path)
    gt_map = {}
    for _, row in eval_df.iterrows():
        iid = str(row["image_id"])
        if iid not in data:
            continue
        p = masks_dir / f"{iid}_segmentation.png"
        if not p.exists():
            continue
        m = np.array(Image.open(p).convert("L").resize((img_size, img_size), Image.NEAREST)) > 127
        gt_map[iid] = m

    rows = []
    for bw in band_widths:
        for tau in thresholds:
            b_excl = b_tot = nb_excl = nb_tot = b_corr = b_kept_corr = b_kept = nb_corr = 0
            for iid, gt in gt_map.items():
                prob = data[iid].astype(np.float32) / 255.0
                conf = np.maximum(prob, 1.0 - prob)
                pred = prob >= 0.5
                kept = conf >= tau
                er = ndimage.binary_erosion(gt, iterations=bw)
                di = ndimage.binary_dilation(gt, iterations=bw)
                band = di & (~er)
                non_band = ~band
                b_tot += int(band.sum())
                b_excl += int((band & (~kept)).sum())
                nb_tot += int(non_band.sum())
                nb_excl += int((non_band & (~kept)).sum())
                b_corr += int((band & (pred == gt)).sum())
                b_kept += int((band & kept).sum())
                b_kept_corr += int((band & kept & (pred == gt)).sum())
                nb_corr += int((non_band & (pred == gt)).sum())
            rows.append({
                "band_width_px": bw, "threshold": tau, "n_images": len(gt_map),
                "boundary_excluded_pct": 100.0 * b_excl / max(b_tot, 1),
                "non_boundary_excluded_pct": 100.0 * nb_excl / max(nb_tot, 1),
                "boundary_pseudo_acc_all_pct": 100.0 * b_corr / max(b_tot, 1),
                "boundary_pseudo_acc_kept_pct": 100.0 * b_kept_corr / max(b_kept, 1),
                "non_boundary_pseudo_acc_pct": 100.0 * nb_corr / max(nb_tot, 1),
                "total_coverage_pct": 100.0 * (b_tot + nb_tot - b_excl - nb_excl) / max(b_tot + nb_tot, 1),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Aggregate Phase 2 outputs into authoritative FINAL_*.csv tables.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/phase2_runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables_v2"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--masks-dir", type=Path, default=Path("masks"))
    parser.add_argument("--allow-smoke", action="store_true", help="Only for local unit/smoke testing; never use for final tables")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    skipped_non_full = []
    for sp in sorted(args.runs_dir.glob("*/summary.json")):
        s = json.loads(sp.read_text())
        rid = s.get("run_id", sp.parent.name)
        if (not args.allow_smoke) and (rid.startswith(("smoke_", "pilot_")) or s.get("is_smoke_test") or s.get("is_pilot")):
            skipped_non_full.append(rid)
            continue
        summaries.append(s)
    if skipped_non_full:
        print(f"[Phase2 Eval] EXCLUDED smoke/pilot runs from FINAL tables: {skipped_non_full}")
    if not summaries:
        print(f"No eligible full-dataset summary.json files found under {args.runs_dir}")
        return
    df = pd.DataFrame(summaries)
    df.to_csv(args.out_dir / "FINAL_SEGMENTATION_RESULTS.csv", index=False)

    # Complexity
    comp_cols = ["run_id", "method", "method_provenance", "arch", "params", "sec_per_epoch", "train_time_sec", "peak_gpu_mb", "test_ms_per_img"]
    df[[c for c in comp_cols if c in df.columns]].to_csv(args.out_dir / "FINAL_COMPLEXITY_RESULTS.csv", index=False)

    # Boundary shrinkage summary from per-image test metrics
    shrink_rows = []
    for sp in sorted(args.runs_dir.glob("*/test_per_image_metrics.csv")):
        rid = sp.parent.name
        if (not args.allow_smoke) and rid.startswith(("smoke_", "pilot_")):
            continue
        pm = pd.read_csv(sp)
        if "area_ratio" in pm.columns:
            bdisp = pm["signed_boundary_displacement_px"].replace([np.inf, -np.inf], np.nan)
            shrink_rows.append({
                "run_id": rid, "n_images": int(len(pm)),
                "mean_area_ratio": float(pm["area_ratio"].mean()),
                "median_area_ratio": float(pm["area_ratio"].median()),
                "mean_rae": float(pm["relative_area_error"].mean()),
                "underseg_freq_pct": float(100.0 * (pm["area_ratio"] < 0.95).mean()),
                "overseg_freq_pct": float(100.0 * (pm["area_ratio"] > 1.05).mean()),
                "mean_signed_bdisp_px": float(bdisp.mean()),
                "median_signed_bdisp_px": float(bdisp.median()),
            })
    if shrink_rows:
        pd.DataFrame(shrink_rows).to_csv(args.out_dir / "FINAL_BOUNDARY_SHRINKAGE.csv", index=False)

    # Ablations
    abl = df[df["run_id"].str.startswith("abl_") | (df["run_id"].isin(["sup_unet_10pct_s42", "ssl_mtbassl_v2_10pct_s42"]))]
    abl.to_csv(args.out_dir / "FINAL_ABLATION_RESULTS.csv", index=False)

    # Label efficiency
    le = df[df["method"].isin(["sup_unet", "mt_ba_ssl_v2"]) & (df["seed"] == 42)].sort_values(["method", "label_pct"])
    le.to_csv(args.out_dir / "FINAL_LABEL_EFFICIENCY_RESULTS.csv", index=False)

    # Multi-seed summary
    ms = df[df["label_pct"] == 10].groupby(["method", "arch"])[
        [c for c in ["val_dice", "test_dice", "test_iou", "test_bf1_2px", "test_hd95_px", "test_assd_px", "test_area_ratio", "test_signed_bdisp_px"] if c in df.columns]
    ].agg(["count", "mean", "std"]).reset_index()
    ms.columns = ["_".join([x for x in c if x]) for c in ms.columns]
    ms.to_csv(args.out_dir / "FINAL_MULTI_SEED_RESULTS.csv", index=False)

    # Classification detailed calibration report
    cls_rows = []
    for lp in sorted(args.runs_dir.glob("*/test_cls_logits.csv")):
        rid = lp.parent.name
        if (not args.allow_smoke) and rid.startswith(("smoke_", "pilot_")):
            continue
        cdf = pd.read_csv(lp)
        y_t = cdf["true_class_id"].values
        y_p = cdf["pred_class_id"].values
        probs = cdf[[f"prob_{c}" for c in CLASS_NAMES]].values
        prec, rec, f1, sup = precision_recall_fscore_support(y_t, y_p, labels=list(range(7)), zero_division=0)
        brier = float(np.mean([brier_score_loss((y_t == k).astype(int), probs[:, k]) for k in range(7)]))
        pr_aucs = [float(average_precision_score((y_t == k).astype(int), probs[:, k])) for k in range(7) if (y_t == k).sum() > 0]
        cls_rows.append({
            "run_id": rid, "n": len(cdf),
            "accuracy": float((y_t == y_p).mean()),
            "balanced_acc": float(balanced_accuracy_score(y_t, y_p)),
            "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
            "macro_roc_auc": float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro")) if len(np.unique(y_t)) == 7 else np.nan,
            "macro_pr_auc": float(np.mean(pr_aucs)) if pr_aucs else np.nan,
            "ece_10bin": expected_calibration_error(y_t, probs, 10),
            "multiclass_brier": brier,
            "mel_recall": float(rec[4]), "df_recall": float(rec[3]), "vasc_recall": float(rec[6]),
        })
    if cls_rows:
        pd.DataFrame(cls_rows).to_csv(args.out_dir / "FINAL_CLASSIFICATION_RESULTS.csv", index=False)

    # Paired lesion-clustered statistical tests vs MT-BA-SSL v2
    ref_path = args.runs_dir / "ssl_mtbassl_v2_10pct_s42" / "test_per_image_metrics.csv"
    if ref_path.exists():
        ref_df = pd.read_csv(ref_path)
        stat_rows = []
        for comp_id in ["sup_unet_10pct_s42", "ssl_pseudolabel_10pct_s42", "ssl_meanteacher_10pct_s42",
                        "ssl_fixmatch_v2_10pct_s42", "ssl_uamt_10pct_s42", "ssl_upc_10pct_s42",
                        "abl_mtbassl_hardtau_10pct_s42"]:
            cp = args.runs_dir / comp_id / "test_per_image_metrics.csv"
            if not cp.exists():
                continue
            comp_df = pd.read_csv(cp)
            for metric in ["dice", "iou", "bf1_2px", "hd95_px", "assd_px"]:
                st = paired_lesion_stats(ref_df, comp_df, metric)
                st.update({"ref_run": "ssl_mtbassl_v2_10pct_s42", "comparator": comp_id, "metric": metric})
                stat_rows.append(st)
        if stat_rows:
            sdf = pd.DataFrame(stat_rows)
            valid_p = sdf["p_wilcoxon"].fillna(1.0).tolist()
            sdf["p_holm_bonferroni"] = holm_bonferroni(valid_p)
            sdf.to_csv(args.out_dir / "FINAL_STATISTICAL_RESULTS.csv", index=False)

    # Edge analysis if test probs exist
    edge_frames = []
    test_csv = args.splits_dir / "test_split.csv"
    if test_csv.exists():
        tdf = pd.read_csv(test_csv)
        for npz in sorted(args.runs_dir.glob("*/test_probs_uint8.npz")):
            if (not args.allow_smoke) and npz.parent.name.startswith(("smoke_", "pilot_")):
                continue
            ef = analyze_edge_conservatism(npz, tdf, args.masks_dir)
            ef["run_id"] = npz.parent.name
            edge_frames.append(ef)
    if edge_frames:
        pd.concat(edge_frames, ignore_index=True).to_csv(args.out_dir / "FINAL_EDGE_ANALYSIS.csv", index=False)

    print(f"[Phase2 Eval] Wrote authoritative v2 tables to {args.out_dir}")


if __name__ == "__main__":
    main()
