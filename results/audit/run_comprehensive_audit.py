"""
Comprehensive reproducibility, mathematical, checkpoint, and 7-sample demo diagnostic audit.
Strictly separates:
- Historical stored results (from semiSeg/results/ and semiSeg/checkpoints/*/training_history.json)
- Exact mathematical/complexity audits (parameters, MACs, FLOPs, CPU latency, TOPSIS, LR, entropy, double-sigmoid)
- 7-sample demo smoke-test diagnostics (NOT a benchmark or test-set evaluation!)
"""

import csv
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_erosion, binary_dilation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from semiSeg.src.models import UNet, AttentionUNet, DeepLabV3Plus, FPN
from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.proposed_losses import (
    SobelBoundaryExtractor,
    BoundaryDiceLoss,
    MultiTaskLoss,
    compute_entropy_adaptive_weight,
)
from semiSeg.src.losses import DiceLoss
from semiSeg.src.transforms import EvalTransform, WeakTransform, SSLWeakStrongTransform
from semiSeg.src.metrics import compute_segmentation_metrics

OUT_AUDIT = ROOT / "results/audit"
OUT_DEMO = ROOT / "results/demo_verification"
OUT_COMP = ROOT / "results/complexity"
OUT_STAT = ROOT / "results/statistics"
for d in [OUT_AUDIT, OUT_DEMO, OUT_COMP, OUT_STAT]:
    d.mkdir(parents=True, exist_ok=True)


def compute_exact_metrics_np(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6):
    pred = (pred_bin > 0.5).astype(bool)
    gt = (gt_bin > 0.5).astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()

    dice = float((2 * tp + eps) / (2 * tp + fp + fn + eps))
    iou = float((tp + eps) / (tp + fp + fn + eps))
    prec = float((tp + eps) / (tp + fp + eps))
    rec = float((tp + eps) / (tp + fn + eps))
    spec = float((tn + eps) / (tn + fp + eps))
    gt_area = float(gt.sum())
    pred_area = float(pred.sum())
    area_ratio = float(pred_area / gt_area) if gt_area > 0 else np.nan
    rel_signed_area_err = float((pred_area - gt_area) / gt_area) if gt_area > 0 else np.nan

    # Boundary extraction (1-px morphological)
    st = np.ones((3, 3), dtype=bool)
    pb = pred ^ binary_erosion(pred, structure=st, border_value=0)
    gb = gt ^ binary_erosion(gt, structure=st, border_value=0)

    if pb.sum() > 0 and gb.sum() > 0:
        dt_gt = distance_transform_edt(~gb)
        dt_pr = distance_transform_edt(~pb)
        d_p2g = dt_gt[pb]
        d_g2p = dt_pr[gb]
        all_d = np.concatenate([d_p2g, d_g2p])
        hd95 = float(np.percentile(all_d, 95))
        assd = float(all_d.mean())
        # Signed boundary displacement: + outward (over-seg), - inward (under-seg), 0 on identical boundary
        signed_disp_mean = float((dt_gt * np.where(gt, -1.0, 1.0))[pb].mean())
        bf1_tol = {}
        for tol in [1, 2, 3, 5]:
            pr_hit = (d_p2g <= tol).mean()
            gt_hit = (d_g2p <= tol).mean()
            bf1_tol[f"bf1_{tol}px"] = float((2 * pr_hit * gt_hit) / (pr_hit + gt_hit + eps))
    else:
        hd95 = np.nan
        assd = np.nan
        signed_disp_mean = np.nan
        bf1_tol = {f"bf1_{t}px": 0.0 for t in [1, 2, 3, 5]}

    return {
        "dice": dice, "iou": iou, "precision": prec, "recall": rec, "specificity": spec,
        "gt_area_px": gt_area, "pred_area_px": pred_area,
        "area_ratio": area_ratio, "rel_signed_area_err": rel_signed_area_err,
        "fp_area_px": float(fp), "fn_area_px": float(fn),
        "hd95_px": hd95, "assd_px": assd, "signed_bdisp_px": signed_disp_mean,
        **bf1_tol
    }


def profile_models():
    def measure(model, shape=(1, 3, 192, 192), cls_flag=False, n_warmup=5, n_runs=30):
        macs = [0]
        hooks = []
        def ch(m, inp, out):
            b, co, ho, wo = out.shape
            kh, kw = m.kernel_size
            ci = m.in_channels // m.groups
            macs[0] += b * co * ho * wo * ci * kh * kw
        def lh(m, inp, out):
            macs[0] += out.shape[0] * m.in_features * m.out_features
        for mod in model.modules():
            if isinstance(mod, nn.Conv2d): hooks.append(mod.register_forward_hook(ch))
            elif isinstance(mod, nn.Linear): hooks.append(mod.register_forward_hook(lh))
        model.eval()
        x = torch.randn(*shape)
        with torch.no_grad():
            if cls_flag: model(x, return_cls=True)
            else: model(x)
        for h in hooks: h.remove()
        params = sum(p.numel() for p in model.parameters())
        # State dict size (weights + buffers)
        n_buf = sum(b.numel() for b in model.buffers())
        with torch.no_grad():
            for _ in range(n_warmup):
                if cls_flag: model(x, return_cls=True)
                else: model(x)
            ts = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                if cls_flag: model(x, return_cls=True)
                else: model(x)
                ts.append((time.perf_counter() - t0) * 1000.0)
        return {
            "params": int(params),
            "params_M": round(params / 1e6, 4),
            "buffers": int(n_buf),
            "macs_G": round(macs[0] / 1e9, 4),
            "flops_G": round(2 * macs[0] / 1e9, 4),
            "fp32_size_MB": round(params * 4 / (1024 ** 2), 3),
            "cpu_latency_mean_ms": round(float(np.mean(ts)), 2),
            "cpu_latency_std_ms": round(float(np.std(ts)), 2),
            "cpu_latency_median_ms": round(float(np.median(ts)), 2),
            "cpu_fps_mean": round(1000.0 / float(np.mean(ts)), 2),
            "input_shape": list(shape),
            "device": "CPU (4 threads, PyTorch " + torch.__version__ + ")",
            "n_warmup": n_warmup,
            "n_runs": n_runs,
        }

    specs = [
        ("UNet [16,32,64,128] (actual baseline)", UNet(features=[16, 32, 64, 128]), False),
        ("AttentionUNet [16,32,64,128] (actual baseline)", AttentionUNet(features=[16, 32, 64, 128]), False),
        ("DeepLabV3Plus [16,32,64,128] (actual baseline)", DeepLabV3Plus(features=[16, 32, 64, 128]), False),
        ("FPN [16,32,64,128] (actual baseline)", FPN(features=[16, 32, 64, 128]), False),
        ("MultiTaskUNet [16,32,64,128] (matched capacity)", MultiTaskUNet(features=[16, 32, 64, 128]), True),
        ("UNet [32,64,128,256] (wide baseline ref)", UNet(features=[32, 64, 128, 256]), False),
        ("MultiTaskUNet [32,64,128,256] (actual proposed)", MultiTaskUNet(features=[32, 64, 128, 256]), True),
    ]
    rows = []
    for name, m, cf in specs:
        r = measure(m, cls_flag=cf)
        r["model"] = name
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_COMP / "verified_model_complexity_cpu.csv", index=False)
    with open(OUT_COMP / "verified_model_complexity_cpu.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"[OK] Saved verified complexity benchmark -> {OUT_COMP / 'verified_model_complexity_cpu.csv'}")
    return rows


def audit_topsis():
    """Recompute objective Shannon-entropy TOPSIS on ACTUAL phase3_model_comparison_100epochs.csv."""
    df = pd.read_csv(ROOT / "semiSeg/results/phase3_model_comparison_100epochs.csv")
    # Also attach verified FLOPs from complexity file
    comp = pd.read_csv(OUT_COMP / "verified_model_complexity_cpu.csv")
    flops_map = {
        "UNet": comp.loc[comp["model"].str.startswith("UNet [16"), "flops_G"].values[0],
        "AttentionUNet": comp.loc[comp["model"].str.startswith("AttentionUNet"), "flops_G"].values[0],
        "DeepLabV3Plus": comp.loc[comp["model"].str.startswith("DeepLabV3Plus"), "flops_G"].values[0],
        "FPN": comp.loc[comp["model"].str.startswith("FPN"), "flops_G"].values[0],
    }
    lat_map = {
        "UNet": comp.loc[comp["model"].str.startswith("UNet [16"), "cpu_latency_mean_ms"].values[0],
        "AttentionUNet": comp.loc[comp["model"].str.startswith("AttentionUNet"), "cpu_latency_mean_ms"].values[0],
        "DeepLabV3Plus": comp.loc[comp["model"].str.startswith("DeepLabV3Plus"), "cpu_latency_mean_ms"].values[0],
        "FPN": comp.loc[comp["model"].str.startswith("FPN"), "cpu_latency_mean_ms"].values[0],
    }
    df["GFLOPs"] = df["Model"].map(flops_map)
    df["CPU_ms"] = df["Model"].map(lat_map)
    df["Sec_per_Epoch"] = df["Train Time (s)"] / df["Epochs Run"]

    # Criteria: benefit=[True,True,True,True], cost=[Params, GFLOPs, Sec_per_Epoch]
    criteria = ["Val Dice", "Val IoU", "Boundary F1", "Val Precision", "Params (M)", "GFLOPs", "Sec_per_Epoch"]
    is_benefit = [True, True, True, True, False, False, False]

    # Vector normalization for entropy weighting (shift/min-max safe)
    X = df[criteria].values.astype(float)
    m, n = X.shape
    # Standard min-max normalization to [0.001, 1.001] to avoid log(0)
    R = np.zeros_like(X)
    for j in range(n):
        cmin, cmax = X[:, j].min(), X[:, j].max()
        if cmax == cmin:
            R[:, j] = 1.0
        elif is_benefit[j]:
            R[:, j] = (X[:, j] - cmin) / (cmax - cmin)
        else:
            R[:, j] = (cmax - X[:, j]) / (cmax - cmin)
    # Proportion matrix for Shannon entropy (avoid 0 via tiny eps)
    P = (R + 1e-12) / (R + 1e-12).sum(axis=0, keepdims=True)
    k = 1.0 / np.log(m)
    E = -k * (P * np.log(P)).sum(axis=0)
    D = 1.0 - E
    W = D / D.sum()

    # Vector-normalized matrix for TOPSIS
    Xn = X / np.sqrt((X ** 2).sum(axis=0, keepdims=True))
    V = Xn * W
    A_pos = np.array([V[:, j].max() if is_benefit[j] else V[:, j].min() for j in range(n)])
    A_neg = np.array([V[:, j].min() if is_benefit[j] else V[:, j].max() for j in range(n)])
    S_pos = np.sqrt(((V - A_pos) ** 2).sum(axis=1))
    S_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))
    C = S_neg / (S_pos + S_neg)

    # Also compute actual notebook 04 manual weighted sum
    def mm(s, inv=False):
        r = (s - s.min()) / (s.max() - s.min())
        return 1.0 - r if inv else r
    manual_score = (
        0.35 * mm(df["Val Dice"])
        + 0.25 * mm(df["Boundary F1"])
        + 0.20 * mm(df["Sec_per_Epoch"], inv=True)
        + 0.10 * mm(df["Params (M)"], inv=True)
        + 0.10 * mm(df["Best Epoch"], inv=True)
    )

    out = pd.DataFrame({
        "Model": df["Model"],
        "Val_Dice": df["Val Dice"].round(4),
        "Val_IoU": df["Val IoU"].round(4),
        "Boundary_F1": df["Boundary F1"].round(4),
        "Params_M": df["Params (M)"],
        "GFLOPs": df["GFLOPs"],
        "Sec_per_Epoch": df["Sec_per_Epoch"].round(2),
        "TOPSIS_S_plus": np.round(S_pos, 5),
        "TOPSIS_S_minus": np.round(S_neg, 5),
        "TOPSIS_Closeness": np.round(C, 4),
        "TOPSIS_Rank": pd.Series(C).rank(ascending=False).astype(int),
        "Notebook04_Manual_Score": np.round(manual_score, 4),
        "Notebook04_Rank": manual_score.rank(ascending=False).astype(int),
    }).sort_values("TOPSIS_Rank")
    out.to_csv(OUT_STAT / "recomputed_topsis_analysis.csv", index=False)

    weights_info = {
        "criteria": criteria,
        "is_benefit": is_benefit,
        "shannon_entropy": [round(float(e), 5) for e in E],
        "divergence": [round(float(d), 5) for d in D],
        "weights": {c: round(float(w), 5) for c, w in zip(criteria, W)},
        "note": "Original notebook 04 did NOT compute Shannon-entropy TOPSIS; it used hardcoded min-max weights (Dice 0.35, BF1 0.25, Speed 0.20, Compactness 0.10, BestEpoch 0.10). Manuscript Table 6 values (0.9705, 0.8142, 0.3820, 0.2915) do not match either calculation."
    }
    with open(OUT_STAT / "recomputed_topsis_weights.json", "w") as f:
        json.dump(weights_info, f, indent=2)
    print(f"[OK] Saved recomputed TOPSIS analysis -> {OUT_STAT / 'recomputed_topsis_analysis.csv'}")
    print(out[["Model", "TOPSIS_Closeness", "TOPSIS_Rank", "Notebook04_Manual_Score", "Notebook04_Rank"]].to_string(index=False))


def audit_classification_consistency():
    """Verify authoritative phase8_test_multitask_disease_metrics.json with Wilson CIs."""
    d = json.load(open(ROOT / "semiSeg/results/phase8_test_multitask_disease_metrics.json"))
    cm = np.array(d["confusion_matrix"], dtype=int)
    names = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
    total = int(cm.sum())

    def wilson_ci(k, n, z=1.959963984540054):
        if n == 0: return (np.nan, np.nan)
        p = k / n
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
        return (max(0.0, center - half), min(1.0, center + half))

    rows = []
    for i, n in enumerate(names):
        tp = int(cm[i, i])
        supp = int(cm[i].sum())
        pred = int(cm[:, i].sum())
        fn = supp - tp
        fp = pred - tp
        tn = total - tp - fn - fp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / supp if supp > 0 else 0.0
        s = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        r_lo, r_hi = wilson_ci(tp, supp)
        s_lo, s_hi = wilson_ci(tn, tn + fp)
        rows.append({
            "class": n, "support": supp, "predicted_count": pred, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(p, 4), "sensitivity_recall": round(r, 4),
            "sens_95ci_lo": round(r_lo, 4), "sens_95ci_hi": round(r_hi, 4),
            "specificity": round(s, 4), "spec_95ci_lo": round(s_lo, 4), "spec_95ci_hi": round(s_hi, 4),
            "f1_score": round(f1, 4), "roc_auc": round(d["per_class_metrics"][n]["ROC-AUC"], 4),
            "json_sens_matches": abs(r - d["per_class_metrics"][n]["Sensitivity (Recall)"]) < 1e-6,
            "json_spec_matches": abs(s - d["per_class_metrics"][n]["Specificity"]) < 1e-6,
            "json_supp_matches": supp == d["per_class_metrics"][n]["Support"],
        })
    df = pd.DataFrame(rows)
    acc = int(np.trace(cm)) / total
    acc_lo, acc_hi = wilson_ci(int(np.trace(cm)), total)
    w = df["support"].values / total
    summary = {
        "n_test": total,
        "correct_predictions": int(np.trace(cm)),
        "overall_accuracy": round(acc, 6),
        "accuracy_95ci_wilson": [round(acc_lo, 4), round(acc_hi, 4)],
        "majority_class_nv_baseline_acc": round(float(cm[5].sum() / total), 6),
        "delta_acc_over_majority_pp": round((acc - cm[5].sum() / total) * 100, 2),
        "balanced_accuracy_macro_recall": round(float(df["sensitivity_recall"].mean()), 4),
        "macro_precision": round(float(df["precision"].mean()), 4),
        "macro_specificity": round(float(df["specificity"].mean()), 4),
        "macro_f1": round(float(df["f1_score"].mean()), 4),
        "weighted_precision": round(float(np.sum(w * df["precision"])), 4),
        "weighted_recall": round(float(np.sum(w * df["sensitivity_recall"])), 4),
        "weighted_f1": round(float(np.sum(w * df["f1_score"])), 4),
        "macro_roc_auc": round(float(df["roc_auc"].mean()), 4),
        "weighted_roc_auc": round(float(np.sum(w * df["roc_auc"])), 4),
        "melanoma_total": int(cm[4].sum()),
        "melanoma_tp": int(cm[4, 4]),
        "melanoma_misses_actual": int(cm[4].sum() - cm[4, 4]),
        "melanoma_miss_rate_pct": round(float((cm[4].sum() - cm[4, 4]) / cm[4].sum() * 100), 2),
        "melanoma_misclassified_as_nv": int(cm[4, 5]),
        "melanoma_misclassified_as_nv_pct": round(float(cm[4, 5] / cm[4].sum() * 100), 2),
        "bug_note_phase8_clinical_failure_cases_json": "test_evaluation.py:393 checked pred_cls != 0 (AKIEC) instead of pred_cls != 4 (MEL), erroneously reporting 161 misses instead of 103.",
        "all_consistency_checks_passed": bool(
            df["json_sens_matches"].all() and df["json_spec_matches"].all() and df["json_supp_matches"].all()
            and abs(acc - d["overall_accuracy"]) < 1e-6
        ),
        "note_missing_predictions_file": "No per-sample logits/probabilities CSV or NPZ exists in the repository; PR-AUC, ECE, Brier score, and reliability diagrams cannot be recomputed without re-running inference on the full 1,503 test images."
    }
    df.to_csv(OUT_STAT / "verified_classification_per_class.csv", index=False)
    with open(OUT_STAT / "verified_classification_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved verified classification audit -> {OUT_STAT / 'verified_classification_per_class.csv'}")
    print(f"     Consistency checks passed: {summary['all_consistency_checks_passed']} | Acc={acc*100:.2f}% (95% CI {acc_lo*100:.2f}-{acc_hi*100:.2f}%) | BalAcc={summary['balanced_accuracy_macro_recall']*100:.2f}%")


def audit_cosine_lr_table7():
    rows = []
    specs = [
        ("Standard U-Net", 58, 2.45e-4),
        ("Attention U-Net", 62, 1.62e-4),
        ("DeepLabV3+", 54, 3.32e-4),
        ("FPN", 51, 4.05e-4),
        ("Pseudo-Labeling", 44, 5.82e-4),
        ("Mean Teacher", 45, 5.56e-4),
        ("FixMatch-Seg", 48, 4.78e-4),
        ("Proposed MT-BA-SSL", 66, 1.02e-4),
        ("Supervised Ceiling", 68, 0.78e-4),
    ]
    def cos_lr(t, T=75, e0=1e-3, emin=1e-6):
        return emin + 0.5 * (e0 - emin) * (1.0 + math.cos(math.pi * t / T))
    for name, ep, rep in specs:
        f_t = cos_lr(ep)
        f_tm1 = cos_lr(ep - 1)
        rows.append({
            "model": name, "table7_best_epoch": ep,
            "table7_reported_lr_1e4": round(rep * 1e4, 2),
            "cosine_T75_at_t_1e4": round(f_t * 1e4, 2),
            "cosine_T75_at_tm1_1e4": round(f_tm1 * 1e4, 2),
            "abs_diff_1e4": round(abs(rep - f_t) * 1e4, 2),
            "ratio_reported_to_actual": round(rep / f_t, 2),
        })
    pd.DataFrame(rows).to_csv(OUT_AUDIT / "table7_lr_discrepancy_audit.csv", index=False)
    print(f"[OK] Saved Table 7 LR audit -> {OUT_AUDIT / 'table7_lr_discrepancy_audit.csv'}")


def run_7sample_demo_diagnostics():
    """
    Runs ALL existing checkpoints on the 7 verified demo images/masks ONLY.
    STRICTLY a pipeline smoke-test and diagnostic check (NOT a benchmark!).
    Also quantifies threshold-vs-boundary-exclusion and area ratios on these 7 samples.
    """
    img_paths = sorted(glob.glob(str(ROOT / "images/*.jpg")))
    if len(img_paths) == 0:
        print("[WARN] No demo images found.")
        return

    gt_df = pd.read_csv(ROOT / "GroundTruth.csv").set_index("image")
    split_map = {}
    for sname, spath in [("train", "semiSeg/data/train.csv"), ("val", "semiSeg/data/validation.csv"), ("test", "semiSeg/data/test.csv")]:
        sdf = pd.read_csv(ROOT / spath)
        for iid in sdf["image_id"]:
            split_map[iid] = sname
    lab10 = set(pd.read_csv(ROOT / "semiSeg/data/ssl_splits/labeled_10.csv")["image_id"])

    tf = EvalTransform(image_size=(192, 192))
    class_cols = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    class_names_alpha = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

    samples = []
    for ip in img_paths:
        iid = Path(ip).stem
        mp = ROOT / f"masks/{iid}_segmentation.png"
        img = Image.open(ip).convert("RGB")
        mask = Image.open(mp).convert("L")
        img_t, mask_t = tf(img, mask)
        row = gt_df.loc[iid]
        true_cls = [c for c in class_cols if row[c] == 1.0][0]
        samples.append({
            "image_id": iid, "split": split_map.get(iid, "unknown"),
            "in_labeled_10": iid in lab10, "true_class": true_cls,
            "img_t": img_t.unsqueeze(0), "mask_t": mask_t.unsqueeze(0),
            "gt_np": mask_t.squeeze(0).numpy()
        })

    print(f"\n[DEMO DIAGNOSTICS] Loaded {len(samples)} demo images (splits: {[s['split'] for s in samples]}, in_lab10: {[s['in_labeled_10'] for s in samples]})")

    models_spec = [
        ("UNet_10pct_100ep", lambda: UNet(features=[16,32,64,128]), "semiSeg/checkpoints/baseline_10pct_unet_100ep/best_model.pth", False),
        ("AttentionUNet_10pct_100ep", lambda: AttentionUNet(features=[16,32,64,128]), "semiSeg/checkpoints/baseline_10pct_attentionunet_100ep/best_model.pth", False),
        ("DeepLabV3Plus_10pct_100ep", lambda: DeepLabV3Plus(features=[16,32,64,128]), "semiSeg/checkpoints/baseline_10pct_deeplabv3plus_100ep/best_model.pth", False),
        ("FPN_10pct_100ep", lambda: FPN(features=[16,32,64,128]), "semiSeg/checkpoints/baseline_10pct_fpn_100ep/best_model.pth", False),
        ("PseudoLabel_10pct", lambda: UNet(features=[16,32,64,128]), "semiSeg/checkpoints/ssl_10pct_pseudolabel_unet/best_model.pth", False),
        ("MeanTeacher_10pct", lambda: UNet(features=[16,32,64,128]), "semiSeg/checkpoints/ssl_10pct_meanteacher_unet/best_model.pth", False),
        ("FixMatch_10pct", lambda: UNet(features=[16,32,64,128]), "semiSeg/checkpoints/ssl_10pct_fixmatch_unet/best_model.pth", False),
        ("Proposed_MT_BA_SSL_10pct", lambda: MultiTaskUNet(features=[32,64,128,256]), "semiSeg/checkpoints/proposed_10pct_mt_ba_ssl/best_model.pth", True),
        ("UNet_100pct_100ep", lambda: UNet(features=[16,32,64,128]), "semiSeg/checkpoints/supervised_100pct_unet_100ep/best_model.pth", False),
    ]

    per_img_rows = []
    boundary_excl_rows = []
    cls_rows = []

    for mname, ctor, rel_ckpt, is_mt in models_spec:
        ckpt_path = ROOT / rel_ckpt
        if not ckpt_path.exists():
            continue
        model = ctor()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        model.eval()

        with torch.no_grad():
            for s in samples:
                if is_mt:
                    seg_logits, cls_logits = model(s["img_t"], return_cls=True)
                    cls_probs = F.softmax(cls_logits, dim=-1).squeeze(0).numpy()
                    pred_idx = int(cls_probs.argmax())
                    cls_rows.append({
                        "model": mname, "image_id": s["image_id"], "split": s["split"],
                        "true_class": s["true_class"], "pred_class": class_names_alpha[pred_idx],
                        "correct": class_names_alpha[pred_idx] == s["true_class"],
                        "top_prob": round(float(cls_probs[pred_idx]), 4),
                        **{f"p_{cn}": round(float(cls_probs[ci]), 4) for ci, cn in enumerate(class_names_alpha)}
                    })
                else:
                    seg_logits = model(s["img_t"])

                probs = torch.sigmoid(seg_logits).squeeze().numpy()
                pred_bin = (probs >= 0.5).astype(np.float32)
                m = compute_exact_metrics_np(pred_bin, s["gt_np"])
                m.update({
                    "model": mname, "image_id": s["image_id"], "split": s["split"],
                    "in_labeled_10": s["in_labeled_10"], "true_class": s["true_class"]
                })
                per_img_rows.append(m)

                # Edge conservatism / boundary pixel exclusion on FixMatch and Proposed
                if mname in ("Proposed_MT_BA_SSL_10pct", "FixMatch_10pct", "UNet_10pct_100ep", "MeanTeacher_10pct"):
                    gt_bool = s["gt_np"] > 0.5
                    st = np.ones((3, 3), dtype=bool)
                    for bw in [1, 2, 3, 5]:
                        # Boundary band of half-width bw around 1px contour
                        core_edge = gt_bool ^ binary_erosion(gt_bool, structure=st, border_value=0)
                        if bw == 1:
                            band = core_edge
                        else:
                            band = binary_dilation(core_edge, structure=st, iterations=bw - 1)
                        non_band = ~band
                        fg_int = gt_bool & non_band
                        bg_out = (~gt_bool) & non_band
                        for tau in [0.50, 0.70, 0.80, 0.85, 0.90, 0.95]:
                            kept = (probs >= tau) | (probs <= (1.0 - tau))
                            excl = ~kept
                            pseudo_ok = ((probs >= 0.5) == gt_bool)
                            boundary_excl_rows.append({
                                "model": mname, "image_id": s["image_id"], "band_width_px": bw, "tau": tau,
                                "all_excl_pct": float(excl.mean() * 100),
                                "bnd_excl_pct": float(excl[band].mean() * 100) if band.sum() > 0 else np.nan,
                                "non_bnd_excl_pct": float(excl[non_band].mean() * 100) if non_band.sum() > 0 else np.nan,
                                "fg_int_excl_pct": float(excl[fg_int].mean() * 100) if fg_int.sum() > 0 else np.nan,
                                "bg_excl_pct": float(excl[bg_out].mean() * 100) if bg_out.sum() > 0 else np.nan,
                                "bnd_pseudo_acc_all_pct": float(pseudo_ok[band].mean() * 100) if band.sum() > 0 else np.nan,
                                "bnd_pseudo_acc_kept_pct": float(pseudo_ok[band & kept].mean() * 100) if (band & kept).sum() > 0 else np.nan,
                                "non_bnd_pseudo_acc_all_pct": float(pseudo_ok[non_band].mean() * 100) if non_band.sum() > 0 else np.nan,
                                "bnd_kept_frac_pct": float(kept[band].mean() * 100) if band.sum() > 0 else np.nan,
                            })

    per_img_df = pd.DataFrame(per_img_rows)
    per_img_df.to_csv(OUT_DEMO / "demo_7sample_per_image_metrics.csv", index=False)

    summary_df = per_img_df.groupby("model", sort=False)[[
        "dice", "iou", "precision", "recall", "specificity",
        "bf1_1px", "bf1_2px", "bf1_3px", "bf1_5px",
        "hd95_px", "assd_px", "area_ratio", "rel_signed_area_err", "signed_bdisp_px"
    ]].mean().round(4).reset_index()
    summary_df["n_samples"] = len(samples)
    summary_df["note"] = "DEMO SMOKE-TEST ONLY (7 images; includes train/val/test samples) - NOT a benchmark"
    summary_df.to_csv(OUT_DEMO / "demo_7sample_summary_NOT_BENCHMARK.csv", index=False)

    excl_df = pd.DataFrame(boundary_excl_rows)
    excl_df.to_csv(OUT_DEMO / "demo_7sample_boundary_exclusion_raw.csv", index=False)
    excl_summary = excl_df.groupby(["model", "band_width_px", "tau"])[[
        "all_excl_pct", "bnd_excl_pct", "non_bnd_excl_pct",
        "fg_int_excl_pct", "bg_excl_pct",
        "bnd_pseudo_acc_all_pct", "bnd_pseudo_acc_kept_pct", "non_bnd_pseudo_acc_all_pct"
    ]].mean().round(2).reset_index()
    excl_summary.to_csv(OUT_DEMO / "demo_7sample_boundary_exclusion_summary.csv", index=False)

    pd.DataFrame(cls_rows).to_csv(OUT_DEMO / "demo_7sample_classification.csv", index=False)
    print(f"[OK] Saved 7-sample demo smoke-test diagnostics -> {OUT_DEMO}")
    print(summary_df[["model", "dice", "iou", "bf1_2px", "hd95_px", "area_ratio", "signed_bdisp_px"]].to_string(index=False))


def audit_all_checkpoints_registry():
    """Inventory every checkpoint directory with exact metadata."""
    rows = []
    for d in sorted(glob.glob(str(ROOT / "semiSeg/checkpoints/*"))):
        if not os.path.isdir(d):
            continue
        name = Path(d).name
        best_p = Path(d) / "best_model.pth"
        last_p = Path(d) / "last_model.pth"
        hist_p = Path(d) / "training_history.json"
        rec = {"checkpoint_dir": f"semiSeg/checkpoints/{name}", "has_best": best_p.exists(), "has_last": last_p.exists(), "has_history": hist_p.exists()}
        if best_p.exists():
            ck = torch.load(best_p, map_location="cpu", weights_only=False)
            sd = ck.get("model_state_dict", ck)
            first_k = next(iter(sd.keys()))
            rec["best_epoch"] = ck.get("epoch")
            rec["params_tensors_M"] = round(sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor) and v.is_floating_point()) / 1e6, 3)
            rec["first_layer_shape"] = str(tuple(sd[first_k].shape))
            m = ck.get("val_metrics") or ck.get("metrics") or {}
            rec["ckpt_val_dice"] = round(float(m.get("dice", m.get("val_dice", np.nan))), 6)
            rec["ckpt_val_bf1"] = round(float(m.get("boundary_f1", m.get("val_boundary_f1", np.nan))), 6)
            rec["ckpt_size_MB"] = round(best_p.stat().st_size / (1024**2), 2)
        if hist_p.exists():
            h = json.load(open(hist_p))
            hh = h["history"] if "history" in h else h
            vd = hh.get("val_dice", [])
            lrs = hh.get("learning_rate", [])
            rec["epochs_logged"] = len(vd)
            rec["hist_lr_first"] = round(float(lrs[0]), 7) if lrs else None
            rec["hist_lr_last"] = round(float(lrs[-1]), 7) if lrs else None
            rec["hist_max_val_dice"] = round(float(max(vd)), 6) if vd else None
            rec["hist_val_dice_constant_bug"] = (len(set(round(x, 6) for x in vd)) == 1 and len(vd) > 1)
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT_AUDIT / "checkpoint_inventory.csv", index=False)
    print(f"[OK] Saved checkpoint inventory ({len(rows)} dirs) -> {OUT_AUDIT / 'checkpoint_inventory.csv'}")


if __name__ == "__main__":
    print("=" * 80)
    print("MT-BA-SSL COMPREHENSIVE AUDIT & VERIFICATION SCRIPT")
    print("=" * 80)
    audit_all_checkpoints_registry()
    profile_models()
    audit_topsis()
    audit_classification_consistency()
    audit_cosine_lr_table7()
    run_7sample_demo_diagnostics()
    print("\nALL AUDIT CHECKS COMPLETE.")
