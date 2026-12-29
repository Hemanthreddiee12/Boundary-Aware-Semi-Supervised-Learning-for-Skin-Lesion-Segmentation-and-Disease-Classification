"""
Controlled Mathematical Investigation of Sobel Boundary Normalization & Padding Artifacts.
(Phase 3 — Items 7 & 8)

Separates:
  (a) Epsilon background floor inside sqrt(Gx^2 + Gy^2 + eps)
  (b) Linear-denominator vs squared-denominator soft Dice bias on fractional boundary maps
  (c) Padding artifacts (zero vs reflect vs replicate vs valid) on border-touching lesions
  (d) Gradient stability (NaN/Inf checks) and CPU timing
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from semiSeg.src.proposed_losses import BoundaryDiceLoss, SobelBoundaryExtractor


def make_synthetic_cases(H=192, W=192):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    disk = ((yy - 96) ** 2 + (xx - 96) ** 2 <= 40 ** 2).float()[None, None]
    disk_shift1 = ((yy - 96) ** 2 + (xx - 97) ** 2 <= 40 ** 2).float()[None, None]
    disk_shift2 = ((yy - 96) ** 2 + (xx - 98) ** 2 <= 40 ** 2).float()[None, None]
    disk_shift5 = ((yy - 96) ** 2 + (xx - 101) ** 2 <= 40 ** 2).float()[None, None]
    disk_dil = F.max_pool2d(disk, 3, stride=1, padding=1)
    disk_ero = -F.max_pool2d(-disk, 3, stride=1, padding=1)
    small = ((yy - 96) ** 2 + (xx - 96) ** 2 <= 3 ** 2).float()[None, None]
    empty = torch.zeros(1, 1, H, W)
    full = torch.ones(1, 1, H, W)
    # Fractional blurred probability map (exact identity comparison)
    frac_soft = F.avg_pool2d(disk, kernel_size=5, stride=1, padding=2)
    # Border-touching lesion (flush with left & top frame edges)
    border_touch = ((yy < 80) & (xx < 90)).float()[None, None]
    return {
        "identical_binary": (disk, disk),
        "identical_fractional": (frac_soft, frac_soft),
        "shift_1px": (disk_shift1, disk),
        "shift_2px": (disk_shift2, disk),
        "shift_5px": (disk_shift5, disk),
        "dilated_1px": (disk_dil, disk),
        "eroded_1px": (disk_ero, disk),
        "empty_pair": (empty, empty),
        "full_pair": (full, full),
        "small_5px_disk": (small, small),
        "border_touch_vs_empty": (border_touch, empty),
        "border_touch_identity": (border_touch, border_touch),
    }


def main():
    cases = make_synthetic_cases()
    norm_dice_configs = [
        ("legacy_eps + linear", "legacy_eps", "linear"),
        ("legacy_eps + squared", "legacy_eps", "squared"),
        ("safe_zero + linear", "safe_zero", "linear"),
        ("safe_zero + squared", "safe_zero", "squared"),
        ("floor_sub + linear", "floor_sub", "linear"),
        ("floor_sub + squared", "floor_sub", "squared"),
    ]

    # 1. Normalization x Dice denominator matrix
    rows = []
    for label, nm, dm in norm_dice_configs:
        loss_fn = BoundaryDiceLoss(operator="sobel", norm_mode=nm, padding_mode="replicate", dice_mode=dm)
        row = {"formulation": label, "norm_mode": nm, "dice_mode": dm}
        for cname, (p, y) in cases.items():
            p_req = p.clone().detach().requires_grad_(True)
            val = loss_fn(p_req, y)
            val.backward()
            grad_ok = bool(torch.isfinite(p_req.grad).all().item())
            row[cname] = round(float(val.item()), 6)
            if not grad_ok:
                row[f"grad_ok_{cname}"] = False
        # Timing (50 forward passes on 4x1x192x192)
        x_t = torch.rand(4, 1, 192, 192, requires_grad=True)
        y_t = (torch.rand(4, 1, 192, 192) > 0.5).float()
        t0 = time.perf_counter()
        for _ in range(50):
            lv = loss_fn(x_t, y_t)
            lv.backward()
            x_t.grad = None
        row["ms_per_iter_b4"] = round((time.perf_counter() - t0) / 50 * 1000, 3)
        row["all_grads_finite"] = all(k for k in row if not k.startswith("grad_ok_"))
        rows.append(row)
    df_norm = pd.DataFrame(rows)
    out_dir = Path("results/audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    df_norm.to_csv(out_dir / "sobel_normalization_audit.csv", index=False)

    # 2. Padding artifact audit (synthetic full mask + border-touching + 7 real demo masks)
    pad_rows = []
    full_m = torch.ones(1, 1, 192, 192)
    bt_m = cases["border_touch_vs_empty"][0]
    for pm in ("zero", "reflect", "replicate", "valid"):
        ext = SobelBoundaryExtractor(norm_mode="safe_zero", padding_mode=pm)
        e_full = ext(full_m)
        e_bt = ext(bt_m)
        # Count artificial edge energy along outer 1-px frame
        if pm == "valid":
            full_border_sum = 0.0
            bt_frame_energy = 0.0
        else:
            mask_b = torch.zeros_like(e_full, dtype=torch.bool)
            mask_b[:, :, 0, :] = True; mask_b[:, :, -1, :] = True
            mask_b[:, :, :, 0] = True; mask_b[:, :, :, -1] = True
            full_border_sum = float(e_full[mask_b].sum().item())
            bt_frame_energy = float(e_bt[mask_b].sum().item())
        pad_rows.append({
            "padding_mode": pm,
            "full_mask_total_edge_sum": round(float(e_full.sum().item()), 4),
            "full_mask_outer_border_edge_sum": round(full_border_sum, 4),
            "border_touch_total_edge_sum": round(float(e_bt.sum().item()), 4),
            "border_touch_outer_frame_edge_sum": round(bt_frame_energy, 4),
        })

    # Also check real 7 demo masks for border-touching pixels
    demo_border = []
    for mp in sorted(Path("masks").glob("*.png")):
        arr = np.asarray(Image.open(mp).convert("L").resize((192, 192), Image.NEAREST)) > 127
        b_px = int(arr[0, :].sum() + arr[-1, :].sum() + arr[:, 0].sum() + arr[:, -1].sum())
        demo_border.append({"image_id": mp.stem.replace("_segmentation", ""), "border_fg_pixels": b_px, "touches_border": b_px > 0})
    pd.DataFrame(pad_rows).to_csv(out_dir / "sobel_padding_audit.csv", index=False)
    (out_dir / "sobel_demo_border_touch.json").write_text(json.dumps(demo_border, indent=2))

    # 3. Plot vector summary figure
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    cols_show = ["identical_binary", "identical_fractional", "shift_1px", "shift_2px", "shift_5px", "empty_pair"]
    x = np.arange(len(cols_show))
    w = 0.13
    for i, r in enumerate(rows):
        vals = [r[c] for c in cols_show]
        axes[0].bar(x + (i - 2.5) * w, vals, width=w, label=r["formulation"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Ident.\nBin.", "Ident.\nFrac.", "Shift\n1 px", "Shift\n2 px", "Shift\n5 px", "Empty\nPair"], fontsize=8.5)
    axes[0].set_ylabel("Boundary Dice Loss")
    axes[0].set_title("(a) Normalization & Dice Denominator Behavior", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=7.2, loc="upper left", ncol=2)
    axes[0].grid(axis="y", ls="--", alpha=0.4)

    pm_names = [r["padding_mode"] for r in pad_rows]
    b1 = [r["full_mask_outer_border_edge_sum"] for r in pad_rows]
    b2 = [r["border_touch_outer_frame_edge_sum"] for r in pad_rows]
    xp = np.arange(len(pm_names))
    axes[1].bar(xp - 0.18, b1, width=0.35, label="Full mask (all-1) outer border", color="#d9534f")
    axes[1].bar(xp + 0.18, b2, width=0.35, label="Border-touching lesion outer frame", color="#2b6cb0")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(pm_names, fontsize=9)
    axes[1].set_ylabel("Artificial Outer-Frame Sobel Edge Sum")
    axes[1].set_title("(b) Sobel Padding Artifacts on Frame Borders", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", ls="--", alpha=0.4)
    plt.tight_layout()
    Path("manuscript/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig("manuscript/figures/fig_sobel_math_audit.pdf", bbox_inches="tight")
    plt.savefig("results/figures/fig_sobel_math_audit.png", dpi=250, bbox_inches="tight")
    plt.close()

    print("=== SOBEL NORMALIZATION & DICE AUDIT ===")
    print(df_norm[["formulation", "identical_binary", "identical_fractional", "shift_1px", "shift_2px", "shift_5px", "empty_pair", "full_pair", "ms_per_iter_b4"]].to_string(index=False))
    print("\n=== SOBEL PADDING AUDIT ===")
    print(pd.DataFrame(pad_rows).to_string(index=False))
    print("\n=== DEMO MASKS BORDER TOUCH ===")
    print(f"{sum(d['touches_border'] for d in demo_border)}/{len(demo_border)} demo masks touch image border")


if __name__ == "__main__":
    main()
