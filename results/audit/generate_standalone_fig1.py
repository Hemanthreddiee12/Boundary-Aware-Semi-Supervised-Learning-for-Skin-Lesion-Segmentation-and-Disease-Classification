"""
Generate Clean, Standalone, Publication-Grade MT-BA-SSL Architecture Diagram
(Phase 3 — Item 26, Figure 1; zero audit/legacy/debugging annotations).
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#f8fafc", ec="#334155", lw=1.35, title_color="#0f172a", sub_color="#334155", tsize=8.4, ssize=6.7):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014",
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=ssize, color=sub_color, zorder=4, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=title_color, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#334155", ls="-", lw=1.3, label="", lx=None, ly=None):
    ar = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3",
                         color=color, linestyle=ls, linewidth=lw, zorder=2, mutation_scale=1.0)
    ax.add_patch(ar)
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2 + 0.025,
                label, ha="center", va="center", fontsize=6.4, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(14.0, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background group frames
    ax.add_patch(FancyBboxPatch((0.012, 0.09), 0.255, 0.79, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc="#f8fafc", ec="#cbd5e1", ls="--", lw=1.0, zorder=1))
    ax.add_patch(FancyBboxPatch((0.285, 0.09), 0.390, 0.79, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc="#f1f5f9", ec="#94a3b8", ls="--", lw=1.0, zorder=1))
    ax.add_patch(FancyBboxPatch((0.695, 0.09), 0.292, 0.79, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc="#fffbeb", ec="#f59e0b", ls="--", lw=1.0, zorder=1))

    ax.text(0.140, 0.905, "1. Input & Aligned Views", ha="center", fontsize=9.8, fontweight="bold", color="#334155")
    ax.text(0.480, 0.905, "2. Teacher–Student Multi-Task Networks", ha="center", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax.text(0.841, 0.905, "3. Weighted & Boundary Objectives", ha="center", fontsize=9.8, fontweight="bold", color="#92400e")

    # Column 1: Data
    draw_box(ax, 0.025, 0.56, 0.095, 0.22, "Unlabeled\nImage", "Masks & labels\nwithheld", fc="#e0f2fe", ec="#0284c7")
    draw_box(ax, 0.150, 0.69, 0.105, 0.13, "Weak View", "Shared geom.\nflips, ±15° rot.", fc="#dbeafe", ec="#2563eb")
    draw_box(ax, 0.150, 0.48, 0.105, 0.15, "Strong View", "Shared geom. +\nColorJitter, blur,\nGaussian noise", fc="#ffedd5", ec="#ea580c")
    draw_box(ax, 0.025, 0.15, 0.230, 0.18, "Labeled Batch (X_L, Y_L, C_L)", "RGB image + binary mask + 7-class dx\n10% subset: n = 704 imgs / 523 lesions", fc="#dcfce7", ec="#16a34a")

    # Column 2: Networks & Heads
    draw_box(ax, 0.305, 0.69, 0.195, 0.15, "EMA Teacher  F_θ'", "Detached (no grad) · 1 fwd pass\nOutputs: P_U^w,  ĉ_U^w", fc="#eff6ff", ec="#1d4ed8", title_color="#1e3a8a")
    draw_box(ax, 0.305, 0.20, 0.195, 0.35, "Student  F_θ\nMultiTaskUNet\n[16, 32, 64, 128]", "Shared 4-stage encoder\n1,998,152 params (+1.64%)\nBilinear skip decoder → S\nGAP→Drop(0.3)→FC(128)\n→BN→ReLU→Drop(0.15)→FC(7)", fc="#e2e8f0", ec="#334155", tsize=8.1, ssize=6.35)

    draw_box(ax, 0.538, 0.69, 0.122, 0.15, "Entropy Weight", "H(p) in bits\nw(p)=clamp(\nexp(-γH), β_min, 1)", fc="#fef9c3", ec="#ca8a04", tsize=7.9, ssize=6.2)
    draw_box(ax, 0.538, 0.44, 0.122, 0.15, "Seg. Decoder", "P_U^s = σ(S_U^s)\nP_L = σ(S_L)", fc="#e0f2fe", ec="#0369a1", tsize=7.9, ssize=6.4)
    draw_box(ax, 0.538, 0.20, 0.122, 0.15, "Aux. Cls. Head", "7-class logits\nĉ_L  (opt. ĉ_U^s)", fc="#fce7f3", ec="#be185d", tsize=7.9, ssize=6.4)

    # Column 3: Losses
    draw_box(ax, 0.712, 0.69, 0.258, 0.15, "Unsup. Seg. Consistency", "w(P_U^w)-weighted BCE + Soft Dice\nPseudo-label: Ŷ_U = 1(P_U^w > 0.5)", fc="#fef3c7", ec="#d97706", tsize=8.1, ssize=6.5)
    draw_box(ax, 0.712, 0.48, 0.258, 0.15, "Sobel Boundary Dice  L_bnd", "3×3 differentiable gradient mag. E(·)\nAligns E(P_U^s)↔E(P_U^w) & E(P_L)↔E(Y_L)", fc="#fde68a", ec="#b45309", tsize=8.1, ssize=6.35)
    draw_box(ax, 0.712, 0.28, 0.258, 0.14, "Supervised Multi-Task  L_sup", "0.5 BCE + 0.5 Dice + w_bnd L_bnd\n+ w_cls CE(ĉ_L, C_L; ls = 0.05)", fc="#dcfce7", ec="#15803d", tsize=8.1, ssize=6.4)
    draw_box(ax, 0.712, 0.115, 0.258, 0.11, "Combined Objective  L_total", "L_sup + λ_u(t) L_unsup + λ_b(t) L_bnd\n(+ optional λ_u w_cls L_unsup^cls)", fc="#1e293b", ec="#0f172a", title_color="#ffffff", sub_color="#e2e8f0", tsize=8.1, ssize=6.15)

    # Arrows: Col 1 -> Col 2
    arrow(ax, 0.128, 0.71, 0.142, 0.75, "#2563eb")
    arrow(ax, 0.128, 0.62, 0.142, 0.56, "#ea580c")
    arrow(ax, 0.263, 0.765, 0.297, 0.765, "#1d4ed8", label="X_U^w", ly=0.812)
    arrow(ax, 0.263, 0.555, 0.297, 0.455, "#ea580c", label="X_U^s", lx=0.280, ly=0.535)
    arrow(ax, 0.263, 0.240, 0.297, 0.295, "#16a34a", label="X_L", lx=0.280, ly=0.235)

    # EMA arrow
    arrow(ax, 0.402, 0.558, 0.402, 0.682, "#475569", ls="--", lw=1.6, label="EMA: θ' ← αθ' + (1−α)θ", lx=0.402, ly=0.620)

    # Col 2 internal & -> Col 3
    arrow(ax, 0.508, 0.765, 0.530, 0.765, "#ca8a04", label="P_U^w", ly=0.812)
    arrow(ax, 0.668, 0.765, 0.704, 0.765, "#d97706", label="W, Ŷ_U", ly=0.812)
    arrow(ax, 0.508, 0.700, 0.704, 0.585, "#b45309", ls=":", lw=1.25)

    arrow(ax, 0.508, 0.455, 0.530, 0.515, "#0369a1")
    arrow(ax, 0.508, 0.305, 0.530, 0.275, "#be185d")

    arrow(ax, 0.668, 0.555, 0.704, 0.725, "#0369a1", lw=1.15)
    arrow(ax, 0.668, 0.520, 0.704, 0.545, "#0369a1", lw=1.15)
    arrow(ax, 0.668, 0.475, 0.704, 0.370, "#15803d", lw=1.15)
    arrow(ax, 0.668, 0.275, 0.704, 0.320, "#be185d", lw=1.15)

    # Col 3 -> Total (routed cleanly right margin)
    ax.plot([0.978, 0.984, 0.984, 0.978], [0.765, 0.765, 0.170, 0.170], color="#b45309", lw=1.15, zorder=2)
    ax.plot([0.978, 0.984], [0.555, 0.555], color="#b45309", lw=1.15, zorder=2)
    arrow(ax, 0.841, 0.272, 0.841, 0.233, "#0f172a", lw=1.5)

    ax.text(0.50, 0.036,
            "Training cost per unlabeled step: 1 detached teacher pass + 1 student pass (no repeated MC-Dropout passes).   "
            "Inference: single forward pass through best EMA teacher checkpoint F_θ' (selected by val_dice).",
            ha="center", va="center", fontsize=7.9, color="#475569", style="italic")

    ax.set_title("MT-BA-SSL: Multi-Task Boundary-Aware Semi-Supervised Learning Framework",
                 fontsize=12.8, fontweight="bold", color="#0f172a", pad=10)

    Path("manuscript/figures").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig("manuscript/figures/fig1_mt_ba_ssl_final_architecture.pdf", bbox_inches="tight")
    plt.savefig("results/figures/fig1_mt_ba_ssl_final_architecture.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Regenerated clean standalone Fig 1 PDF + PNG")


if __name__ == "__main__":
    main()
