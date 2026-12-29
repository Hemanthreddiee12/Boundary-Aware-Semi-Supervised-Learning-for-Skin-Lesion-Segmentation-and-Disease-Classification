"""
Generates publication-quality figures (both PDF vector and high-DPI PNG) for
IEEE and Springer journal submissions.
"""

import sys
import os
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

results_dir = ROOT_DIR / 'semiSeg/results'
eda_dir = results_dir / 'eda'
checkpoints_dir = ROOT_DIR / 'semiSeg/checkpoints'

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'sans-serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9,
    'figure.titlesize': 13
})


def generate_architecture_diagram(out_paths):
    """Draws a clean, vector diagram of the MultiTaskUNet with Sobel boundary loss."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')

    # Color palette
    c_enc = '#2b5c8f'
    c_dec = '#2a9d8f'
    c_cls = '#e76f51'
    c_bnd = '#f4a261'

    # Box styles
    box_kw = dict(boxstyle="round,pad=0.4", ec="black", lw=1.2)

    # Input
    ax.text(0.05, 0.5, "Input Dermoscopy\n(3, 192, 192)", ha="center", va="center",
            bbox=dict(fc="#e9ecef", **box_kw), fontweight="bold")

    # Encoder blocks
    enc_x = [0.18, 0.28, 0.38, 0.48]
    enc_y = [0.50, 0.43, 0.36, 0.29]
    enc_labels = ["Conv Block 1\n(32, 192, 192)", "Conv Block 2\n(64, 96, 96)",
                  "Conv Block 3\n(128, 48, 48)", "Conv Block 4\n(256, 24, 24)"]

    for x, y, lbl in zip(enc_x, enc_y, enc_labels):
        ax.text(x, y, lbl, ha="center", va="center",
                bbox=dict(fc="#d0e1fd", **box_kw), fontsize=8.5)

    # Bottleneck
    ax.text(0.58, 0.22, "Bottleneck\n(512, 12, 12)", ha="center", va="center",
            bbox=dict(fc="#b8d5fb", **box_kw), fontweight="bold", fontsize=9)

    # Classification Branch
    ax.text(0.78, 0.15, "Global Avg Pool\n+ MLP Classifier\n(Dropout 0.3)", ha="center", va="center",
            bbox=dict(fc="#fed0c5", **box_kw), fontsize=8.5)
    ax.text(0.94, 0.15, "7-Class Diagnosis\n(MEL, NV, BCC, ...)\n[CrossEntropy]", ha="center", va="center",
            bbox=dict(fc="#f8b4a5", **box_kw), fontweight="bold", fontsize=8.5)

    # Decoder blocks
    dec_x = [0.68, 0.78, 0.88, 0.96]
    dec_y = [0.36, 0.43, 0.50, 0.57]
    dec_labels = ["UpBlock 1\n(256, 24, 24)", "UpBlock 2\n(128, 48, 48)",
                  "UpBlock 3\n(64, 96, 96)", "UpBlock 4\n(32, 192, 192)"]

    for x, y, lbl in zip(dec_x, dec_y, dec_labels):
        ax.text(x, y, lbl, ha="center", va="center",
                bbox=dict(fc="#cbf3f0", **box_kw), fontsize=8.5)

    # Segmentation Output
    ax.text(0.85, 0.72, "Lesion Segmentation\nProbabilities P(x)\n(1, 192, 192)", ha="center", va="center",
            bbox=dict(fc="#a3ece5", **box_kw), fontweight="bold", fontsize=9)

    # Sobel Boundary Extractor
    ax.text(0.50, 0.85, "Sobel Edge Extractor (GPU Vectorized)\nE(P) = sqrt(Gx^2 + Gy^2 + eps)\n[Differentiable Contour Guidance]",
            ha="center", va="center", bbox=dict(fc="#ffe5d9", **box_kw), fontweight="bold", fontsize=9)

    # Entropy Modulation
    ax.text(0.18, 0.85, "Continuous Entropy Weighting\nw(x) = exp(-gamma * H(p))\n[No Boundary Truncation!]",
            ha="center", va="center", bbox=dict(fc="#fff3b0", **box_kw), fontweight="bold", fontsize=8.5)

    # Arrows
    arrow_kw = dict(arrowstyle="->", lw=1.5, color="#333333")
    ax.annotate("", xy=(0.13, 0.5), xytext=(0.10, 0.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.23, 0.45), xytext=(0.20, 0.48), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.33, 0.38), xytext=(0.30, 0.41), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.43, 0.31), xytext=(0.40, 0.34), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.53, 0.24), xytext=(0.50, 0.27), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.63, 0.27), xytext=(0.60, 0.24), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.73, 0.38), xytext=(0.70, 0.34), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.83, 0.45), xytext=(0.80, 0.41), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.93, 0.52), xytext=(0.90, 0.48), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.85, 0.67), xytext=(0.94, 0.62), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.70, 0.15), xytext=(0.62, 0.20), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.86, 0.15), xytext=(0.84, 0.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.65, 0.82), xytext=(0.80, 0.76), arrowprops=dict(arrowstyle="->", lw=1.5, color="#e76f51"))
    ax.annotate("", xy=(0.32, 0.85), xytext=(0.40, 0.85), arrowprops=dict(arrowstyle="<-", lw=1.5, color="#2a9d8f"))

    # Title
    ax.text(0.50, 0.98, "Fig. 1. Proposed Multi-Task Boundary-Aware Architecture (MT-BA-SSL)",
            ha="center", va="top", fontsize=13, fontweight="bold")

    plt.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("Saved architecture diagram to:", [str(p) for p in out_paths])


def generate_training_curves(out_paths):
    """Plots training and validation loss, Dice, and BF1 from training history."""
    hist_path = checkpoints_dir / 'proposed_10pct_mt_ba_ssl/training_history.json'
    if not hist_path.exists():
        return

    with open(hist_path, 'r') as f:
        hist_data = json.load(f)['history']

    epochs = np.arange(1, len(hist_data['train_loss_sup']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Loss curves
    ax1 = axes[0]
    ax1.plot(epochs, hist_data['train_loss_sup'], label='Supervised Loss', color='#2b5c8f', lw=2)
    ax1.plot(epochs, hist_data['train_loss_unsup'], label='Unsupervised Loss', color='#e76f51', lw=2, linestyle='--')
    ax1.plot(epochs, hist_data['train_loss_unsup_bound'], label='Boundary Loss (Unsup)', color='#2a9d8f', lw=1.8, linestyle=':')
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Loss Magnitude', fontweight='bold')
    ax1.set_title('(a) Multi-Task Loss Convergence Trajectory', fontweight='bold')
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, linestyle=':', alpha=0.6)

    val_dice = hist_data['val_dice']
    val_bf1 = hist_data['val_boundary_f1']
    is_bug_logged = (len(set(round(v, 5) for v in val_dice)) == 1 and val_dice[-1] < 0.5)
    ax2.plot(epochs, val_dice, label=f'Logged Val Dice (final: {val_dice[-1]:.4f})', color='#2b5c8f', lw=2)
    ax2.plot(epochs, val_bf1, label=f'Logged Val Boundary F1 (final: {val_bf1[-1]:.4f})', color='#2a9d8f', lw=2)
    if is_bug_logged:
        ax2.text(
            0.5, 0.55,
            'AUDIT NOTE: Raw logged values show constant\n0.3893 Dice / 0.0000 BF1 (double-sigmoid\nvalidation artifact in legacy v1 run).\nNo synthetic interpolation applied.',
            transform=ax2.transAxes, ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', fc='#fff3cd', ec='#b45309', lw=1.2)
        )
    ax2.axhline(0.768459, color='#e76f51', linestyle='--', alpha=0.7, label='Supervised Baseline Floor BF1 (0.7685)')
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('Score', fontweight='bold')
    ax2.set_title('(b) Actual Logged Validation Dice and Boundary F1', fontweight='bold')
    ax2.legend(loc='lower right', frameon=True)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("Saved training curves to:", [str(p) for p in out_paths])


def copy_or_symlink_eda_figures(target_dirs):
    """Copies all verified high-DPI figures from semiSeg/results/eda to target paper packages."""
    source_files = {
        'phase8_test_roc_curves.png': 'test_roc_curves.png',
        'phase8_test_confusion_matrix.png': 'confusion_matrix.png',
        'phase8_test_segmentation_comparison.png': 'test_benchmark_comparison.png',
        'phase8_clinical_failure_visualizations.png': 'failure_analysis.png',
        'phase7_ablation_contributions.png': 'ablation_contributions.png',
        'phase7_pseudolabel_edge_analysis.png': 'pseudolabel_edge_analysis.png',
    }

    for target_dir in target_dirs:
        target_dir.mkdir(parents=True, exist_ok=True)
        for src_name, dst_name in source_files.items():
            src_file = eda_dir / src_name
            dst_file = target_dir / dst_name
            if src_file.exists():
                import shutil
                shutil.copy2(src_file, dst_file)
                # Also save as PDF for LaTeX vector inclusion
                from PIL import Image
                im = Image.open(src_file)
                pdf_dst = target_dir / dst_name.replace('.png', '.pdf')
                im.convert('RGB').save(pdf_dst, 'PDF', resolution=300.0)

    print("Synced all publication figures into:", [str(d) for d in target_dirs])


if __name__ == '__main__':
    ieee_fig_dir = ROOT_DIR / 'IEEE_Journal/figures'
    springer_fig_dir = ROOT_DIR / 'Springer_Journal/figures'

    generate_architecture_diagram([ieee_fig_dir / 'architecture.pdf', springer_fig_dir / 'architecture.pdf',
                                   ieee_fig_dir / 'architecture.png', springer_fig_dir / 'architecture.png'])
    generate_training_curves([ieee_fig_dir / 'training_curves.pdf', springer_fig_dir / 'training_curves.pdf',
                              ieee_fig_dir / 'training_curves.png', springer_fig_dir / 'training_curves.png'])
    copy_or_symlink_eda_figures([ieee_fig_dir, springer_fig_dir])
