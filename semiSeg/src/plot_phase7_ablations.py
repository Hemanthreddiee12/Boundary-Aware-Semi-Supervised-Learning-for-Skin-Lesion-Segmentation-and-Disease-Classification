"""
Phase 7 Publication Figure Generator:
Creates comprehensive multi-panel ablation contribution and edge conservatism resolution plots.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[2]
results_dir = ROOT_DIR / 'semiSeg/results'
eda_dir = results_dir / 'eda'
eda_dir.mkdir(parents=True, exist_ok=True)

csv_path = results_dir / 'phase7_ablation_matrix.csv'
df = pd.read_csv(csv_path)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))

# -------------------------------------------------------------
# Panel 1: Boundary F1 vs Validation Dice Scatter Plot
# -------------------------------------------------------------
ax1 = axes[0]
colors_map = {
    'Supervised Baseline (UNet 10%)': ('#2b5c8f', 'o', 130),
    'Pseudo-Labeling Baseline 10%': ('#d95f02', '^', 110),
    'Mean Teacher Baseline 10%': ('#7570b3', 'D', 110),
    'FixMatch-Seg Baseline 10%': ('#e7298a', 's', 110),
    'Ablation 1: w/o Multi-Task (No-MT)': ('#e6ab02', 'v', 120),
    'Ablation 2: w/o Boundary Loss (No-BA)': ('#a6761d', 'p', 120),
    'Ablation 3: w/ Static Threshold (Static-Tau)': ('#666666', 'X', 120),
    'Full Proposed Method (MT-BA-SSL)': ('#1b9e77', '*', 320)
}

for _, row in df.iterrows():
    name = row['Model Variant']
    if name not in colors_map:
        continue
    color, marker, sz = colors_map[name]
    dice = row['Val Dice']
    bf1 = row['Boundary F1']
    ax1.scatter(dice, bf1, color=color, marker=marker, s=sz, edgecolors='black', linewidth=1.2, zorder=5, label=name)
    
    # Text offset
    dx = 0.00012
    dy = 0.0004
    if 'Proposed' in name:
        dy = 0.0005
        dx = -0.0016
    elif 'No-MT' in name:
        dy = -0.0009
    elif 'FixMatch' in name:
        dy = -0.0009
    elif 'Static-Tau' in name:
        dy = 0.0004
    ax1.annotate(name.replace(' Baseline', '').replace(' Method', ''), (dice, bf1), 
                 textcoords="offset points", xytext=(5, 3), fontsize=8.5, fontweight='bold')

sup_bf1 = 0.768459
ax1.axhline(sup_bf1, color='#2b5c8f', linestyle='--', alpha=0.7, label=f'Supervised Baseline Floor ({sup_bf1:.4f})')
ax1.set_title('A: Lesion Boundary F1 vs Validation Dice Tradeoff', fontsize=12, fontweight='bold')
ax1.set_xlabel('Validation Dice Score', fontsize=11, fontweight='bold')
ax1.set_ylabel('Boundary F1 Score', fontsize=11, fontweight='bold')
ax1.set_xlim(0.9180, 0.9240)
ax1.set_ylim(0.7610, 0.7760)
ax1.grid(True, linestyle=':', alpha=0.6)

# -------------------------------------------------------------
# Panel 2: Marginal Contribution Waterfall / Bar Chart (Delta BF1 vs Sup Floor)
# -------------------------------------------------------------
ax2 = axes[1]
plot_rows = df[df['Model Variant'].isin([
    'Pseudo-Labeling Baseline 10%',
    'FixMatch-Seg Baseline 10%',
    'Ablation 2: w/o Boundary Loss (No-BA)',
    'Ablation 3: w/ Static Threshold (Static-Tau)',
    'Ablation 1: w/o Multi-Task (No-MT)',
    'Full Proposed Method (MT-BA-SSL)'
])].copy()

labels = [
    'Pseudo-Labeling',
    'FixMatch-Seg',
    'w/o Boundary Loss',
    'Static tau=0.90',
    'w/o Multi-Task',
    'Full MT-BA-SSL'
]
deltas = [(r['Boundary F1'] - sup_bf1) * 100 for _, r in plot_rows.iterrows()]
bar_colors = ['#d95f02', '#e7298a', '#a6761d', '#666666', '#e6ab02', '#1b9e77']

bars = ax2.bar(labels, deltas, color=bar_colors, edgecolor='black', linewidth=1.2, width=0.55)
ax2.axhline(0.0, color='black', linewidth=1.2)

for bar, delta in zip(bars, deltas):
    h = bar.get_height()
    y_pos = h + 0.03 if h >= 0 else h - 0.07
    ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{delta:+.2f}%", 
             ha='center', va='bottom' if h < 0 else 'top', fontsize=10, fontweight='bold')

ax2.set_title('B: Delta Boundary F1 vs Supervised Floor (%)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Delta Boundary F1 (%)', fontsize=11, fontweight='bold')
ax2.set_ylim(-0.75, 0.75)
ax2.set_xticklabels(labels, rotation=25, ha='right', fontsize=9.5, fontweight='bold')
ax2.grid(True, linestyle=':', alpha=0.6)

# -------------------------------------------------------------
# Panel 3: Active Lesion Margin Pixel Retention (Root Cause Resolution)
# -------------------------------------------------------------
ax3 = axes[2]
fid_json = json.loads((results_dir / 'phase7_pseudolabel_fidelity.json').read_text())
retention_labels = ['Static Threshold\n(tau=0.90)', 'Entropy-Adaptive\nModulation (Ours)']
retention_vals = [
    float(fid_json['static_tau_boundary_retention_pct']),
    float(fid_json['entropy_adaptive_boundary_retention_pct'])
]
retention_colors = ['#d95f02', '#1b9e77']

bars3 = ax3.bar(retention_labels, retention_vals, color=retention_colors, edgecolor='black', linewidth=1.2, width=0.45)
for bar, val in zip(bars3, retention_vals):
    ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", 
             ha='center', va='bottom', fontsize=11, fontweight='bold')

ax3.set_title('C: Active Lesion Edge Pixel Retention Rate (%)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Boundary Pixels with Non-Zero Gradient (%)', fontsize=11, fontweight='bold')
ax3.set_ylim(0, 115)
ax3.axhline(100.0, color='#1b9e77', linestyle='--', alpha=0.5)

# Annotation callout
ax3.annotate('20.4% Boundary Pixels\nDiscarded to 0.0 Weight!\n(Induces Retraction)', 
             xy=(0, 79.6), xytext=(-0.25, 45),
             arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=6),
             fontsize=9, fontweight='bold', color='#b22222',
             bbox=dict(boxstyle="round,pad=0.3", fc="#ffe4e1", ec="#b22222", lw=1))

ax3.annotate('+20.4% Full Edge Gradient\nContinuous Supervision\n(Edge Conservatism Resolved)', 
             xy=(1, 100.0), xytext=(0.70, 65),
             arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=6),
             fontsize=9, fontweight='bold', color='#006400',
             bbox=dict(boxstyle="round,pad=0.3", fc="#e6ffe6", ec="#006400", lw=1))

ax3.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
out_path = eda_dir / 'phase7_ablation_contributions.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Publication-grade Phase 7 figure saved to: {out_path}")
