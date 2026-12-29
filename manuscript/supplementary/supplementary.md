# Supplementary Material — MT-BA-SSL Audit & Technical Details

## S1. Complete Audit Tables
- **Checkpoint Inventory (29 directories):** `results/audit/checkpoint_inventory.csv`
- **Table 7 Cosine Annealing LR Discrepancy:** `results/audit/table7_lr_discrepancy_audit.csv`
- **Verified Model Complexity & CPU Latency:** `results/complexity/verified_model_complexity_cpu.csv`
- **Recomputed Entropy-TOPSIS vs. Notebook 04 Manual Sum:** `results/statistics/recomputed_topsis_analysis.csv` and `recomputed_topsis_weights.json`
- **Authoritative Classification Metrics with 95% Wilson CIs:** `results/statistics/verified_classification_per_class.csv`
- **Legacy Invalidated Ablation Matrix (for audit transparency only):** `results/tables/FINAL_ABLATION_RESULTS_LEGACY_INVALIDATED.csv`

## S2. Exploratory 7-Sample Demo Diagnostics (Non-Benchmark)
- **Per-image metrics across 9 checkpoints:** `results/demo_verification/demo_7sample_per_image_metrics.csv`
- **Summary (NOT a benchmark):** `results/demo_verification/demo_7sample_summary_NOT_BENCHMARK.csv`
- **Threshold × band-width boundary exclusion sweep:** `results/demo_verification/demo_7sample_boundary_exclusion_summary.csv`
- **Per-sample 7-class probabilities (MT-BA-SSL v1):** `results/demo_verification/demo_7sample_classification.csv`

## S3. Exact Entropy Weight Table (`γ = 1.5, β_min = 0.20`)
| `p` | `H(p)` (bits) | `exp(-1.5·H(p))` | Clamped (`[0.20, 1.0]`) |
|---:|---:|---:|---:|
| 0.00 | 0.000002 | 0.999996 | 0.999996 |
| 0.01 | 0.080793 | 0.885866 | 0.885866 |
| 0.10 | 0.468996 | 0.494854 | 0.494854 |
| 0.25 | 0.811278 | 0.296142 | 0.296142 |
| 0.50 | 1.000000 | 0.223130 | 0.223130 |
| 0.90 | 0.468996 | 0.494854 | 0.494853 |
| 0.99 | 0.080793 | 0.885866 | 0.885866 |
| 1.00 | 0.000002 | 0.999996 | 0.999996 |

## S4. Legacy Double-Sigmoid Bug Reproduction
In legacy `DiceLoss(from_logits=True)`, passing probabilities `p = sigmoid(z)` applied a second sigmoid:
- Background `p = 0.0 → sigmoid(0.0) = 0.5000`
- Foreground `p = 1.0 → sigmoid(1.0) = 0.7311`
- Perfect binary logits (`±10`): `loss_bce = 0.000046`, **`loss_dice = 0.344662`** (fixed in v2 to **`0.000012`**).
