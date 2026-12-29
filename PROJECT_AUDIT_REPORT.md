# Project Audit Report — MT-BA-SSL

**Audit Date:** December 29, 2026  
**Audited Branch:** `main` (preserved unmodified); revisions applied on `revision/audit-and-fix`  
**Original Manuscript Recovered:** `manuscript/original/FDM_JOURNAL_original.pdf` (20 pages, deleted in commit `916c4ca`; formatted in **IEEE Access**, *not* Springer; no `.tex` or `.bib` sources exist in repository history).

> **Executive Verdict:** **Not currently publication-ready.** While the core research hypothesis (boundary-pixel exclusion under static confidence thresholds in dermoscopic SSL) is plausible and the codebase contains real trained checkpoints for supervised and classical SSL baselines, the audit uncovered **critical implementation bugs, unfair capacity/budget comparisons, hardcoded ablation rows, a fabricated linear convergence plot, copied test-into-validation tables, garbled per-class classification rows, an image-level (not lesion-level) data split, missing full dataset images locally (only 7 demo pairs present), and unsupported statistical/hardware claims.**

---

## 1. Status Classification Key

- **VERIFIED:** Implemented, completed, and reproduced from primary evidence in this environment.
- **EXISTS_UNVERIFIED:** Files/checkpoints exist, but cannot be fully reproduced locally or contain methodological flaws (e.g., image-level split).
- **PARTIALLY_COMPLETE:** Some evidence exists, but key controls/analyses are missing.
- **INCORRECT:** Identifiable bugs, mathematical errors, fabricated/hardcoded artifacts, or factual contradictions.
- **MISSING:** Not implemented or not executed.
- **NOT_FEASIBLE:** Cannot be executed in this environment due to missing data, hardware, or compute (explicitly justified).

---

## 2. Component-by-Component Audit Summary

| Component | Audit Status | Key Finding | Evidence Location |
|---|---|---|---|
| Repository & Checkpoints | **EXISTS_UNVERIFIED** | 29 checkpoint directories exist; 24 contain `best_model.pth`. All 9 core checkpoints load and execute cleanly on CPU. | `results/audit/checkpoint_inventory.csv` |
| Full HAM10000 Images & Masks | **MISSING / NOT_FEASIBLE** | Only **7 demo images & 7 masks** exist locally (`images/`, `masks/`). Remaining 10,008 pairs are absent. | `images/`, `masks/` |
| Dataset Split (`train/val/test`) | **INCORRECT** | Manuscript/README claim *patient/lesion-level* stratification. Actual code (`02_phase2_dataset_preparation.ipynb` Cell 6) ran **image-level** `train_test_split` with no `lesion_id` (`GroundTruth.csv` lacks `lesion_id`). | `DATASET_AND_LEAKAGE_AUDIT.md` |
| SSL Nested Subsets | **PARTIALLY_COMPLETE** | `labeled_10 ⊂ labeled_20 ⊂ labeled_30`, but `labeled_50` is **not nested** (`2038/2103` overlap with `labeled_30`). | `DATASET_AND_LEAKAGE_AUDIT.md` |
| `DiceLoss` & `MultiTaskLoss` | **INCORRECT** (Fixed in v2) | **Double-sigmoid bug**: `proposed_losses.py:149`, `proposed_ssl.py:182`, and `ssl.py:211` passed sigmoid probabilities into `DiceLoss(from_logits=True)`. Perfect logits yielded `loss_dice = 0.3447` instead of `~0.0`. | `tests/test_audit_fixes.py` |
| `ProposedSSLTrainer` (EMA & Logging) | **INCORRECT** (Fixed in v2) | Legacy v1 had **no EMA teacher** (self-consistency only), logged constant `val_dice=0.3893, BF1=0.0000` for all 50 epochs, and selected `last_model.pth` (epoch 50). | `semiSeg/checkpoints/proposed_10pct_mt_ba_ssl/training_history.json` |
| Architecture Capacity Fairness | **INCORRECT** | Legacy baselines & classical SSL used `UNet[16,32,64,128]` (**1.966M params, 3.94 GFLOPs**). Legacy MT-BA-SSL v1 used `MultiTaskUNet[32,64,128,256]` (**7.916M params, 15.69 GFLOPs**) — **4.03× larger**. | `results/complexity/verified_model_complexity_cpu.csv` |
| Architecture Description vs Code | **INCORRECT** | Manuscript states LeakyReLU(0.01), `Linear(512→128→7)`, reflection padding + min-max Sobel scaling. Actual code uses `ReLU`, `BatchNorm1d`, `Dropout(0.15)`, zero-padding + `/4.0` clamp. | `semiSeg/src/proposed_model.py`, `proposed_losses.py` |
| Augmentation Alignment | **VERIFIED** (code) / **INCORRECT** (text) | `SSLWeakStrongTransform` shares geometry (`flips`, `±15°` rot.) so weak & strong views **are** spatially aligned. Manuscript Table 3 inaccurately claims `±45°`, elastic warp, Cutout, AutoContrast, Sharpness. | `semiSeg/src/transforms.py`, `tests/test_audit_fixes.py` |
| Entropy Clamp (`β_min = 0.20`) | **INCORRECT** (dead code) | At `γ = 1.5`, `min_p exp(-1.5·H(p)) = exp(-1.5) = 0.22313 > 0.20`. Lower clamp never activates. | `results/figures/fig2_entropy_weighting_analysis.png` |
| Cosine Annealing LR (Orig. Table 7) | **INCORRECT** | All 9 reported LRs at `E_best` disagree with cosine formula (`T_max=75, η_0=1e-3, η_min=1e-6`), e.g. ep 58 reported `2.45e-4` vs `1.22e-4`. | `results/audit/table7_lr_discrepancy_audit.csv` |
| Val vs Test Duplication (Orig. Tables 4/5/7/9) | **INCORRECT** | Original PDF copied `phase8_test_set_benchmark.csv` test numbers into validation Tables 4/5/7, and fabricated MT-BA-SSL Val `0.9278 / 0.7915` at Epoch 66 (run lasted 50 epochs). | `results/figures/fig4_val_vs_test_discrepancy.png` |
| Ablation Matrix (`phase7_ablation_matrix.csv`) | **INCORRECT / MISSING** | `07_phase7_ablation_studies.ipynb` Cell 20 **hardcoded** ablation rows (`0.9198, 0.9211, 0.9189`). Checkpoints `no_multitask` and `static_tau` **do not exist**; `no_boundary` ran **only 1 epoch** (`0.7495` Dice). | `semiSeg/checkpoints/ablation_10pct_no_boundary/` |
| Training Curve Plot (`generate_paper_figures.py`) | **INCORRECT** (Fixed) | Lines 158–159 used **`np.linspace(0.7495, 0.920457, len(epochs))`** to draw a synthetic convergence line when raw logs showed constant `0.3893`. Removed. | `semiSeg/src/generate_paper_figures.py` |
| Classification Table 10 & `phase8` JSON | **INCORRECT** (PDF) / **VERIFIED** (JSON arith.) | Authoritative JSON CM sums to `1,503`, diag=`1,122` (`74.65%`), Macro AUC=`0.8807`, Macro F1=`0.3830`, **DF=0.0%, VASC=0.0% recall**. PDF Table 10 garbled per-class rows (implies `72.26%`). PDF Table 9 invented Macro-F1 for seg-only baselines. | `results/statistics/verified_classification_per_class.csv` |
| Melanoma Miss Counter (`test_evaluation.py:393`) | **INCORRECT** (Fixed) | Checked `pred_cls != 0` (`AKIEC`) instead of `!= 4` (`MEL`), reporting `161/167` misses instead of actual **`103/167`** (84 predicted `NV`). | `semiSeg/src/test_evaluation.py` |
| Melanoma Threshold `τ_mel = 0.15` | **EXISTS_UNVERIFIED / INVALID** | No script or logits exist to verify `83.83%` sensitivity; explicitly motivated by test-set error inspection (post-hoc exposure). | `phase8_test_multitask_disease_metrics.json` |
| TOPSIS Backbone Ranking (Orig. Table 6) | **INCORRECT** | Notebook 04 used a manual min-max weighted sum, not Shannon-entropy TOPSIS. Recomputed true Entropy-TOPSIS ranks **AttentionUNet #1** (`0.6963`) over U-Net (`0.6684`). | `results/statistics/recomputed_topsis_analysis.csv` |
| Wilcoxon Test (`p < 0.01`) | **NOT_FEASIBLE** | Zero scripts or paired per-image predictions exist; cannot verify without full 1,503 test images/masks. | `EXPERIMENT_REGISTRY.csv` |
| Hardware Latency Claims (Orig. Table 11) | **NOT_FEASIBLE / REMOVED** | No logs/scripts for RTX 4070, Apple M2, Intel i7-13700H, or Raspberry Pi 4. Only 4-thread CPU timing is verified locally. | `results/complexity/verified_model_complexity_cpu.csv` |
| Ethics Protocol Number (Orig. Sec XIV) | **INCORRECT** (Fixed) | Reported UQ Protocol `2009001579`. Primary HAM10000 paper (Tschandl et al., 2018, PMC6091241) reports **`2017001223`** (Vienna `1804/2017`). | `manuscript/revised/main.tex` |
| Streamlit CAD App (`app.py`, `semiSeg/app.py`) | **INCORRECT** (Fixed) | Contained biopsy/excision/SLNB/margin advice, uncalibrated `px_to_mm=0.033`, fabricated vignettes, no clinical disclaimer. Revised as research prototype. | `app.py`, `semiSeg/app.py` |
| Modern SSL Baselines / Multi-Seed / External Val | **NOT_FEASIBLE** | Requires full HAM10000 + PH2/ISIC downloads and GPU hardware (environment has 4 CPU cores, no GPU, 7 demo images). | `EXPERIMENT_EXECUTION_PLAN.md` |

---

## 3. Summary of Preserved Valid Artifacts & Code Fixes Applied

1. **Preserved unmodified:** `main` git branch, all 29 checkpoint directories under `semiSeg/checkpoints/`, all original CSV/JSON files under `semiSeg/results/`, recovered `manuscript/original/FDM_JOURNAL_original.pdf`, and `manuscript/original/README_original.md`.
2. **Fixed in code (`revision/audit-and-fix`):** `losses.py`, `proposed_losses.py`, `proposed_ssl.py`, `ssl.py`, `metrics.py`, `test_evaluation.py`, `train_proposed.py`, `train_ablations.py`, `generate_paper_figures.py`, `plot_phase7_ablations.py`, `analyze_pseudolabel_boundaries.py`, `app.py`, `semiSeg/app.py`.
3. **Added:** `semiSeg/src/prepare_lesion_splits.py` (strict lesion-grouped + nested SSL splitting), `tests/test_audit_fixes.py` (9 automated unit/consistency tests), `results/audit/run_comprehensive_audit.py`, `results/audit/generate_verified_figures.py`, and `results/audit/build_registries.py`.

See `EXPERIMENT_REGISTRY.csv` / `.json` for full per-experiment traceability.
