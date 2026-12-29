# Statistical Analysis & Verification Report

This report documents every statistical calculation verified locally and explicitly marks claims that cannot be verified without full per-image predictions on the 1,503 test samples.

---

## 1. Classification Consistency & Confidence Intervals (VERIFIED from `phase8_test_multitask_disease_metrics.json`)

**Source:** `semiSeg/results/phase8_test_multitask_disease_metrics.json` (legacy `proposed_10pct_mt_ba_ssl`, `n = 1,503`, image-level split).  
**All internal confusion-matrix arithmetic checks PASSED** (`sum = 1,503`, `trace = 1,122`, `accuracy = 0.746507`, exact match to JSON `overall_accuracy`, `Sensitivity`, `Specificity`, and `Support`).

| Class | Support | Predicted | TP | Precision | Sensitivity (95% Wilson CI) | Specificity (95% Wilson CI) | F1-Score | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AKIEC` | 49 | 57 | 22 | 0.3860 | 0.4490 (0.3185–0.5869) | 0.9759 (0.9667–0.9827) | 0.4151 | 0.9531 |
| `BCC` | 77 | 59 | 34 | 0.5763 | 0.4416 (0.3359–0.5527) | 0.9825 (0.9742–0.9881) | 0.5000 | 0.9519 |
| `BKL` | 165 | 114 | 67 | 0.5877 | 0.4061 (0.3340–0.4824) | 0.9649 (0.9536–0.9735) | 0.4803 | 0.8673 |
| `DF` | 17 | **0** | **0** | 0.0000 | **0.0000 (0.0000–0.1843)** | 1.0000 (0.9974–1.0000) | **0.0000** | 0.7948 |
| `MEL` | 167 | 146 | 64 | 0.4384 | 0.3832 (0.3129–0.4588) | 0.9386 (0.9244–0.9503) | 0.4089 | 0.8482 |
| `NV` | 1,006 | 1,127 | 935 | 0.8296 | 0.9294 (0.9119–0.9437) | 0.6137 (0.5702–0.6554) | 0.8767 | 0.9039 |
| `VASC` | 22 | **0** | **0** | 0.0000 | **0.0000 (0.0000–0.1487)** | 1.0000 (0.9974–1.0000) | **0.0000** | 0.8457 |
| **Macro Avg** | 1,503 | — | — | **0.4026** | **0.3728 (Bal. Acc.)** | **0.9251** | **0.3830** | **0.8807** |
| **Weighted Avg** | 1,503 | — | — | **0.7106** | **0.7465 (Acc.)** | **0.7291** | **0.7241** | **0.8956** |

**Key Interpretations:**
- **Overall Accuracy:** `74.65%` (`1,122 / 1,503`; 95% Wilson CI: **`72.39%–76.79%`**).
- **Majority-Class (`NV`) Baseline:** Always predicting `NV` yields `1,006 / 1,503 = 66.93%` accuracy. The model improves by only **`+7.72 pp`** over the trivial majority baseline.
- **Severe Rare-Class Collapse:** Both `DF` (`n = 17`) and `VASC` (`n = 22`) received **zero predictions** (`0.0%` recall).
- **Melanoma Failure Count:** Actual misses = `167 - 64 = 103` (`61.7%` miss rate); `84` melanomas (`50.3%`) were predicted as `NV`. (`phase8_clinical_failure_cases.json` erroneously logged `161` misses due to `pred_cls != 0` instead of `!= 4`.)
- **Original PDF Table 10 Discrepancy:** The original PDF garbled per-class rows (implying `1,086 / 1,503 = 72.26%` accuracy and Macro F1 `0.3870`) while retaining the true summary numbers (`74.65%`, `0.3830`, `0.7241`, `0.8807`).
- **Original PDF Table 9 Discrepancy:** Reported `Disease Macro-F1` values (`0.3624, 0.3580, 0.3695, 0.3712, 0.4120`) for **segmentation-only** baselines that never had trained classification heads. **Withdrawn.**
- **Missing Calibration Metrics:** Because per-sample raw logits/probabilities CSV/NPZ files were not saved, **PR-AUC, Expected Calibration Error (ECE), Brier score, and reliability diagrams cannot be recomputed** until full test inference is re-run.

---

## 2. Recomputed Shannon-Entropy TOPSIS Audit (VERIFIED)

**Source:** `semiSeg/results/phase3_model_comparison_100epochs.csv` + verified CPU complexity (`results/complexity/verified_model_complexity_cpu.csv`).  
Criteria: benefit = `[Val Dice, Val IoU, Boundary F1, Val Precision]`; cost = `[Params (M), GFLOPs, Sec/Epoch]`.

| Model | Val Dice | Val IoU | BF1 | Params (M) | GFLOPs | Sec/Ep | Recomputed `S+` | Recomputed `S-` | **True Entropy-TOPSIS `C*`** | Rank | NB04 Manual Sum (Rank) | Orig. PDF T6 (Rank) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AttentionUNet` | 0.9209 | 0.8672 | 0.7615 | 1.84 | 3.49 | 16.91 | 0.0561 | 0.1286 | **0.6963** | **1** | 0.6032 (2) | 0.8142 (2) |
| `UNet` | 0.9232 | 0.8713 | 0.7685 | 1.97 | 3.94 | 16.25 | 0.0626 | 0.1261 | **0.6684** | **2** | 0.8571 (1) | 0.9705 (1) |
| `DeepLabV3Plus` | 0.9211 | 0.8668 | 0.7538 | 1.15 | 23.56 | 60.85 | 0.1322 | 0.0698 | **0.3453** | **3** | 0.5514 (3) | 0.3820 (3) |
| `FPN` | 0.9151 | 0.8587 | 0.7520 | 0.79 | 21.92 | 116.54 | 0.1457 | 0.0759 | **0.3426** | **4** | 0.2000 (4) | 0.2915 (4) |

**Finding:** Original Notebook 04 did **not** implement Shannon-entropy TOPSIS; it used hardcoded min-max weights (`0.35, 0.25, 0.20, 0.10, 0.10`). Original PDF Table 6 matches neither calculation. Under true Shannon-entropy weighting across accuracy + efficiency criteria, `AttentionUNet` narrowly ranks #1 (`0.6963` vs `0.6684`), demonstrating why TOPSIS rankings are sensitive to criterion selection and weighting.

---

## 3. Cosine Annealing Learning Rate Audit (Orig. Table 7)

Formula (Eq. 29 in original PDF): $\eta(t) = \eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})(1 + \cos(\pi t / T_{\max}))$ with $T_{\max}=75$, $\eta_0=10^{-3}$, $\eta_{\min}=10^{-6}$.  
Every single LR reported in original PDF Table 7 disagrees substantially (1.5×–2.8× off; see `results/audit/table7_lr_discrepancy_audit.csv`):
- `UNet` ep 58: reported `2.45e-4`, formula `1.22e-4` (actual checkpoint trained `T_max=100`, best ep `80`).
- `Pseudo-Labeling` ep 44: reported `5.82e-4`, formula `3.66e-4` (actual checkpoint trained `T_max=50`, best ep `44`).
- `MT-BA-SSL` ep 66: reported `1.02e-4`, formula `0.36e-4` (actual checkpoint trained **`50` epochs**, `lr=3e-4 → 1e-6`, no epoch 66 existed!).

---

## 4. Wilcoxon Signed-Rank Test (`p < 0.01`) — **NOT VERIFIABLE / WITHDRAWN**

- Original manuscript Sec IX-A and README claimed `p < 0.01` (Wilcoxon signed-rank test) for MT-BA-SSL boundary superiority over the supervised floor.
- **Audit result:** Zero statistical test scripts, zero per-image/per-lesion Dice or BF1 arrays, and zero test output files exist anywhere in the repository or git history.
- **Action taken:** Claim **withdrawn** from the revised manuscript. Additionally, future tests on HAM10000 **must** aggregate or cluster by `lesion_id` to satisfy sample independence, apply paired bootstrap CIs + effect sizes (e.g., rank-biserial correlation / Cohen's *d*), and adjust for multiple comparisons (Holm–Bonferroni).

---

## 5. Multi-Seed Variability & Sample Size Limitations
- All historical training runs used a **single random seed (`SEED = 42`)**. No run-to-run variance estimates (initialization, labeled-subset draw, or split variability) exist.
- Because the full dataset and GPU are unavailable locally, multi-seed runs (`≥3` seeds) are scheduled as P1 in `EXPERIMENT_EXECUTION_PLAN.md`.

---

## 6. Exploratory 7-Sample Demo Diagnostics (NOT a Benchmark!)

Evaluated locally on the 7 included demo images (`4` train-unlabeled, `1` val, `2` test; `results/demo_verification/`). Reported strictly as pipeline verification and illustrative behavior:
- At `τ = 0.90`, boundary band `w = 2 px`: `FixMatch_10pct` excluded **`27.44%`** of boundary pixels vs **`7.69%`** non-boundary (pseudo-label accuracy: `64.92%` all boundary, `68.51%` kept boundary, vs `94.34%` non-boundary).
- `MeanTeacher_10pct` excluded `33.43%` boundary vs `12.20%` non-boundary; `UNet_10pct` excluded `22.58%` vs `8.53%`; `Proposed_MT_BA_SSL_10pct` excluded `9.48%` vs `10.29%`.
- **Important caveat on shrinkage claim:** On these 7 demo cases, ALL 10% models had mean `area_ratio > 1.0` (`1.24–1.39`) and positive mean signed boundary displacement (`+4.6 to +7.9 px`), i.e., **over-segmentation rather than inward shrinkage**. Full-cohort measurement is mandatory before asserting systematic inward shrinkage.
