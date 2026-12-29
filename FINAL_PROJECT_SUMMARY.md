# Final Project Summary: Audit, Remediation, and Manuscript Revision

**Project:** Multi-Task Boundary-Aware Semi-Supervised Learning for Skin Lesion Segmentation and Diagnostic Disease Classification (`MT-BA-SSL`)  
**Repository Branch:** `revision/audit-and-fix` (`main` untouched; original files backed up under `manuscript/original/`)  
**Audit Date:** December 29, 2026  
**Simulated Publication-Readiness Verdict:** **Major Revision** *(codebase, tests, audit trail, prototype, and working manuscript are verified and clean; full-dataset GPU re-execution under v2 is required prior to SCI/SCIE submission)*

---

## 1. Environment & Resource Constraints

- **Hardware:** 4 vCPU cores, 15 GiB RAM, ~83 GB free disk, **no NVIDIA GPU**.
- **Software:** Python `3.12.16`, PyTorch `2.16.0+cpu`, `torchvision`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `pillow 13.0.0`, `pypdf`, `poppler-utils`, `texlive-*`.
- **Dataset availability:** Only **7 demo image–mask pairs** exist locally (`ISIC_0024306, 24310, 24312, 24318, 24329, 24331, 24370`). The remaining **10,008 raw images/masks** and **`HAM10000_metadata.csv`** (containing `lesion_id`) are absent.
- **No original `.tex`/`.bib` source** exists in git history; the original 20-page IEEE Access draft was recovered from `916c4ca^:FDM_JOURNAL.pdf`.

---

## 2. Master Component Status Table

| Research Component | Original Status | Issue Identified | Corrective Action | Final Status | Evidence Location |
|---|---|---|---|---|---|
| Original manuscript backup | DELETED in git HEAD | `FDM_JOURNAL.pdf` deleted in commit `916c4ca`; no `.tex`/`.bib` present | Recovered from `916c4ca^` and backed up PDF + original `README.md` | VERIFIED | `manuscript/original/FDM_JOURNAL_original.pdf`, `manuscript/original/README_original.md` |
| Dataset metadata & class counts | EXISTS_UNVERIFIED | Two full-frame masks (`ISIC_0026042`, `ISIC_0029819`); missing `HAM10000_metadata.csv` & 10,008 raw files | Verified metadata CSV totals (`10,015`), class counts, and 7 demo pairs | PARTIALLY_COMPLETE | `DATASET_AND_LEAKAGE_AUDIT.md`, `GroundTruth.csv` |
| Data splitting & leakage prevention | INCORRECT | Image-level `train_test_split` (no `lesion_id`); non-nested `labeled_50` (`2,038/2,103`); prior test-set exposure (`tau_mel=0.15`) | Implemented 20-fold `StratifiedGroupKFold(groups=lesion_id)` nested split generator; tested on synthetic cohorts | PARTIALLY_COMPLETE *(code VERIFIED; awaits full `HAM10000_metadata.csv`)* | `semiSeg/src/prepare_lesion_splits.py`, `tests/test_audit_fixes.py` |
| Weak/strong augmentation alignment | EXISTS_UNVERIFIED | Original PDF falsely claimed `±45°`, elastic warp, Cutout, AutoContrast, sharpness | Audited code: confirmed shared geometry (flips, `±15°`) + photometric-only strong view; verified IoU=`1.0000` | VERIFIED | `semiSeg/src/transforms.py`, `METHODOLOGY_VERIFICATION_REPORT.md` |
| Dice loss & SSL training loop | INCORRECT | **Double-sigmoid bug** in `MultiTaskLoss`, `ProposedSSLTrainer`, and FixMatch `ssl.py`; no EMA teacher in v1; unweighted val averaging | Added `DiceLoss(from_logits=False)` and `WeightedSoftDiceLoss`; rewrote `ProposedSSLTrainer` with detached EMA, sample-weighted val, separate boundary ramp-up, optional warm-up & operators | VERIFIED *(code/unit tests)*; v2 training NOT_FEASIBLE locally (no GPU/data) | `semiSeg/src/losses.py`, `semiSeg/src/proposed_losses.py`, `semiSeg/src/ssl.py`, `semiSeg/src/proposed_ssl.py`, `tests/test_audit_fixes.py` |
| Entropy weighting & Sobel boundary math | INCORRECT *(docs)* | `clamp(min=0.20)` never activates at `gamma=1.5` (`exp(-1.5)=0.2231`); `sqrt(1e-7)` floor yields `~0.0176` loss on identical masks; zero-pad `/4.0` Sobel | Added operator/weighting dispatchers; documented exact math & floor behavior; verified analytically & via unit tests | VERIFIED | `semiSeg/src/proposed_losses.py`, `manuscript/figures/fig2_entropy_weighting_analysis.pdf` |
| Model capacity & complexity | INCORRECT | **4.03× mismatch** (`MultiTaskUNet[32..256]` 7.92M vs. `UNet[16..128]` 1.97M); unverified GPU/M2/i7/RPi latencies | Measured exact params/GMACs/GFLOPs/MB & 4-thread CPU latency via PyTorch hooks; configured matched-capacity v2 (`2.00M`, `+1.64%`); removed unsupported hardware claims | VERIFIED | `results/complexity/verified_model_complexity_cpu.csv`, `results/tables/FINAL_COMPLEXITY_RESULTS.csv` |
| TOPSIS backbone ranking | INCORRECT | Original Table 6 (`0.9705, 0.8142, 0.3820, 0.2915`) matched neither entropy-TOPSIS nor NB04 manual sum | Recomputed true Shannon-entropy TOPSIS (`AttentionUNet #1: 0.6963`, `UNet #2: 0.6684`, `DeepLabV3+ #3: 0.3453`, `FPN #4: 0.3426`) | VERIFIED | `results/statistics/recomputed_topsis_analysis.csv`, `manuscript/figures/fig7_complexity_and_topsis.pdf` |
| Historical val vs. test tables | INCORRECT | Original Tables 4/5/7 copied test metrics into val tables and fabricated Epoch 66 score (`0.9278/0.7915`) for 50-epoch run; wrong cosine LRs | Separated actual stored val CSVs (`phase3/5/6`) from test CSV (`phase8_test_set_benchmark.csv`); audited LR discrepancy | VERIFIED *(records reconciled; legacy runs not controlled v2)* | `results/audit/table7_lr_discrepancy_audit.csv`, `results/tables/FINAL_SEGMENTATION_RESULTS.csv`, `manuscript/figures/fig4_val_vs_test_discrepancy.pdf` |
| Phase 7 ablations & training curve | INCORRECT | Hardcoded metrics in NB07 Cell 20; 2 missing checkpoints; 1-epoch run; `np.linspace` fabricated training curve | Withdrew hardcoded ablations; fixed plotting scripts to read real JSON/logs only with artifact warning annotations | INCORRECT *(withdrawn; v2 rerun queued)* | `results/tables/FINAL_ABLATION_RESULTS_LEGACY_INVALIDATED.csv`, `semiSeg/src/generate_paper_figures.py`, `semiSeg/src/plot_phase7_ablations.py` |
| Classification metrics & melanoma eval | INCORRECT | Original Table 10 garbled rows (`72.26%` implied) & wrong supports (`DF=18, VASC=21`); `test_evaluation.py` used `index 0` (AKIEC) instead of `index 4` (MEL); Table 9 invented seg-only F1 | Recomputed authoritative metrics from `phase8_test_multitask_disease_metrics.json` (`1,122/1,503=74.65%`, Bal. Acc. `37.28%`, Macro F1 `0.3830`, DF/VASC `0.00%`); fixed `mel_idx` bug; withdrew unverified `tau_mel=0.15` | VERIFIED *(CM arithmetic)*; calibration/logits MISSING | `results/statistics/verified_classification_per_class.csv`, `results/tables/FINAL_CLASSIFICATION_RESULTS.csv`, `semiSeg/src/test_evaluation.py`, `manuscript/figures/fig5_classification_matrix_and_metrics.pdf` |
| Detailed segmentation metrics | PARTIALLY_COMPLETE | Missing HD95, ASSD, RAE, signed boundary displacement, empty-mask handling | Implemented & tested `compute_detailed_segmentation_metrics_np` (including zero-offset signed boundary displacement fix) | VERIFIED *(code)*; full-cohort run NOT_FEASIBLE locally | `semiSeg/src/metrics.py`, `tests/test_audit_fixes.py` |
| Edge conservatism & shrinkage analysis | EXISTS_UNVERIFIED | Reported `20.40%` exclusion & inward shrinkage lacked full prediction artifacts | Executed smoke diagnostic on 7 demo images across `τ` and `w∈{1,2,3,5}` px (FixMatch `27.44%` vs. `7.69%`; area ratios `1.24–1.39` — no shrinkage in these 7 cases) | PARTIALLY_COMPLETE *(7-sample demo only; NOT benchmark)* | `results/demo_verification/demo_7sample_boundary_exclusion_summary.csv`, `manuscript/figures/fig6_demo7_edge_conservatism.pdf` |
| Statistical tests (`p < 0.01`) | MISSING / UNVERIFIED | Zero per-sample prediction files or Wilcoxon scripts exist | Withdrew unverified `p < 0.01` claim; specified lesion-clustered paired bootstrap & Wilcoxon plan | NOT_FEASIBLE *(awaits v2 per-sample predictions)* | `STATISTICAL_ANALYSIS_REPORT.md`, `EXPERIMENT_EXECUTION_PLAN.md` |
| Modern SSL & external validation | MISSING | No UA-MT/UPC/CAC/BFA baselines; no multi-seed (`≥3`); no PH2/ISIC zero-shot external validation | Completed updated literature matrix & execution plan (~14–21 GPU-hours); kept comparison matrix honest | NOT_FEASIBLE *(awaits full data & GPU)* | `LITERATURE_REVIEW_AND_NOVELTY_REPORT.md`, `EXPERIMENT_EXECUTION_PLAN.md` |
| CAD Streamlit prototype | INCORRECT *(unsafe claims)* | Contained biopsy/excision/SLNB/margin/follow-up instructions, uncalibrated `px_to_mm=0.033`, `≥6mm Alert`, fake clinical vignettes | Removed all clinical prescriptions & uncalibrated mm; added prominent non-clinical research prototype disclaimer; pixel-only morphometrics | VERIFIED | `app.py`, `semiSeg/app.py` |
| Ethics declaration | INCORRECT | Reported UQ Protocol No. `2009001579` | Verified primary HAM10000 paper (PMC6091241) and corrected to UQ Protocol No. **`2017001223`** & Vienna `1804/2017` | VERIFIED | `manuscript/revised/main.tex` (Declarations) |
| Revised manuscript & bibliography | INCORRECT *(original)* | IEEE Access format, inconsistent numbers, unverified claims, missing matrices | Rewrote clean 12-page working manuscript (`pdflatex` + `bibtex`, 0 errors, 0 Overfull `\hbox`, visually checked all 12 pages) + verified BibTeX + supplementary file | VERIFIED *(working draft; port to target Springer `sn-jnl.cls` after v2 runs)* | `manuscript/revised/main.tex`, `manuscript/revised/main.pdf`, `manuscript/bibliography/references.bib`, `manuscript/supplementary/supplementary.md` |

---

## 3. Summary of Key Scientific Outcomes

### What Was Already Correct
- `SSLWeakStrongTransform` genuinely shares geometric transformations between weak and strong views (spatial alignment preserved; IoU = `1.0000`).
- `UnlabeledDataset` genuinely withholds masks and diagnostic labels (`load_masks=False`).
- `phase8_test_multitask_disease_metrics.json` confusion matrix is internally self-consistent (`1,122 / 1,503 = 74.6507%`).
- All 9 archived legacy model checkpoints load cleanly on CPU.

### What Was Broken / Invalidated and Fixed or Withdrawn
- **Fixed in code:** double-sigmoid Dice bug, missing EMA teacher, unweighted validation epoch averaging, melanoma index bug (`0 → 4`), hardcoded Windows `ROOT_DIR` paths, fabricated `np.linspace` plot, hardcoded retention bar values, unsafe clinical instructions in `app.py` / `semiSeg/app.py`, missing lesion-grouped nested split script, missing detailed surface/displacement metrics.
- **Withdrawn from manuscript:** hardcoded Phase 7 ablations, fabricated training curve, Epoch 66 val score (`0.9278/0.7915`), test-copied validation table, unverified `tau_mel=0.15` (`83.83%`), unverified Wilcoxon `p < 0.01`, unverified RTX 4070 / Apple M2 / i7-13700H / RPi 4 latencies, garbled Table 10 rows, invented seg-only `Disease Macro-F1`, wrong Table 6 TOPSIS scores, wrong UQ ethics protocol (`2009001579 → 2017001223`).

### Original vs. Verified Historical Records (Protocol Differences Explained)
- Legacy `MT-BA-SSL v1` (`0.9274` Test Dice, `0.7908` Test BF1) is **NOT** directly comparable to `UNet 10%` (`0.9266` / `0.7813`) or `Mean Teacher` (`0.9272` / `0.7807`) because v1 used **4.03× more parameters** (`7.92M` vs. `1.97M`), different LR (`3e-4`), different epoch count (`50` vs. `100`), image-level splits, double-sigmoid bug, and no EMA.
- `UNet 100%` ceiling recorded `0.9402 / 0.8144` (val) and `0.9435 / 0.8262` (test).
- Legacy v1 classification head achieved `74.65%` accuracy (`+7.72 pp` over `66.93%` NV majority baseline), `37.28%` balanced accuracy, `0.3830` macro F1, `0.8807` macro OvR AUC, and `0.00%` recall on DF (`n=17`) and VASC (`n=22`).

### Reused vs. Retrained vs. Infeasible
- **Reused (read-only historical artifacts):** All 9 legacy checkpoints (`semiSeg/checkpoints/*`), archived CSVs/JSONs (`phase3/5/6/8`), `GroundTruth.csv`, 7 demo images/masks.
- **Newly executed locally (CPU, deterministic):** `tests/test_audit_fixes.py` (9/9 passed), `results/audit/run_comprehensive_audit.py` (complexity, TOPSIS, CM verification, LR audit, 7-sample demo diagnostics), `results/audit/generate_verified_figures.py` (8 PDF+PNG figures), `results/audit/build_registries.py` (26 registry entries, 27 master result rows, 12 claim-to-evidence mappings, 5 `FINAL_*.csv` tables), LaTeX compilation (12 pages).
- **Infeasible locally (scheduled in `EXPERIMENT_EXECUTION_PLAN.md`, ~14–21 GPU-hours):** Full HAM10000 download (`10,008` missing images/masks + `HAM10000_metadata.csv`), lesion-grouped v2 training across label fractions & ≥3 seeds, modern SSL baselines (UA-MT, UPC, CAC, BFA), controlled ablations & sensitivity sweeps, boundary operator/weighting comparisons, full-cohort edge conservatism/shrinkage tests, paired lesion-clustered statistical testing, external zero-shot validation (PH2 / deduplicated ISIC).

---

## 4. Honest Publication-Readiness Assessment

**Current Verdict:** **Major Revision** (do NOT submit in the current pre-execution state).  
The repository, audit evidence, corrected MT-BA-SSL v2 codebase, unit tests, safe prototype, and clean 12-page working manuscript are completely ready for full-scale GPU execution. Running the P0/P1 protocol in `EXPERIMENT_EXECUTION_PLAN.md` on the complete HAM10000 dataset with `lesion_id` metadata, retrieving the missing author lists for `bfa2025patcog` and `lu2023upc`, confirming CRediT/funding/COI declarations, and porting `main.tex` to the chosen Springer journal's `sn-jnl.cls` template will close all remaining blockers.

---

## 5. Complete Deliverables Index (22/22 Files)

1. `PROJECT_AUDIT_REPORT.md`
2. `EXPERIMENT_EXECUTION_PLAN.md`
3. `EXPERIMENT_REGISTRY.csv` (26 entries)
4. `EXPERIMENT_REGISTRY.json` (26 entries)
5. `DATASET_AND_LEAKAGE_AUDIT.md`
6. `METHODOLOGY_VERIFICATION_REPORT.md`
7. `MASTER_EXPERIMENT_RESULTS.csv` (27 rows)
8. `MASTER_EXPERIMENT_RESULTS.json` (27 rows)
9. `STATISTICAL_ANALYSIS_REPORT.md`
10. `LITERATURE_REVIEW_AND_NOVELTY_REPORT.md`
11. `CLAIM_TO_EVIDENCE_MATRIX.csv` (12 claims)
12. Verified plots & tables (`manuscript/figures/*.pdf`, `results/figures/*.png`, `results/tables/FINAL_*.csv`)
13. Updated source code (`semiSeg/src/*`, `tests/test_audit_fixes.py`)
14. `REPRODUCIBILITY.md`
15. Updated research prototype (`app.py`, `semiSeg/app.py`)
16. `manuscript/revised/main.tex`
17. `manuscript/bibliography/references.bib`
18. `manuscript/revised/main.pdf` (12 pages, compiled cleanly)
19. `manuscript/supplementary/supplementary.md`
20. `FINAL_PEER_REVIEW_REPORT.md`
21. `FINAL_PROJECT_SUMMARY.md`
22. `MANUSCRIPT_CHANGELOG.md`
