# Independent Peer-Review Assessment Report

**Manuscript Title:** *Boundary-Aware Semi-Supervised Learning with Auxiliary Diagnostic Classification for Label-Efficient Skin Lesion Segmentation*  
**Authors (per recovered original draft):** Gurupriya M, Mummadi Hemanth Reddy, Chebrolu Sai Kumar (Amrita Vishwa Vidyapeetham, Bengaluru, India)  
**Review Date:** December 29, 2026  
**Reviewer Perspective:** Independent, skeptical SCI/SCIE medical image analysis reviewer  
**Simulated Editorial Recommendation:** **MAJOR REVISION** *(not ready for acceptance until full-dataset GPU re-execution under the corrected v2 pipeline is completed)*

---

## 1. Executive Summary

This revised manuscript transforms a deeply problematic original draft (originally formatted in IEEE Access style as `FDM_JOURNAL_original.pdf`) into a remarkably transparent, self-auditing working manuscript. The code-level corrections—fixing a double-sigmoid Dice bug, implementing a true detached EMA teacher, resolving a melanoma evaluation index bug, enabling matched-capacity comparisons (1.97M vs. 2.00M parameters), introducing lesion-grouped nested split generation, removing clinical treatment prescriptions from the Streamlit prototype, and reconciling classification/ethics/validation-vs-test discrepancies—are scientifically exemplary.

However, a **responsible SCI/SCIE reviewer cannot recommend acceptance** of the manuscript in its current state because **the core empirical claims supporting MT-BA-SSL v2 have not yet been executed on the full HAM10000 cohort**: only 7 demo images/masks and no GPU were available in the audit environment. Consequently, the manuscript properly withdraws invalidated legacy claims, but lacks controlled, multi-seed, lesion-grouped, capacity-matched empirical evidence demonstrating whether MT-BA-SSL v2 outperforms classical and modern SSL baselines.

---

## 2. Structured Review Matrix

| Evaluation Dimension | Rating | Assessment & Key Evidence |
|---|---|---|
| **1. Originality & Novelty** | Moderate / Narrow | Appropriately reframed: no longer claims novelty for U-Net, Sobel, Shannon entropy, EMA, or multi-task learning. Positions itself as a lightweight single-pass integration plus multi-band boundary-exclusion analysis. Differentiation against UPC (2023), CAC (2024), and BFA (2025) requires head-to-head empirical comparison. |
| **2. Scientific Significance** | Potentially Strong (Unproven) | Investigating boundary-pixel exclusion under static confidence thresholds in dermoscopy is scientifically relevant. Practical significance hinges on whether v2 yields measurable boundary gains (BF1, HD95, ASSD) at matched capacity without degrading region overlap. |
| **3. Methodological Correctness** | High (Code) / Incomplete (Experiments) | v2 codebase fixes the double-sigmoid bug (`DiceLoss(from_logits=False)` and `WeightedSoftDiceLoss`), adds detached EMA (`alpha=0.99`), documents that `beta_min=0.20` never activates at `gamma=1.5`, documents the `sqrt(1e-7)` Sobel background floor, and passes 9/9 automated unit tests (`tests/test_audit_fixes.py`). |
| **4. Experimental Fairness** | Critical Gap (Legacy) / Ready (v2) | Legacy v1 suffered a 4.03× capacity mismatch (7.92M vs. 1.97M), different learning rate (`3e-4` vs. `1e-3`), different epoch schedule (50 vs. 100), and double-sigmoid bug. Revised v2 provides matched-capacity `MultiTaskUNet[16,32,64,128]` (2.00M params), but has not been retrained yet. |
| **5. Data Leakage & Splits** | Critical Gap (Legacy) / Fixed (Script) | Archived splits used image-level `train_test_split` (missing `lesion_id`), `labeled_50` was not nested (`2,038/2,103` overlap with `labeled_30`), and the original draft inspected test-set melanoma errors (`tau_mel=0.15`). `semiSeg/src/prepare_lesion_splits.py` fixes grouping via 20-fold `StratifiedGroupKFold`, awaiting full `HAM10000_metadata.csv`. |
| **6. Statistical Robustness** | Insufficient | Zero per-sample prediction artifacts exist for legacy checkpoints; therefore prior Wilcoxon `p < 0.01` claims cannot be verified and are withdrawn. Only single-seed (`42`) legacy metrics exist. Multi-seed runs (`>= 3` seeds) with lesion-clustered paired bootstrap CIs and Wilcoxon tests with multiplicity correction are mandatory before publication. |
| **7. Reproducibility** | High (Audit & Code) | Complete audit trail (`EXPERIMENT_REGISTRY.csv/.json`, `MASTER_EXPERIMENT_RESULTS.csv/.json`, `CLAIM_TO_EVIDENCE_MATRIX.csv`, `REPRODUCIBILITY.md`, unit tests). Limited strictly by missing raw dataset files (10,008 images/masks) and missing GPU. |
| **8. Literature Coverage** | Good (Minor Metadata Gaps) | Covers foundational works (U-Net, Mean Teacher, FixMatch, HAM10000) and modern SSL (UA-MT, CCT, DTC, UPC, CAC, BFA, SegMan). **Action needed:** complete full author lists for `[1]` (`bfa2025patcog`) and `[9]` (`lu2023upc`) from publisher metadata. |
| **9. Clinical Claim Validity** | Strong (Properly Qualified) | All unsupported biopsy, surgical-margin, SLNB, follow-up, and millimeter-alert claims removed from both manuscript and Streamlit prototype. Explicitly disclaims clinical validation and reports DF/VASC `0.0%` recall collapse transparently. |
| **10. Mathematical Correctness** | High | Equations match `semiSeg/src/proposed_losses.py` and `proposed_ssl.py`. Double-sigmoid defect, inactive entropy clamp (`exp(-1.5)=0.2231 > 0.20`), and Sobel `sqrt(1e-7)` floor (`~0.0176` loss on identical masks) are explicitly verified and documented. |
| **11. Result Consistency** | High | Authoritative classification table matches `phase8_test_multitask_disease_metrics.json` exactly (`1,122/1,503 = 74.65%`, balanced acc. `37.28%`, macro F1 `0.3830`). Validation and test records are strictly separated. Zero fabricated curves or hardcoded ablations remain. |
| **12. Writing Quality & Format** | High (Working Draft) | Clear, concise, candid academic English; 12-page compiled PDF with zero LaTeX errors, zero Overfull `\hbox` warnings, and zero undefined references. **Action needed:** port from generic `article` class to target Springer journal's `sn-jnl.cls` template once venue is selected. |
| **13. Figure & Table Quality** | High | All 8 vector PDF figures are crisp, properly labeled, colorblind-friendly, and generated strictly from real data/code (`results/audit/generate_verified_figures.py`). Tables fit cleanly within margins with readable typography. |
| **14. Declarations & Ethics** | Partially Complete | Corrected University of Queensland ethics protocol from `2009001579` to verified `2017001223` (Tschandl et al., 2018; Vienna `1804/2017`). Author CRediT roles, formal research funding, and competing-interest declarations remain explicit placeholders pending author confirmation. |

---

## 3. Mandatory Actions Required Before Resubmission (Major Revision Checklist)

To elevate this manuscript from a **Major Revision** working draft to a submission-ready SCI/SCIE journal article, the following **P0/P1** actions must be executed once full HAM10000 (`10,015` images/masks + `HAM10000_metadata.csv`) and GPU compute (~14–21 GPU-hours per `EXPERIMENT_EXECUTION_PLAN.md`) are available:

1. **Generate and archive lesion-grouped nested splits** (`train/val/test` + `5% ⊂ 10% ⊂ 20% ⊂ 30% ⊂ 50%`) using `semiSeg/src/prepare_lesion_splits.py` and verify zero lesion overlap across splits (`leakage_verification_report.json`). Inspect/exclude the 2 corrupted full-frame masks (`ISIC_0026042`, `ISIC_0029819`).
2. **Execute capacity-matched MT-BA-SSL v2 and baselines** (`[16,32,64,128]`, same optimizer/budget/schedule, ≥3 independent seeds):
   - Supervised U-Net, Attention U-Net, DeepLabV3+, FPN (and optionally wide `[32,64,128,256]` U-Net ceiling).
   - Classical SSL: Pseudo-Labeling, Mean Teacher, corrected FixMatch-Seg.
   - Modern SSL (≥2 faithful/adapted reproductions): e.g., UA-MT, UPC, CAC, or BFA.
   - MT-BA-SSL v2 (with and without class-weighted CE / focal loss / semi-supervised classification head).
3. **Execute controlled ablation study & hyperparameter sensitivity** under the identical v2 protocol (replacing all withdrawn hardcoded Phase 7 rows), plus boundary-operator comparison (`sobel` vs. `morphological` vs. `laplacian`) and confidence-weighting comparison (`entropy_exp` vs. `entropy_linear` vs. `max_prob` vs. `uniform` vs. `hard_tau`).
4. **Re-test edge conservatism and boundary shrinkage on the full validation/test cohorts** across thresholds `τ ∈ {0.50, 0.70, 0.80, 0.85, 0.90, 0.95}` and band widths `w ∈ {1, 2, 3, 5}` px using saved per-sample probability maps. Report whether inward shrinkage actually occurs or whether errors reflect unbiased/outward boundary displacement.
5. **Save per-sample prediction artifacts** (segmentation masks/probabilities + classification logits/7-class probabilities) to compute:
   - Full segmentation metrics: Dice, IoU, BF1 (`1/2/3/5 px`), HD95 (px), ASSD (px), RAE, signed boundary displacement.
   - Classification metrics & calibration: Accuracy, Balanced Acc., Macro/Weighted F1, OvR ROC-AUC, PR-AUC, ECE, Brier score, reliability diagrams.
   - Paired lesion-clustered statistics: bootstrap 95% CIs, Wilcoxon signed-rank exact `p`-values, effect sizes, Holm–Bonferroni correction.
6. **External zero-shot validation:** Evaluate on PH2 and/or a verified non-overlapping ISIC segmentation evaluation set (explicitly deduplicated against HAM10000).
7. **Complete submission metadata:**
   - Retrieve full author lists for `bfa2025patcog` and `lu2023upc` from publisher metadata.
   - Confirm CRediT author contributions, research funding, and competing interests.
   - Transfer `manuscript/revised/main.tex` to the chosen Springer journal's official LaTeX class (`sn-jnl.cls`) and verify journal-specific guidelines.
   - Benchmark GPU/CPU inference latency cleanly (with hardware specs, batch size, warmup, synchronization) only on platforms actually tested.

---

## 4. Review-Cycle Log

- **Cycle 1 (Original PDF `FDM_JOURNAL_original.pdf`):** **Reject / Major Integrity Issues** — fabricated/hardcoded ablations, interpolated training curve, test-copied validation table, double-sigmoid bug, 4.03× capacity mismatch, garbled classification table, wrong ethics protocol, unsupported clinical prescriptions, unverified `p < 0.01` and multi-platform latencies.
- **Cycle 2 (Revised Working Manuscript `manuscript/revised/main.tex`):** **Major Revision** — all identified code, mathematical, classification-reporting, ethics, prototype, and visualization integrity errors have been resolved or explicitly withdrawn; remaining blockers are purely empirical/compute-dependent (full HAM10000 + `lesion_id` + GPU v2 multi-seed + modern SSL + external validation).
- **Cycle 3 (LaTeX & Visual Inspection Pass):** Fixed `algorithm.sty` compilation failure (replaced with framed Algorithm 1 box), fixed BibTeX sort key warning for `bfa2025patcog`, added `microtype` + `\allowbreak` + `\resizebox` to eliminate all `Overfull \hbox` warnings (0 errors, 0 Overfull `\hbox`, 0 undefined refs), and visually inspected all 12 rendered PDF pages.
