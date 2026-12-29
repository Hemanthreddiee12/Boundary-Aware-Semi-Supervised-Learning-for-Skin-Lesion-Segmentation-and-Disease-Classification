# Manuscript Changelog

**Original Recovered Draft:** `manuscript/original/FDM_JOURNAL_original.pdf` (20 pages, IEEE Access format; recovered from git commit `916c4ca^`)  
**Revised Working Manuscript:** `manuscript/revised/main.tex` & `manuscript/revised/main.pdf` (12 pages, compiled cleanly with `pdflatex` + `bibtex`)  
**Note:** No original `.tex` or `.bib` files existed anywhere in git history. All comparisons are traced against the extracted text of `FDM_JOURNAL_original.pdf`.

---

## Summary of Major Structural & Scientific Changes

| Section / Element | Original Draft (`FDM_JOURNAL_original.pdf`) | Revised Manuscript (`manuscript/revised/main.tex`) | Reason for Change |
|---|---|---|---|
| **Template & Format** | IEEE Access (`10.1109/ACCESS.2026.DOI`, `VOLUME 4, 2016`) | Clean single-column A4 academic LaTeX (`article` + `natbib`, ready to port to target Springer `sn-jnl.cls`) | Correct erroneous journal metadata; original `.tex` unavailable. |
| **Title** | *Multi-Task Boundary-Aware Semi-Supervised Learning for Skin Lesion Segmentation and Diagnostic Disease Classification* | *Boundary-Aware Semi-Supervised Learning with Auxiliary Diagnostic Classification for Label-Efficient Skin Lesion Segmentation* | Position segmentation as primary task; classification is auxiliary (DF/VASC `0.0%` recall). |
| **Abstract** | Claimed 74.65% diagnostic utility, `p < 0.01`, 20.40% boundary exclusion, ablation gains, multi-platform deployment | Strictly separates verified historical records from withdrawn claims, reports DF/VASC `0.0%` recall, balanced acc. `37.28%`, capacity mismatch, and v2 code corrections | Remove unsupported causal/statistical/clinical claims. |
| **Novelty & Contributions** | Broad claims around Sobel, entropy, EMA, and multi-task novelty | Narrowed to 3 grounded contributions: multi-band exclusion characterization, lightweight v2 formulation (`+1.64%` params), and open reproducibility audit + corrected codebase | Align with peer-reviewed literature (UA-MT, DTC, UPC, CAC, BFA). |
| **Related Work & Literature Matrix** | Mixed citations, missing key modern boundary/uncertainty SSL comparison matrix | Added structured positioning matrix (Table 1) covering UA-MT, MB-DCNN, CCT, DTC, Chu et al., UPC, CAC, BFA, and MT-BA-SSL v2 | Clarify precise research gap without claiming to be first boundary-aware/MTL SSL method. |
| **Dataset & Split Description** | Claimed patient/lesion-level splitting; unverified `labeled_50` nesting | Disclosed actual image-level `train_test_split`, non-nested `labeled_50` (`2,038/2,103`), 2 full-frame masks (`ISIC_0026042`, `ISIC_0029819`), prior test-set exposure (`tau_mel=0.15`), and implemented `prepare_lesion_splits.py` | Prevent leakage misrepresentation; preserve verified counts (Table 2). |
| **Augmentation Description** | Claimed `±45°` rotation, elastic warp, Cutout, AutoContrast, sharpness | Corrected to verified `SSLWeakStrongTransform` code: shared flips & `±15°` rotation; photometric-only `ColorJitter`, blur, Gaussian noise | Match actual implementation (`semiSeg/src/transforms.py`). |
| **Architecture & Loss Equations** | LeakyReLU, reflect-pad Sobel, min-max norm, missing double-sigmoid issue, unexamined `beta_min=0.20` clamp | Corrected to actual `ReLU`, `BatchNorm1d(128)` classifier, zero-padded Sobel `/4.0`, `sqrt(1e-7)` floor note, proof that `exp(-1.5)=0.2231 > 0.20` (clamp inactive), double-sigmoid fix in v2, true detached EMA teacher, Algorithm 1 framed box | Full mathematical-to-code consistency. |
| **Complexity & Latency (Table 3 / Fig. 3)** | Reported 7.76M/7.84M params and unverified RTX 4070, Apple M2, i7-13700H, Raspberry Pi 4 latencies | Replaced with exact hook-verified params, GMACs, GFLOPs, MB, and measured 4-thread CPU latencies; exposed 4.03× capacity mismatch (`7.92M` vs. `1.97M`) | Remove unsupported hardware benchmark claims; enforce fair matched-capacity comparison (`2.00M` vs. `1.97M`). |
| **TOPSIS Backbone Selection** | Original Table 6 scores (`0.9705, 0.8142, 0.3820, 0.2915`) ranking U-Net #1 | Reported true recomputed Shannon-entropy TOPSIS (`AttentionUNet #1: 0.6963`, `UNet #2: 0.6684`, `DeepLabV3+ #3: 0.3453`, `FPN #4: 0.3426`) alongside NB04 manual sum (`0.8571` vs. `0.6032`) | Correct mathematical mismatch in Table 6. |
| **Validation vs. Test Tables (Table 4 / Figs. 4–5)** | Original Tables 4/5/7 duplicated test metrics as validation metrics and reported unsupported Epoch 66 score (`0.9278/0.7915`) for a 50-epoch run | Strictly separated actual stored validation CSVs (`phase3/5/6`) from actual test CSV (`phase8_test_set_benchmark.csv`); flagged legacy v1 caveats | Resolve val/test duplication and LR schedule discrepancy. |
| **Training Convergence Plot** | Smooth curve fabricated via `np.linspace(0.7495, 0.920457, ...)` | Withdrawn from main manuscript; `generate_paper_figures.py` updated to plot raw logged JSON history with constant-artifact warning | Eliminate fabricated plotting data. |
| **Ablation Table (Phase 7)** | Reported `0.919842`, `0.921124`, `0.918935`, `71.90%`, `71.45%` (hardcoded in NB07 Cell 20) | **Withdrawn** from main manuscript; moved to `results/tables/FINAL_ABLATION_RESULTS_LEGACY_INVALIDATED.csv` | Missing checkpoints & 1-epoch incomplete run (`ablation_10pct_no_boundary`). |
| **Classification Results (Table 5 / Fig. 6)** | Original Table 10 implied `72.26%` acc. and wrong supports (`DF=18, VASC=21`); Table 9 invented `Disease Macro-F1` for seg-only models | Replaced with verified `phase8_test_multitask_disease_metrics.json` metrics (`1,122/1,503 = 74.65%`, 95% Wilson CI `72.39%–76.79%`, Bal. Acc. `37.28%`, Macro F1 `0.3830`, DF/VASC `0.00%` recall, MEL `103/167` misses) | Fix arithmetic/support inconsistencies; remove invented seg-only classification rows. |
| **Melanoma Post-Hoc Threshold (`tau_mel=0.15`)** | Presented `83.83%` sensitivity from test-set inspection as a finding | Withdrawn as unverified & flagged as test-set exposure (no saved logits/probabilities) | Enforce strict test-set isolation. |
| **Statistical Significance (`p < 0.01`)** | Claimed Wilcoxon signed-rank `p < 0.01` | **Withdrawn** (no per-image predictions or scripts exist) | Cannot claim significance without paired raw outputs. |
| **Edge Conservatism & Shrinkage (Figs. 7–8)** | Asserted `20.40%` boundary exclusion and inward shrinkage without artifact verification | Replaced with clearly labeled **exploratory 7-sample demo diagnostics** (non-benchmark): FixMatch `27.44%` vs. `7.69%` (`tau=0.90, w=2 px`), area ratios `1.24–1.39` (`+4.9` to `+8.1 px`), qualifying shrinkage claim | Avoid extrapolating from 7 demo cases; await full-cohort evaluation. |
| **CAD / Clinical Prototype** | Described biopsy, surgical margin, SLNB, follow-up, and `≥6 mm` alert features | Revised to describe safe **research prototype** (`app.py`, `semiSeg/app.py`) with pixel-only morphometrics and non-clinical disclaimer | Remove unsupported clinical advice and uncalibrated millimeter conversions. |
| **Declarations — Ethics** | University of Queensland Protocol No. `2009001579` | Corrected to Protocol No. **`2017001223`** (and Vienna `1804/2017`) per primary HAM10000 publication (Tschandl et al., 2018; PMC6091241) | Fix erroneous ethics protocol number. |
| **Declarations — Author Contributions & Funding** | Generic/ambiguous APC vs. funding text | Explicit CRediT placeholder and pending funding/COI confirmation note | Do not invent author contribution roles. |
| **Bibliography** | Incomplete/unverified references | Verified BibTeX (`manuscript/bibliography/references.bib`, 20 entries); flagged `bfa2025patcog` author list as pending publisher metadata retrieval | Zero invented citations or DOIs. |

---

## Compilation & Visual Inspection Verification

- **Build command:** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex` (inside `manuscript/revised/`).
- **Fixes applied during compilation:**
  1. Replaced missing `algorithm`/`algpseudocode` environments (`algorithm.sty` not installed) with a framed `Algorithm 1` figure box.
  2. Added `key = {BFA2025}` to `references.bib` to resolve BibTeX sort warning (retains honest `empty author` warning until publisher metadata is retrieved).
  3. Added `\usepackage{microtype}`, `\setlength{\emergencystretch}{2em}`, `\allowbreak` on long `\texttt` filenames, and `\resizebox{\linewidth}{!}{...}` on wide tables (`tab:lit_matrix`, `tab:complexity`, `tab:historical_seg`, `tab:cls`).
- **Final build status:** 12 pages, A4, **0 LaTeX errors, 0 Overfull `\hbox` warnings, 0 undefined references/citations, 0 missing figures**. Every page (1–12) visually inspected after `pdftoppm` rendering.
