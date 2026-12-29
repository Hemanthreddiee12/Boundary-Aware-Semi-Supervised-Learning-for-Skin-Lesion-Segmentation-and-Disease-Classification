# Experiment Execution Plan — MT-BA-SSL (Corrected v2)

This document defines the prioritized plan to bring MT-BA-SSL from an audited legacy prototype to a reproducible, peer-review-defensible study. It separates **completed locally** items from **compute/data-blocked** items requiring a GPU workstation and the full HAM10000 + external datasets.

---

## Environment Constraints (Current Cloud VM)

- **Hardware:** 4 vCPU cores, 15 GiB RAM, 83 GB free disk, **no NVIDIA GPU**.
- **Data Available Locally:** 7 HAM10000 demo images/masks (`images/`, `masks/`), `GroundTruth.csv` (10,015 labels, no `lesion_id`), 29 historical checkpoint directories.
- **Data Missing Locally:** Remaining 10,008 HAM10000 images & masks, official `HAM10000_metadata.csv` (with `lesion_id`), external datasets (PH2, ISIC 2017/2018 Task 1 test).

---

## Priority Tiers

### P0 — Experimental Integrity & Implementation Corrections (COMPLETED LOCALLY)
1. Preserve originals on `main`; perform all edits on `revision/audit-and-fix`.
2. Fix double-sigmoid Dice bug in `losses.py`, `proposed_losses.py`, `proposed_ssl.py`, `ssl.py`.
3. Add true detached EMA teacher, sample-weighted validation, and separate boundary ramp-up to `ProposedSSLTrainer`.
4. Fix `mel_misses` bug (`pred_cls != 4`) and hardcoded Windows paths in `test_evaluation.py`, `train_proposed.py`, `train_ablations.py`, etc.
5. Remove fabricated `np.linspace` plot (`generate_paper_figures.py`) and hardcoded retention values (`plot_phase7_ablations.py`).
6. Write automated unit/consistency tests (`tests/test_audit_fixes.py`).
7. Implement lesion-grouped nested split generator (`semiSeg/src/prepare_lesion_splits.py`).
8. Recompute complexity (params/MACs/FLOPs/CPU latency), Shannon-entropy TOPSIS, classification Wilson CIs, and Table 7 cosine LR audit.
9. Revise `app.py` and `semiSeg/app.py` into safe research prototypes with no clinical prescriptions.

### P1 — Essential Publication-Quality Experiments (REQUIRES FULL DATA + GPU)
*Estimated RTX 4070 / A100-class runtime at 192×192, AMP FP16, matched `features=[16,32,64,128]` (1.97M–2.00M params):*

| Task | Configs / Runs | Est. GPU Time | Dependencies |
|---|---|---:|---|
| 1. Download HAM10000 + `HAM10000_metadata.csv` + segmentation masks | 10,015 pairs; verify hashes & mask provenance | ~15 min | Authorized Dataverse/ISIC access |
| 2. Generate lesion-grouped nested splits (`5,10,20,30,50%`) | `prepare_lesion_splits.py --metadata HAM10000_metadata.csv` | <1 min | Task 1 |
| 3. Re-run supervised backbones (10% L, 100ep, matched budget, 3 seeds) | UNet, AttUNet, DeepLabV3+, FPN (12 runs) | ~1.5–2.5 h | Task 2 |
| 4. Re-run label efficiency (UNet 5, 10, 20, 30, 50, 100%, 3 seeds) | 15 additional runs | ~3–5 h | Task 2 |
| 5. Re-run fixed classical SSL (10, 20, 30%, 3 seeds, matched 100ep) | PseudoLabel, MeanTeacher, FixMatch-v2 (27 runs) | ~4–6 h | Task 2 |
| 6. Run corrected MT-BA-SSL v2 (matched 2.00M params, EMA, single-sigmoid, 10/20/30%, 3 seeds) | 9 runs (+ optional 5% split: 3 runs) | ~2–3 h | Task 2 |
| 7. Controlled ablation study (10% L, fixed budget, 3 seeds) | A–J configurations (remove MT, remove Bnd, hard `τ`, no EMA, sup-only cls, etc.) | ~3–4 h | Task 2 |
| 8. Export full per-image predictions (NPZ/CSV) & run exact paired statistics | Paired bootstrap CIs, lesion-clustered Wilcoxon + Holm-Bonferroni, HD95/ASSD/RAE/ECE/Brier/PR-AUC | ~15 min | Tasks 3–7 |

*Total P1 GPU estimate:* **~14–21 GPU-hours** on a single consumer/cloud GPU (RTX 4070 / L4 / T4); **infeasible on 4-core CPU** (estimated >150–300 CPU-hours).

### P2 — Strong Additional Research Experiments (REQUIRES FULL DATA + GPU)
1. **Modern SSL Baselines (at least 2):** Faithful adaptations of **UA-MT** (Yu et al., MICCAI 2019), **UPC** (Lu et al., BSPC 2023), **CAC** (Li et al., BSPC 2024), or **BoANet** (IEEE 2024) on the exact same 2D lesion-grouped splits. (~3–5 GPU-hours)
2. **Boundary Operator Comparison:** Sobel vs. Morphological vs. Laplacian vs. Signed-Distance-Transform loss (already implemented in `proposed_losses.py` for Sobel/Morph/Laplacian). (~1.5 GPU-hours)
3. **Entropy Weighting Alternatives:** Hard `τ=0.90` vs. Uniform vs. Max-Prob vs. Linear Entropy vs. Exp Entropy vs. Soft Consistency (already implemented in `compute_confidence_weight`). (~2 GPU-hours)
4. **Class Imbalance & Standalone Classification Baseline:** Standalone classifier + Class-Weighted CE / Focal Loss / Balanced Sampler on labeled subset, plus semi-supervised vs. supervised-only aux head comparison. (~2 GPU-hours)
5. **External Zero-Shot Segmentation Validation:** Download **PH2** (200 images, zero HAM10000 overlap) and verify overlap against official **ISIC 2017/2018 Task 1** test sets before reporting zero-shot Dice/IoU/BF1/HD95/ASSD. (~10 min)
6. **Edge Conservatism & Boundary Shrinkage Diagnostic:** Full validation/test-set sweep (`τ ∈ {0.50, 0.70, 0.80, 0.85, 0.90, 0.95}`, band widths `{1, 2, 3, 5}` px), area ratio, signed boundary displacement, and pseudo-label accuracy. (~5 min)

### P3 — Optional Extensions (Post-P2)
1. Focused validation-only hyperparameter sensitivity (boundary weight, cls weight, `γ`, EMA `α`, ramp-up horizon, warm-up epochs) via Optuna or Latin hypercube.
2. Modern encoder comparison (e.g., ConvNeXt/Swin/SegFormer-tiny pretrained vs. scratch) explicitly annotated for pretraining parity.
3. Calibration analysis (temperature scaling fitted strictly on validation split) and reliability diagrams.
4. Multi-platform latency profiling (real measured CUDA/MPS/CPU runs with warm-up & sync).

---

## Staged Execution Protocol (When GPU + Data Are Provided)
1. **Pilot (1 seed, 10 epochs):** Confirm zero NaNs, finite gradients, expected Dice progression, and accurate logging.
2. **Validation Screening:** Compare warm-up/ramp-up schedules, loss weights, and imbalance losses on **validation only**.
3. **Full Multi-Seed Runs:** Execute P1 across seeds `{42, 123, 2026}` with deterministic flags and per-run `config.json`.
4. **Independent Test Evaluation:** Unseal the lesion-grouped test cohort **once**, export authoritative per-sample logits/probs/masks, and auto-generate all tables and figures.
