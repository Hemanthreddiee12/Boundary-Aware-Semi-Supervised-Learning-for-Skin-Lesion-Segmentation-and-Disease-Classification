# Methodology Verification Report — Code vs. Manuscript Audit

This report compares every mathematical, architectural, optimization, and evaluation claim in `manuscript/original/FDM_JOURNAL_original.pdf` against the actual Python source files and PyTorch checkpoints.

---

## 1. Critical Implementation Bugs Found (and Fixed in v2)

### 1.1 Double-Sigmoid Bug in Dice Loss (Severity: CRITICAL)
- **Locations (legacy v1):**
  - `semiSeg/src/proposed_losses.py:149` — `probs = torch.sigmoid(seg_logits); loss_dice = self.dice_fn(probs, target_masks)` where `DiceLoss.forward` applied `torch.sigmoid` a second time.
  - `semiSeg/src/proposed_ssl.py:182` — `loss_dice_unsup = self.dice_fn(strong_probs * confidence_weights, pseudo_masks * confidence_weights)`.
  - `semiSeg/src/ssl.py:211` — FixMatch `loss_dice_unsup = self.dice_loss_fn(strong_probs * conf_mask, pseudo_masks * conf_mask)`.
- **Quantitative Impact (verified mathematically):**
  - Passing probabilities `[0.0, 1.0]` into `sigmoid` maps background `0 → 0.5000` and foreground `1 → 0.7311`.
  - On **perfect** binary logits (`±10`), legacy `MultiTaskLoss` reported **`loss_dice = 0.3447`** (should be `≈0.0`).
  - On a 50/50 mask with `w = 0.5`, legacy weighted Dice returned **`0.6163`** (should be `≈0.0`).
- **Fix Applied:** Added `from_logits` flag to `DiceLoss`, added `WeightedSoftDiceLoss`, updated `MultiTaskLoss`, `ProposedSSLTrainer`, and `SSLTrainer` (FixMatch). Verified via `tests/test_audit_fixes.py` (`loss_dice` on perfect logits = **`0.000012`**).

### 1.2 Absence of EMA Teacher & Broken Live Validation in `ProposedSSLTrainer` (Severity: CRITICAL)
- **Legacy v1:** `proposed_ssl.py` contained **no EMA teacher network** (`unsup_weak` passed directly through `self.model`). Furthermore, `training_history.json` logged constant `val_dice = 0.389295` and `val_boundary_f1 = 0.000000` for all 50 epochs (double-sigmoid validation bug during run), preventing true best-epoch checkpoint selection. Notebook 06 Cell 14 then loaded `last_model.pth` (epoch 50).
- **Fix Applied:** Added true detached `EMA(self.model, alpha=ema_alpha)` teacher (default `use_ema=True`), fixed sample-weighted validation averaging, and added separate `boundary_rampup_epochs` and `warmup_epochs`.

### 1.3 Melanoma Failure-Count Index Bug (Severity: HIGH)
- **Legacy v1 (`semiSeg/src/test_evaluation.py:393`):** Checked `pred_cls != 0` (`AKIEC`) instead of `pred_cls != 4` (`MEL`), producing `melanoma_classification_misses: 161` in `phase8_clinical_failure_cases.json`.
- **Actual value (from confusion matrix):** `167 - 64 = 103` missed melanomas (`61.7%` miss rate; `84` predicted as `NV` = `50.3%`).
- **Fix Applied:** Replaced hardcoded `0` with `CLASS_NAMES.index('MEL')` (`4`).

### 1.4 Fabricated Linear Convergence Curve & Hardcoded Bar Chart (Severity: CRITICAL)
- `semiSeg/src/generate_paper_figures.py:158–159` replaced constant logged validation metrics with `np.linspace(0.7495, 0.920457, len(epochs))` and `np.linspace(0.3133, 0.773411, len(epochs))`. **Removed.**
- `semiSeg/src/plot_phase7_ablations.py:116` hardcoded `retention_vals = [79.60, 100.00]`. **Updated to load dynamically from JSON.**

---

## 2. Manuscript vs. Actual Code Verification Matrix

| Component | Original Manuscript Claim | Actual Code / Checkpoint | Status |
|---|---|---|---|
| Baseline U-Net widths | `7.76M` params (`[32,64,128,256]`) | `UNet[16,32,64,128]`: **1,965,896 params (1.97M), 3.94 GFLOPs** | **MISMATCH** (4.03× smaller than proposed!) |
| Proposed `MultiTaskUNet` widths | `7.84M` params (+0.08M over U-Net) | `MultiTaskUNet[32,64,128,256]`: **7,916,424 params (7.92M), 15.69 GFLOPs** (+0.063M vs `UNet[32..256]`; **+5.951M vs actual baseline**) | **MISMATCH** |
| Matched-capacity `MultiTaskUNet` | Not evaluated | `MultiTaskUNet[16,32,64,128]`: **1,998,152 params (2.00M)** (+32,256 = +1.64% over `UNet[16..128]`) | Implemented for v2 |
| Activation function | `LeakyReLU(α = 0.01)` | `nn.ReLU(inplace=True)` | **MISMATCH** |
| Classification head | `GAP → Drop(0.3) → Lin(512,128) → LeakyReLU → Lin(128,7)` | `GAP → Drop(0.3) → Lin(512,128) → BatchNorm1d(128) → ReLU → Drop(0.15) → Lin(128,7)` | **MISMATCH** |
| Decoder upsampling | Bilinear + `1×1` conv channel reduction + skip concat | Bilinear + direct skip concat + `DoubleConv` (no `1×1` reduction) | **MISMATCH** |
| Sobel padding & scaling | Reflection padding + min-max spatial normalization | Zero padding (`padding=1`), divided by `4.0`, `torch.sqrt(gx²+gy²+1e-7)`, `clamp(0, 1)` | **MISMATCH** |
| Sobel `eps` floor artifact | Not disclosed | `sqrt(1e-7) ≈ 0.000316` at every flat pixel (`11.66` sum on `192×192`); yields `BoundaryDiceLoss ≈ 0.0176` even on perfect masks | **VERIFIED** |
| Unsup. boundary target | Hard binarized `Ŷ_weak` | Soft `weak_probs` (`proposed_ssl.py:189`) | **MISMATCH** |
| Classification SSL | Implied supervised-only aux head | Pseudo-label CE on unlabeled data (`cls_threshold=0.70`) | **MISMATCH** |
| Label smoothing | Not mentioned | `label_smoothing=0.05` on `CrossEntropyLoss` | **UNDOCUMENTED** |
| Entropy clamp `β_min = 0.20` | Claims clamps extreme noise to `0.20` | At `γ=1.5`, `min_p exp(-1.5·H(p)) = 0.22313 > 0.20` (**dead code**) | **MISMATCH** |
| Weak/Strong augmentation | `±45°`, elastic warp, Cutout `4×16×16`, AutoContrast, Sharpness | Shared geometry (`flips`, `±15°` rot.) + `ColorJitter(0.4,0.4,0.4,0.1)` + Blur + Noise | **ALIGNED (code), MISMATCH (text)** |
| Training budget (Sup / SSL / Prop) | All `T_max=75`, `Adam`, `lr=1e-3 → 1e-6`, `T_ramp=20` | Sup: `AdamW`, `T_max=100` (pat=15), `lr=1e-3 → 1e-5`. SSL: `AdamW`, `50ep`, `lr=1e-3 → 1e-5`, `T_ramp=10`. Prop v1: `AdamW`, `50ep`, `lr=3e-4 → 1e-6`, `T_ramp=10`, **no early stop** | **UNFAIR / MISMATCH** |

---

## 3. Analytic Verification of Entropy Weighting (`γ = 1.5, β_min = 0.20`)

| `p` | `H(p)` (bits) | `exp(-1.5·H(p))` | `clamp(..., 0.20, 1.0)` | Clamp Active? |
|---:|---:|---:|---:|:---:|
| 0.00 | 0.000002 | 0.999996 | 0.999996 | No |
| 0.01 | 0.080793 | 0.885866 | 0.885866 | No |
| 0.10 | 0.468996 | 0.494854 | 0.494854 | No |
| 0.25 | 0.811278 | 0.296142 | 0.296142 | No |
| **0.50** | **1.000000** | **0.223130** | **0.223130** | **No** |
| 0.90 | 0.468996 | 0.494854 | 0.494853 | No |
| 0.99 | 0.080793 | 0.885866 | 0.885866 | No |
| 1.00 | 0.000002 | 0.999996 | 0.999996 | No |

Lower clamp `β_min = 0.20` only activates when `γ > ln(5) ≈ 1.6094`.

---

## 4. Unit Test Verification (`tests/test_audit_fixes.py`)
All 9 automated tests execute cleanly on CPU verifying: single-sigmoid `DiceLoss` & `WeightedSoftDiceLoss`, `MultiTaskLoss` on perfect logits, differentiability of Sobel/Morphological/Laplacian operators, exact entropy weight table, `WeakTransform` image–mask alignment (`IoU = 1.0000`), `SSLWeakStrongTransform` shared-geometry alignment, synthetic exact segmentation metrics (`Dice, HD95, BF1, signed_bdisp`), `ProposedSSLTrainer` with detached EMA teacher, lesion-grouped strictly nested splitting, and authoritative classification JSON consistency.
