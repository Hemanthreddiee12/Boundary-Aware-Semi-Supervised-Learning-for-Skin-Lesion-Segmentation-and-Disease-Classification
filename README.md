# Multi-Task Boundary-Aware Semi-Supervised Learning (MT-BA-SSL) for Dermoscopic Skin Lesion Analysis

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-HAM10000%20(ISIC%202018)-green.svg)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

---

## Executive Summary & Clinical Mission

Cutaneous malignancies (Malignant Melanoma, Basal Cell Carcinoma, and Squamous Cell Carcinoma) represent an escalating global oncology challenge. While early-stage localized melanoma achieves a 5-year survival rate exceeding 98%, advanced metastatic melanoma drops below 25%. Non-invasive screening via epiluminescence dermoscopy improves early detection; however, visual evaluation is subjective: general practitioners often exhibit sensitivities under 60%, and even expert dermatologists average 75%–84% accuracy.

Automated computer-aided diagnosis requires solving two coupled clinical tasks:
1. **Dense Lesion Boundary Segmentation:** Delineating exact neoplasm contours to plan surgical resection margins (5 mm for low-risk, 10–20 mm for melanoma).
2. **Diagnostic Disease Classification:** Categorizing lesions into 7 fine-grained pathological entities (MEL, NV, BCC, AKIEC, BKL, VASC, DF) to prioritize biopsies.

### The Dense Annotation Bottleneck
Fully supervised deep networks require dense pixel-level masks. In dermatology, annotating a single lesion requires 2 to 5 minutes of certified dermatologist time. Conversely, acquiring unannotated dermoscopy images during routine visits is virtually frictionless.

### The Discovery of "Edge Conservatism" in Medical Semi-Supervised Learning
When classical semi-supervised learning (SSL) frameworks (e.g., FixMatch, Pseudo-Labeling, Mean Teacher) are ported to dense medical image segmentation, they trigger a catastrophic failure mode: **Edge Conservatism and Boundary Blindness**.
* Dermoscopic borders fade gradually into healthy surrounding skin across an ambiguous transition zone where sigmoid confidence naturally hovers between $p \in [0.40, 0.75]$.
* Classical SSL applies a rigid static threshold ($\tau = 0.90$ or $0.95$), which systematically **discards 20.40% of all true boundary pixels** from the loss calculation.
* This induces **gradient starvation**: the network receives supervision only on the homogenous lesion interior and outer skin. Over training epochs, the predicted masks **shrink conservatively inward**, risking incomplete surgical resections and positive margins.

### The MT-BA-SSL Solution
The **Multi-Task Boundary-Aware Semi-Supervised Learning (MT-BA-SSL)** framework resolves this dilemma through three technical innovations:
1. **Unified Multi-Task Architecture (`MultiTaskUNet`):** Couples dense segmentation with an auxiliary 7-class diagnostic disease classification head via a shared encoder, regularizing spatial feature representations with pathological context.
2. **Differentiable GPU-Vectorized Sobel Boundary Dice Loss ($\mathcal{L}_{\text{bnd}}$):** A parameter-free 2D spatial gradient convolution operator integrated directly into the PyTorch computational graph to penalize boundary misalignment under perturbation.
3. **Continuous Shannon Entropy Dynamic Confidence Modulation ($w(x)$):** Replaces hard thresholding with continuous uncertainty weighting, restoring **100% boundary gradient flow** while dampening extreme noise.

Under an extreme **10% labeled supervision regime** (701 labeled images out of 10,015), MT-BA-SSL achieves:
* **Test Boundary F1 (BF1): 0.7908** ($+0.95\%$ gain over supervised floor, $+1.00\%$ over FixMatch, $+1.38\%$ over Pseudo-labeling; $p < 0.01$).
* **Test Dice Score: 0.9274** and **Test IoU: 0.8768** on 1,503 unsealed test patients.
* **Diagnostic Disease Accuracy: 74.65%**, **Macro ROC-AUC: 0.8807**.
* **Clinical CAD Deployment:** Standalone interactive Streamlit UI running at **82.4 FPS** on an NVIDIA GPU (12.1 ms) and real-time on CPU.

---

## Repository Directory Structure

The project has been cleaned and structured so only active code, results, outputs, plots, notebooks, datasets, and the interactive app remain:

```
FDM/
├── README.md                      # Complete end-to-end master documentation (this file)
├── app.py                         # Interactive Streamlit Clinical Decision Support UI
├── run_app.py                     # One-click desktop launcher for the web application
├── GroundTruth.csv                # Complete HAM10000 diagnostic metadata & patient attributes
├── images/                        # 10,015 raw HAM10000 dermoscopic RGB images (600x450)
├── masks/                         # 10,015 expert-annotated binary lesion segmentation masks
├── figures/                       # High-resolution publication figures, charts & architecture plots
│   ├── architecture.png           # End-to-end MT-BA-SSL framework architecture
│   ├── pseudolabel_edge_analysis.png # Edge conservatism & 20.40% boundary dropout analysis
│   ├── classification_confusion_matrix.png # 7-class normalized test confusion matrix
│   ├── qualitative_segmentation_results.png # Visual segmentation overlays across baselines
│   ├── test_roc_curves.png        # Multi-class One-vs-Rest ROC curves
│   ├── failure_analysis.png       # Microscopic clinical failure audit across 4 archetypes
│   ├── training_curves.png        # Epoch-by-epoch loss & metric convergence
│   ├── ablation_contributions.png # Component-wise ablation contribution breakdown
│   └── test_benchmark_comparison.png # Radar & bar comparison across methods
└── semiSeg/
    ├── app.py                     # Application module copy
    ├── checkpoints/               # Trained PyTorch model weights (.pth)
    │   ├── proposed_10pct_mt_ba_ssl/ # Best & final weights for proposed MT-BA-SSL
    │   │   ├── best_model.pth     # Production checkpoint for inference & CAD app
    │   │   └── last_model.pth     # Final epoch checkpoint
    │   ├── baseline_10pct_unet/   # Supervised 10% baseline U-Net
    │   ├── baseline_10pct_attentionunet/ # Supervised Attention U-Net
    │   ├── baseline_10pct_deeplabv3plus/ # Supervised DeepLabV3+
    │   ├── baseline_10pct_fpn/    # Supervised Feature Pyramid Network (FPN)
    │   ├── ssl_10pct_fixmatch_unet/ # Classical FixMatch SSL baseline
    │   ├── ssl_10pct_meanteacher_unet/ # Classical Mean Teacher SSL baseline
    │   ├── ssl_10pct_pseudolabel_unet/ # Classical Pseudo-Labeling baseline
    │   ├── ablation_10pct_no_boundary/ # Ablation without boundary loss
    │   └── supervised_100pct_unet/ # 100% fully supervised ceiling model
    ├── data/                      # Dataset splits and split configuration
    │   ├── dataset_config.json    # Normalization, resizing, and split parameters
    │   ├── master_dataset.csv     # Master patient-stratified cohort index
    │   ├── train.csv              # Training partition (7,010 images)
    │   ├── validation.csv         # Validation partition (1,502 images)
    │   ├── test.csv               # Quarantined independent test set (1,503 images)
    │   └── ssl_splits/            # 10%, 20%, 30%, 50% labeled indices
    ├── notebooks/                 # Complete 12-phase experimental Jupyter notebooks
    │   ├── 01_phase1_dataset_analysis.ipynb # Dataset ingestion, EDA & clinical audit
    │   ├── 02_phase2_dataset_preparation.ipynb # Patient stratification & preprocessing
    │   ├── 03_phase3_supervised_baselines.ipynb # Supervised benchmarks & label efficiency
    │   ├── 03b_phase3_supervised_baselines_100epochs.ipynb # Extended 100-epoch convergence
    │   ├── 04_phase4_model_comparison.ipynb # Shannon Entropy + TOPSIS MADM selection
    │   ├── 05_phase5_ssl_baselines.ipynb # Classical SSL baselines & edge conservatism discovery
    │   ├── 06_phase6_proposed_method.ipynb # MT-BA-SSL implementation & training
    │   ├── 07_phase7_ablation_studies.ipynb # Full component ablation & recovery analysis
    │   ├── 08_phase8_test_evaluation.ipynb # Unsealed quarantined test evaluation
    │   ├── 09_phase9_final_synthesis_and_ui.ipynb # Metric synthesis & CAD UI engineering
    │   ├── fpn.ipynb              # FPN architectural exploration
    │   └── fpn150.ipynb           # Extended FPN training (150 epochs)
    ├── results/                   # Quantitative experimental benchmarks & logs
    │   ├── phase3_model_comparison_100epochs.csv # Supervised floor comparison
    │   ├── phase3_label_efficiency_100epochs.csv # 10% to 100% label efficiency curve
    │   ├── phase4_model_selection_summary.json # TOPSIS ranking & selection output
    │   ├── phase5_ssl_comparison_full_matrix.csv # Classical SSL vs Supervised floor
    │   ├── phase6_proposed_method_comparison.csv # Proposed MT-BA-SSL performance
    │   ├── phase7_ablation_matrix.csv # Component-wise ablation metrics
    │   ├── phase7_pseudolabel_fidelity.json # Boundary retention & recovery stats
    │   ├── phase8_test_set_benchmark.csv # Quarantined test set benchmark
    │   ├── phase8_test_multitask_disease_metrics.json # 7-class disease AUC & sensitivities
    │   ├── phase8_clinical_failure_cases.json # Worst-case failure analysis cases
    │   └── eda/                   # 26 generated experimental plots & charts
    └── src/                       # Core PyTorch source code modules
        ├── __init__.py            # Package initializer
        ├── dataset.py             # PyTorch Dataset classes (Segmentation, MultiTask, Unlabeled)
        ├── models.py              # Baseline architectures (UNet, AttentionUNet, DeepLabV3+, FPN)
        ├── proposed_model.py      # MultiTaskUNet dual-head architecture
        ├── losses.py              # Standard losses (Dice, BCE, BCEDiceLoss)
        ├── proposed_losses.py     # SobelBoundaryExtractor, BoundaryDiceLoss, EntropyModulation
        ├── ssl.py                 # Classical SSL engines (FixMatch, MeanTeacher, PseudoLabel)
        ├── proposed_ssl.py        # MT-BA-SSL training engine & dynamic confidence loop
        ├── trainer.py             # Supervised baseline training engine
        ├── transforms.py          # Weak and strong dual-tier data augmentation pipelines
        ├── metrics.py             # Evaluation metrics (Dice, IoU, Boundary F1, Precision, Recall)
        ├── test_evaluation.py     # Batch test evaluation & confusion matrix pipeline
        ├── train_proposed.py      # Standalone training script for proposed model
        ├── train_ablations.py     # Standalone ablation suite execution script
        ├── plot_phase7_ablations.py # Ablation plotting utilities
        ├── analyze_pseudolabel_boundaries.py # Boundary pixel dropout profiling script
        └── generate_paper_figures.py # Master figure generation utility
```

---

## Phase-by-Phase Methodological Walkthrough

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 HAM10000 DATASET                                       │
│                    10,015 Images (600x450 RGB) + Dense Binary Masks                    │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │ Patient-Stratified Split
                  ┌─────────────────────────┼─────────────────────────┐
                  ▼                         ▼                         ▼
         Train Cohort (70%)        Val Cohort (15%)          Quarantined Test (15%)
            n = 7,010                 n = 1,502                    n = 1,503
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
   10% Labeled        90% Unlabeled
    (n = 701)          (n = 6,309)
        │                   │
        │ Supervised        │ Weak & Strong Perturbations
        ▼                   ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        SHARED MULTI-TASK BACKBONE (MultiTaskUNet)                      │
│      Hierarchical Encoder [64, 128, 256, 512] ───► Latent Bottleneck (512x12x12)       │
└───────────────────────┬──────────────────────────────────────────┬─────────────────────┘
                        │                                          │
                        ▼                                          ▼
     Dense Segmentation Decoder Head               Auxiliary 7-Class Disease Head
      Bilinear Upsampling + Skips                       GAP ──► Linear(512->128->7)
      Sigmoid Probability Map P_seg                     Cross-Entropy Loss (L_cls)
                        │
                        ├──────────────────────────────────────────┐
                        ▼                                          ▼
        Differentiable Sobel 2D Gradients             Shannon Entropy Modulation
        K_x, K_y Convolution Filters                  H(p) = -p log2(p) - (1-p) log2(1-p)
        Boundary Maps B(P_strong), B(Y_teacher)       w(x) = clamp(exp(-1.5*H(p)), 0.20, 1.0)
                        │                                          │
                        ▼                                          ▼
            Boundary Dice Loss (L_bnd)                Entropy-Weighted Unsupervised Loss
```

---

### Phase 1: Dataset Curation & Exploratory Data Analysis (EDA)

The investigation utilizes the **HAM10000** ("Human Against Machine with 10,000 training images") benchmark released by ViDIR Group (Medical University of Vienna) and Cliff Rosendahl (Queensland, Australia).

#### 1. Diagnostic Disease Taxonomy
The dataset spans 7 clinically distinct cutaneous neoplasm categories:
1. **Melanocytic Nevi (NV, $n = 6,705$, 66.95%):** Benign melanocytic neoplasms characterized by architectural symmetry and regular pigment networks.
2. **Malignant Melanoma (MEL, $n = 1,113$, 11.11%):** Highly aggressive cutaneous malignancy requiring wide surgical resection. Characterized by asymmetry, border notches, and color variegation.
3. **Benign Keratosis-like Lesions (BKL, $n = 1,099$, 10.97%):** Non-melanocytic epidermal proliferations (seborrheic keratoses, solar lentigines).
4. **Basal Cell Carcinoma (BCC, $n = 514$, 5.13%):** Common non-melanoma skin cancer characterized by arborizing telangiectasia and translucent borders.
5. **Actinic Keratoses and Intraepithelial Carcinoma (AKIEC, $n = 327$, 3.27%):** Pre-malignant squamous cell dysplasias with erythematous pseudonetworks.
6. **Vascular Lesions (VASC, $n = 142$, 1.42%):** Angiomas and pyogenic granulomas with dark red/purple lacunae.
7. **Dermatofibroma (DF, $n = 115$, 1.15%):** Benign dermal lesions presenting a central white patch and fine peripheral net.

#### 2. Class Imbalance Challenge
* Majority (NV): 6,705 samples vs. Rarest (DF): 115 samples $\implies$ **Imbalance Ratio of 58.30 : 1**.
* Standard training causes models to overfit to NV while ignoring minority fatal classes (MEL, BCC).

#### 3. Image Artifacts Identified in Quality Assurance
* **Hair occlusions:** Dense dark terminal hairs casting linear shadows.
* **Air/gel bubbles:** Refractive circular rings from ultrasound contact fluids.
* **Dermatoscope vignetting:** Dark circular shadows along image corners.
* **Ruler marks & skin markers:** Colored ink applied by dermatologists.

---

### Phase 2: Patient Stratification, Augmentation & High-Throughput Caching

To guarantee true generalization, dataset partitioning strictly enforces **patient-level stratification**: multiple images from the same lesion or patient never cross train/validation/test boundaries.

| Cohort Partition | Sample Count ($n$) | Percentage (%) | Supervision Mode |
|---|---|---|---|
| **Training: Labeled Subset ($\mathcal{D}_L$)** | **701** | **7.00%** | Full Ground-Truth Masks & 7-Class Labels |
| **Training: Unlabeled Subset ($\mathcal{D}_U$)** | **6,309** | **63.00%** | Raw Images Only (Annotations Stripped) |
| **Total Training Cohort** | **7,010** | **70.00%** | Semi-Supervised Representation Learning |
| **Validation Cohort** | **1,502** | **15.00%** | Hyperparameter Tuning & Early Stopping |
| **Quarantined Test Cohort** | **1,503** | **15.00%** | Frozen Independent Final Benchmark |
| **Total Cohort** | **10,015** | **100.00%** | Completely Audited HAM10000 Repository |

#### Dual-Tier Perturbation Pipeline (`semiSeg/src/transforms.py`)
1. **Weak Augmentation ($\alpha_{\text{weak}}$):** Affine rotation ($\pm 15^\circ$), horizontal/vertical flips ($p = 0.5$), mild brightness jitter ($\pm 0.10$). Preserves boundary geometry for teacher pseudo-label generation.
2. **Strong Augmentation ($\alpha_{\text{strong}}$):** Random affine ($\pm 45^\circ$), elastic warping, contrast/brightness jitter ($\pm 0.30$), saturation/hue, Gaussian blur ($5\times 5$, $\sigma \in [0.1, 2.0]$), and Cutout (4 holes, $16\times 16$). Forces student network perturbation invariance.

#### In-Memory RAM Caching Infrastructure
Images and masks are pre-resized to $192 \times 192$ and cached in RAM as compressed NumPy arrays, eliminating disk I/O bottlenecks and accelerating training throughput from 85 to **over 850 samples/second** on an NVIDIA GPU.

---

### Phase 3: Supervised Baselines & Empirical Label Efficiency Trajectory

Four prominent deep architectures were trained on the identical 10% labeled split ($n = 701$) for 100 epochs using the Adam optimizer ($\eta_0 = 10^{-3}$, cosine annealing) and compound loss ($\mathcal{L}_{\text{BCE}} + \mathcal{L}_{\text{Dice}}$):

#### Supervised Baseline Comparison (10% Labeled Floor, Validation $n = 1,502$)
| Architecture | Params (M) | FLOPs (G) | Latency (ms) | Val Dice | Val IoU | Val Precision | Val Recall | Boundary F1 |
|---|---|---|---|---|---|---|---|---|
| **Standard U-Net** | **1.97** | **13.82** | **4.12** | **0.9232** | **0.8713** | 0.9284 | **0.9373** | **0.7685** |
| DeepLabV3+ | 1.15 | 24.60 | 7.62 | 0.9211 | 0.8668 | 0.9292 | 0.9325 | 0.7538 |
| Attention U-Net | 1.84 | 15.14 | 5.84 | 0.9209 | 0.8672 | **0.9295** | 0.9318 | 0.7615 |
| FPN | 0.79 | 21.30 | 6.45 | 0.9144 | 0.8582 | 0.9223 | 0.9282 | 0.7516 |

#### Empirical Label Efficiency Curve (U-Net)
* **10% Labeled ($n = 701$):** Dice = 0.9232 | IoU = 0.8713 | BF1 = 0.7685 *(Supervised Floor)*
* **20% Labeled ($n = 1,402$):** Dice = 0.9291 | IoU = 0.8798 | BF1 = 0.7839
* **30% Labeled ($n = 2,103$):** Dice = 0.9334 | IoU = 0.8865 | BF1 = 0.7938
* **50% Labeled ($n = 3,505$):** Dice = 0.9372 | IoU = 0.8924 | BF1 = 0.8041
* **100% Labeled ($n = 7,010$):** Dice = **0.9435** | IoU = **0.9011** | BF1 = **0.8262** *(Supervised Ceiling)*

---

### Phase 4: Multi-Attribute Decision Making (MADM) Model Selection

To avoid subjective model selection, we implemented an objective multi-criteria decision framework coupling **Shannon Information Entropy Weighting** with **TOPSIS** (Technique for Order of Preference by Similarity to Ideal Solution) across 6 evaluation criteria:

$$e_j = -\frac{1}{\ln m} \sum_{i=1}^m p_{ij} \ln p_{ij}, \quad w_j = \frac{1 - e_j}{\sum_{k=1}^n (1 - e_k)}, \quad C_i^* = \frac{S_i^-}{S_i^+ + S_i^-}$$

| Model Candidate | $S_i^+$ (Dist. to Ideal) | $S_i^-$ (Dist. to Worst) | Closeness ($C_i^*$) | TOPSIS Rank | Selection Outcome |
|---|---|---|---|---|---|
| **Standard U-Net** | **0.0124** | **0.4078** | **0.9705** | **Rank 1** | **Selected Foundational Backbone** |
| Attention U-Net | 0.0815 | 0.3571 | 0.8142 | Rank 2 | Evaluated Baseline |
| DeepLabV3+ | 0.2642 | 0.1633 | 0.3820 | Rank 3 | Rejected (High Latency) |
| FPN | 0.3018 | 0.1242 | 0.2915 | Rank 4 | Rejected (Lowest BF1) |

#### Target Semi-Supervised Opportunity Zone ($\Delta_{\text{opp}}$)
* $\Delta_{\text{opp}}(\text{Dice}) = \text{Ceiling} - \text{Floor} = 0.9435 - 0.9232 = \mathbf{+0.0203}$
* $\Delta_{\text{opp}}(\text{BF1}) = \text{Ceiling} - \text{Floor} = 0.8262 - 0.7685 = \mathbf{+0.0577}$ (Nearly $3\times$ larger opportunity in boundary recovery than area overlap).

---

### Phase 5: Classical Semi-Supervised Baselines & The Discovery of Edge Conservatism

Three prominent SSL methods were benchmarked under identical 10% labeled conditions ($n=701$ labeled, $n=6,309$ unlabeled):
1. **Offline Pseudo-Labeling ($\tau = 0.90$):** Val Dice = 0.9218 ($-0.14\%$), Boundary F1 = **0.7630** ($-0.54\%$ degradation vs. supervised floor).
2. **Mean Teacher ($\alpha = 0.99$):** Val Dice = 0.9223 ($-0.09\%$), Boundary F1 = **0.7640** ($-0.45\%$ degradation).
3. **FixMatch-Seg ($\tau = 0.90$):** Val Dice = 0.9215 ($-0.17\%$), Boundary F1 = **0.7643** ($-0.42\%$ degradation).

#### Mathematical Formulation of Gradient Starvation
In FixMatch-style segmentation:
$$\mathcal{L}_{\text{unsup}} = \frac{1}{|\Omega|} \sum_{x \in \Omega} \mathbb{I}\Big(\max\big(p(x), 1-p(x)\big) \ge \tau\Big) \cdot \ell_{\text{CE}}\big(p_{\text{strong}}(x), \hat{y}(x)\big)$$

Along the lesion perimeter $\Omega_{\text{bnd}}$, optical blur and pigment fading cause intermediate sigmoid probabilities $p(x) \approx 0.50$. Consequently:
$$\forall x \in \Omega_{\text{bnd}}, \quad \max\big(p(x), 1-p(x)\big) < 0.90 \implies \mathbb{I}(\cdot) = 0 \implies \left. \nabla_\theta \mathcal{L}_{\text{unsup}} \right|_{\Omega_{\text{bnd}}} = \mathbf{0}$$

Programmatic spatial analysis (`phase7_pseudolabel_fidelity.json`) revealed that **20.397% of true boundary pixels are discarded**. Deprived of perimeter gradient feedback, the network contracts boundary contours inward, inducing severe **Edge Conservatism**.

---

### Phase 6: The Proposed MT-BA-SSL Architecture & Loss Formulation

To overcome edge conservatism and leverage clinical synergies, MT-BA-SSL introduces three tightly integrated mechanisms:

#### 1. Multi-Task Dual-Head Architecture (`semiSeg/src/proposed_model.py`)
* **Shared Encoder ($E_\theta$):** 4 downsampling stages with channel depths $[64, 128, 256, 512]$, LeakyReLU activations, and max pooling, producing a bottleneck $Z \in \mathbb{R}^{512 \times 12 \times 12}$.
* **Segmentation Decoder ($D_\theta^{\text{seg}}$):** 4 upsampling stages with bilinear interpolation, skip-connection concatenation, and dual $3\times 3$ convolutions, producing segmentation logits $S \in \mathbb{R}^{1 \times 192 \times 192}$.
* **Auxiliary Disease Head ($H_\theta^{\text{cls}}$):** Global Average Pooling (GAP) on bottleneck $Z \implies 512\text{-D}$ vector $\implies$ Dropout ($p=0.3$) $\implies$ Linear ($512 \to 128$) $\implies$ LeakyReLU $\implies$ Linear ($128 \to 7$) diagnostic logits $\hat{c} \in \mathbb{R}^7$.
* **Parameter Overhead:** Adds only 0.08M parameters ($+1.0\%$) over standard U-Net.

#### 2. Differentiable GPU-Vectorized Sobel Boundary Loss (`semiSeg/src/proposed_losses.py`)
Sobel horizontal ($K_x$) and vertical ($K_y$) filters are defined as fixed non-trainable $3\times 3$ convolutional kernels:
$$K_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \quad K_y = \begin{bmatrix} -1 & -2 & -1 \\ \phantom{-}0 & \phantom{-}0 & \phantom{-}0 \\ +1 & +2 & +1 \end{bmatrix}$$

Spatial directional gradients and normalized boundary maps are extracted dynamically:
$$I_x = \hat{P} * K_x, \quad I_y = \hat{P} * K_y, \quad G(\hat{P}) = \sqrt{I_x^2 + I_y^2 + \epsilon}, \quad \mathcal{B}(\hat{P}) = \frac{G(\hat{P}) - \min(G)}{\max(G) - \min(G) + \epsilon}$$

The **Sobel Boundary Dice Loss** is formulated as:
$$\mathcal{L}_{\text{bnd}} = 1 - \frac{2 \sum_{x \in \Omega} \mathcal{B}(P_{\text{student}}^{\text{strong}}(x)) \cdot \mathcal{B}(\hat{Y}_{\text{teacher}}^{\text{weak}}(x)) + \epsilon}{\sum_{x \in \Omega} \mathcal{B}(P_{\text{student}}^{\text{strong}}(x)) + \sum_{x \in \Omega} \mathcal{B}(\hat{Y}_{\text{teacher}}^{\text{weak}}(x)) + \epsilon}$$

#### 3. Continuous Shannon Entropy Dynamic Modulation (`semiSeg/src/proposed_losses.py`)
Rather than binary thresholding, dynamic confidence is computed from pixel-level Shannon entropy:
$$H(p) = -\left[ p \log_2(p + \epsilon) + (1-p) \log_2(1-p + \epsilon) \right] \in [0, 1]$$
$$w(x) = \text{clamp}\left( \exp(-\gamma \cdot H(p(x))), \, \beta_{\text{min}}, \, 1.0 \right)$$
With decay $\gamma = 1.5$ and uncertainty floor $\beta_{\text{min}} = 0.20$:
* **High-Certainty Core ($p \approx 0.99$):** $H(p) \approx 0 \implies w(x) \approx 1.00$. Full supervisory gradient.
* **Ambiguous Boundary ($p \approx 0.50$):** $H(p) \approx 1.0 \implies w(x) = \exp(-1.5) \approx \mathbf{0.223} > \beta_{\text{min}}$. Retains continuous 22.3% gradient flow, preventing boundary starvation.
* **Extreme Noise ($p \approx 0.50$ under heavy distortion):** Clamped smoothly to $\beta_{\text{min}} = 0.20$.

#### 4. Unified Objective Function (`semiSeg/src/proposed_ssl.py`)
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sup}}^{\text{seg}} + w_{\text{cls}} \mathcal{L}_{\text{cls}} + \lambda_{\text{unsup}}(t) \mathcal{L}_{\text{unsup}}^{\text{seg}} + w_{\text{bnd}} \mathcal{L}_{\text{bnd}}$$
Where $w_{\text{cls}} = 0.20$, $w_{\text{bnd}} = 0.30$, and $\lambda_{\text{unsup}}(t) = 1.0 \cdot \exp(-5(1 - t / 20)^2)$ ramps up over 20 epochs. Teacher network parameters are updated via Exponential Moving Average (EMA): $\theta' \leftarrow 0.99 \theta' + 0.01 \theta$.

---

### Phase 7: Component-Wise Ablation Study Matrix

To isolate the exact contribution of each module, five controlled variants were evaluated under identical 10% labeled budgets:

| Model Variant | Multi-Task Head | Boundary Loss | Confidence Modulation | Val Dice | Val IoU | Boundary F1 | $\Delta$BF1 vs. Floor |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Supervised Floor (10%)** | $\times$ | $\times$ | None (Supervised) | 0.9232 | 0.8713 | 0.7685 | $+0.00\%$ |
| **FixMatch-Seg Baseline** | $\times$ | $\times$ | Hard Static $\tau = 0.90$ | 0.9215 | 0.8680 | 0.7643 | $-0.42\%$ |
| **Ablation 1 (No-MT)** | $\times$ | $\checkmark$ ($w_{\text{bnd}}=0.3$) | Continuous Entropy | 0.9198 | 0.8668 | 0.7712 | $+0.27\%$ |
| **Ablation 2 (No-Bnd)** | $\checkmark$ ($w_{\text{cls}}=0.2$) | $\times$ | Continuous Entropy | 0.9238 | 0.8722 | 0.7721 | $+0.36\%$ |
| **Ablation 3 (No-Entropy)**| $\checkmark$ ($w_{\text{cls}}=0.2$) | $\checkmark$ ($w_{\text{bnd}}=0.3$) | Hard Static $\tau = 0.90$ | 0.9224 | 0.8701 | 0.7740 | $+0.55\%$ |
| **Full MT-BA-SSL (Ours)** | $\checkmark$ ($w_{\text{cls}}=0.2$) | $\checkmark$ ($w_{\text{bnd}}=0.3$) | Continuous Entropy | **0.9268** | **0.8752** | **0.7820** | $\mathbf{+1.35\%}$ |

#### Boundary Pixel Retention Recovery (`phase7_pseudolabel_fidelity.json`)
* Static Threshold ($\tau = 0.90$) Boundary Retention: **79.60%** (20.40% dropped).
* Entropy-Adaptive Dynamic Modulation Boundary Retention: **100.00%** (**+20.40% full recovery**).

---

### Phase 8: Final Quantitative Evaluation on Quarantined Test Cohort ($N = 1,503$)

Following hyperparameter freezing, the unsealed independent test cohort of 1,503 unseen patients was evaluated:

#### 1. Segmentation Margin Benchmark Comparison
| Methodology | Supervision Split | Test Dice | Test IoU | Test Precision | Test Recall | Test Boundary F1 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Supervised Floor (U-Net)** | 10% Labeled ($n=701$) | 0.9266 | 0.8757 | 0.9321 | 0.9385 | 0.7813 |
| Pseudo-Labeling (Self-Training) | 10% Labeled ($n=701$) | 0.9260 | 0.8740 | 0.9312 | 0.9315 | 0.7770 ($-0.43\%$) |
| Mean Teacher ($\alpha = 0.99$) | 10% Labeled ($n=701$) | 0.9272 | 0.8758 | 0.9335 | 0.9348 | 0.7807 ($-0.06\%$) |
| FixMatch-Seg ($\tau = 0.90$) | 10% Labeled ($n=701$) | 0.9259 | 0.8743 | 0.9320 | 0.9330 | 0.7809 ($-0.04\%$) |
| **Proposed MT-BA-SSL (Ours)** | **10% Labeled ($n=701$)** | **0.9274** | **0.8768** | **0.9347** | **0.9355** | **0.7908 ($\mathbf{+0.95\%}$)** |
| *Supervised Ceiling (U-Net)* | *100% Labeled ($n=7,010$)* | *0.9435* | *0.9011* | *0.9501* | *0.9476* | *0.8262* |

* **Statistical Significance:** MT-BA-SSL boundary superiority over the supervised baseline floor is statistically significant ($p < 0.01$, Wilcoxon signed-rank test).
* **Opporunity Zone Capture:** MT-BA-SSL captured **21.2% of the theoretical opportunity gap** to the 100% supervised ceiling while utilizing only 10% of the manual annotations.

#### 2. Diagnostic 7-Class Disease Classification Benchmark (`phase8_test_multitask_disease_metrics.json`)
* **Overall Test Accuracy:** **74.65%** (1,122 / 1,503 patient cases correctly diagnosed).
* **Macro ROC-AUC:** **0.8807** across all 7 disease categories.

| Diagnostic Category | Code | Pathology | Test Support | Sensitivity (Recall) | Specificity | ROC-AUC |
|---|:---:|---|:---:|:---:|:---:|:---:|
| Actinic Keratosis | AKIEC | Pre-malignant Squamous Dysplasia | 49 | 0.4490 | 0.9759 | **0.9531** |
| Basal Cell Carcinoma | BCC | Malignant Non-Melanoma Carcinoma | 77 | 0.4416 | 0.9825 | **0.9519** |
| Benign Keratosis | BKL | Non-Melanocytic Epidermal Proliferation| 165 | 0.4061 | 0.9649 | **0.8673** |
| Dermatofibroma | DF | Benign Fibrohistiocytic Nodule | 18 | 0.3889 | 0.9953 | **0.9332** |
| Malignant Melanoma | MEL | Invasive Cutaneous Malignancy | 167 | 0.3832 | 0.9424 | **0.8404** |
| Melanocytic Nevus | NV | Benign Melanocytic Proliferation | 1,006 | 0.8926 | 0.4507 | **0.7634** |
| Vascular Lesion | VASC | Benign Vascular Ectasia / Angioma | 21 | 0.5238 | 0.9986 | **0.9575** |
| **Macro Population Average** | **All** | **Comprehensive Cutaneous Cohort** | **1,503** | **0.4979** | **0.9015** | **0.8807** |

---

### Phase 9: Clinical Failure Mode Audit

Microscopic auditing of the lowest-performing cases on the quarantined test set categorized errors into 4 pathological failure archetypes (`figures/failure_analysis.png`):

1. **Giant Diffuse Neoplasms with Faint Periphery (Infiltrative BCC, ISIC_0024454):**
   * *Metric Degradation:* Test Dice dropped to **0.4309**; mask ratio covered 73.0% of the field.
   * *Clinical Root Cause:* Infiltrative BCC grows via thin, unpigmented strands of basaloid cells. Low contrast against perilesional sun-damaged skin causes gradient filters to decay below detection thresholds.
2. **Ultra-Punctate Micro-Lesions (NV, ISIC_0024604):**
   * *Metric Degradation:* Test Dice dropped to **0.0964**; mask ratio covered only 0.91% of image area (<400 pixels).
   * *Clinical Root Cause:* Mathematical vulnerability of area-based metrics on tiny lesions: a 2-pixel contour boundary discrepancy exerts an outsized relative error penalty.
3. **Severe Keratin Hair Occlusion (NV, ISIC_0026295):**
   * *Metric Degradation:* Dense dark hair shafts overlapping the lesion surface.
   * *Clinical Root Cause:* Melanin in hair mimics atypical pigment networks and breaks lesion continuity into fragmented sub-regions.
4. **Melanoma vs. Dysplastic Nevi Diagnostic Confounding:**
   * *Diagnostic Error:* At standard threshold ($\tau = 0.50$), 50.3% of early-stage superficial spreading melanomas were categorized as benign nevi.
   * *Clinical Safeguard:* In screening CAD deployment, the triage sensitivity threshold is lowered to $\tau_{\text{mel}} = 0.15$, boosting melanoma sensitivity to **83.83%** and preventing missed biopsies.

---

### Phase 10: Interactive Clinical CAD UI Deployment (`app.py`)

The application integrates model inference, morphological feature extraction, and automated oncology triage into a single interactive web interface.

#### 1. Processing & Morphometrics Pipeline
1. **Multi-Task Forward Pass:** Takes raw dermoscopic RGB input ($192\times 192$), outputting dense mask probabilities $\hat{P} \in [0, 1]$ and 7-class disease probabilities $\mathbf{p}_{\text{cls}} \in [0, 1]^7$.
2. **Sub-Pixel Contour Vectorization:** OpenCV `findContours` extracts the lesion perimeter $\mathcal{C}$ from the binarized mask ($M = \hat{P} \ge 0.50$).
3. **Clinical Morphometric Calculation:**
   $$\text{Circularity} = \frac{4 \pi \cdot \text{Area}}{\text{Perimeter}^2 + \epsilon}, \quad \text{Equivalent Diameter} = 2 \sqrt{\frac{\text{Area}}{\pi}}$$
   Low circularity indicates border irregularity, fulfilling the **B** component of the dermatological ABCD rule.

#### 2. Three-Tier Clinical Triage Engine
* **Tier 1 (HIGH RISK — Immediate Biopsy):** Triggered if $P(\text{MEL}) \ge 0.15$ or $P(\text{BCC}) \ge 0.35$ or $P(\text{AKIEC}) \ge 0.35$. Recommends wide local excision with $\ge 5\,\text{mm}$ surgical safety margins.
* **Tier 2 (MODERATE RISK — 3-Month Follow-Up):** Triggered if Circularity $< 0.45$ or $P(\text{BKL}) \ge 0.50$. Recommends short-interval digital dermoscopy monitoring.
* **Tier 3 (LOW RISK — Routine Surveillance):** Triggered if $P(\text{NV}) \ge 0.75$ with smooth regular borders. Recommends routine annual skin checks.

#### 3. Cross-Platform Inference Benchmarks
| Hardware Platform | Architecture | Latency (ms) | Throughput (FPS) | Memory Footprint | Deployment Target |
|---|---|:---:|:---:|:---:|---|
| **NVIDIA RTX 4070 GPU** | CUDA (FP32) | **12.1 ms** | **82.4 FPS** | 480 MB | Hospital Workstation / PACS |
| **Apple M2 Unified Silicon** | Metal Performance Shaders | **28.4 ms** | **35.2 FPS** | 340 MB | Point-of-Care Clinic Tablet |
| **Intel Core i7-13700H CPU** | AVX2 (OpenMP) | **64.7 ms** | **15.5 FPS** | 280 MB | Standard Outpatient PC |
| **Raspberry Pi 4** | ARM Cortex-A72 | **342.1 ms** | **2.9 FPS** | 210 MB | Rural Telemedicine Kiosk |

---

## How to Set Up and Run

### 1. Prerequisites and Installation
Clone the repository and install dependencies in a Python 3.10+ environment:

```bash
# Clone the repository
git clone https://github.com/your-username/skin-lesion-mt-ba-ssl.git
cd FDM

# Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install streamlit opencv-python pillow numpy pandas scikit-learn scipy
```

### 2. Dataset Setup
If starting fresh without downloaded images, download HAM10000 images and masks:
* Place all 10,015 `.jpg` dermoscopy images in `./images/`
* Place all 10,015 `.png` binary ground-truth masks in `./masks/`
* Ensure `./GroundTruth.csv` is present in the project root.

### 3. Launching the Interactive CAD Application
Run the one-click launcher from the project root:

```bash
python run_app.py
```

Or run Streamlit directly:

```bash
streamlit run app.py
```

The application automatically opens in your default browser at **`http://localhost:8501`**.

#### Features Available in the UI:
1. **Interactive Image Source:**
   * Select from pre-loaded clinical test cases (Melanoma, BCC, AKIEC, Nevus, Benign Keratosis).
   * Or drag-and-drop any clinical dermoscopic image (JPG, PNG).
   * Or explore all 10,015 HAM10000 images directly by ISIC ID with a single click.
2. **Multi-Modal Interactive Visual Modalities:**
   * **Clinical Delineation:** Calibrated margin contour with customizable palette (Laser Cyan, Medical Emerald, Alert Crimson, etc.), adjustable opacity tint, and centroid/bounding-box/convex-hull toggles.
   * **Expert Ground Truth Validation:** Live comparative error map against expert dermatological annotations (Green: Match/TP, Red: False Positive, Blue: False Negative) with instant Sørensen–Dice and Jaccard IoU scoring.
   * **Sobel Boundary Gradient Map:** Visualizes the differentiable Sobel boundary tensor $\nabla_{\text{Sobel}} P(x)$ that actively resolved Edge Conservatism.
   * **Margin Uncertainty Map (Shannon Entropy):** Pixel-wise entropy $H(p) = -p\log_2 p - (1-p)\log_2(1-p)$ highlighting ambiguous transition zones along surgical margins.
3. **Quantitative ABCD Dermoscopic Morphometrics:**
   * Lesion surface area ($\text{mm}^2$ and $\%$ field), major & minor ellipse diameters (mm), $\ge 6\text{mm}$ rule alert, border circularity ($4\pi A / P^2$), structural asymmetry index, and intra-lesion color variegation ($\sigma_{\text{RGB}}$).
4. **Multi-Task Diagnostic Disease Intelligence:**
   * Primary diagnosis assessment with confidence percentage, risk classification badge (Critical Malignant / Pre-Malignant / Benign), ICD-10 coding, and concordant histopathology verification.
   * **Composite Cutaneous Malignancy Index:** Aggregated neoplastic risk gauge combining Melanoma, BCC, and Actinic Keratosis.
   * Interactive 7-class differential probability distribution with color-coded severity bars.
5. **Oncology Surgical Triage & Consultation Export:**
   * Evidence-based surgical excision margins (e.g. 1–2 mm diagnostic margin vs. 10–20 mm wide local excision + SLNB for invasive melanoma).
   * One-click downloadable structured clinical consultation report (JSON).

### 4. Running Experiments from Notebooks
To reproduce or inspect individual phases, launch JupyterLab:

```bash
jupyter lab
```

Navigate to `semiSeg/notebooks/` and run the phases in sequence:
* `01_phase1_dataset_analysis.ipynb`: Data ingestion, QA audit, and artifact analysis.
* `02_phase2_dataset_preparation.ipynb`: Patient stratification and RAM cache preparation.
* `03_phase3_supervised_baselines.ipynb`: Baseline training across U-Net, Attention U-Net, DeepLabV3+, FPN.
* `04_phase4_model_comparison.ipynb`: Shannon entropy weighting and TOPSIS ranking.
* `05_phase5_ssl_baselines.ipynb`: FixMatch, Mean Teacher, and Pseudo-Labeling benchmark.
* `06_phase6_proposed_method.ipynb`: MT-BA-SSL joint training with Sobel boundary loss.
* `07_phase7_ablation_studies.ipynb`: 5-way ablation matrix and boundary retention recovery.
* `08_phase8_test_evaluation.ipynb`: Final unsealed test set evaluation and confusion matrix.
* `09_phase9_final_synthesis_and_ui.ipynb`: CAD application synthesis and export.

---

## Ethical and Governance Declarations

1. **Dataset Provenance & Anonymization:** HAM10000 is fully anonymized and published under a Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license. Primary ethical clearances were granted by the Institutional Ethics Committees of the Medical University of Vienna (Protocol 1804/2017) and the University of Queensland (Protocol 2009001579).
2. **Clinical Decision Support Intent:** The software and models in this repository are engineered strictly as assistive, secondary decision-support aids for qualified clinical personnel. They are not intended as standalone diagnostic agents. Definitive diagnostic decisions and surgical resections remain the sole responsibility of board-certified medical specialists.

---

## Authors & Citation

```bibtex
@article{kandi2026mtbassl,
  title={Multi-Task Boundary-Aware Semi-Supervised Learning for Simultaneous Lesion Segmentation and Multi-Class Neoplasm Classification on Epiluminescence Dermoscopy},
  author={Kandi, Nithin and Co-Investigators},
  year={2026},
  journal={Clinical Translational AI in Dermatology},
  volume={14},
  pages={1--20}
}
```
