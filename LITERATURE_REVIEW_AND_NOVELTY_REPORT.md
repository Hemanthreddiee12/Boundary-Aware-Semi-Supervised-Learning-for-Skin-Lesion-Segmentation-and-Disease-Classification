# Literature Review, Comparison Matrix & Refined Novelty Positioning

## 1. Verified Key Literature (Foundational & Recent)

All bibliographic records below were verified against primary venues, PMC, arXiv, IEEE CSDL, or DOI records during this audit.

### Foundational Works
1. **Ronneberger, Fischer & Brox (2015)** — *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015, pp. 234–241.
2. **Lee (2013)** — *Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks*, ICML Workshop.
3. **Tarvainen & Valpola (2017)** — *Mean Teachers Are Better Role Models*, NeurIPS 2017, pp. 1195–1204.
4. **Sohn et al. (2020)** — *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence*, NeurIPS 2020.
5. **Tschandl, Rosendahl & Kittler (2018)** — *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, Scientific Data 5:180161 (`doi:10.1038/sdata.2018.161`, `PMC6091241`).
6. **Codella et al. (2019)** — *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by ISIC*, `arXiv:1902.03368`.
7. **Kervadec et al. (2019)** — *Boundary loss for highly unbalanced segmentation*, MIDL 2019, pp. 285–296.
8. **Xie et al. (2020)** — *Mutual Bootstrapping Deep Convolutional Neural Networks for Skin Lesion Segmentation and Classification*, IEEE TMI 39(7):2482–2493.

### Uncertainty-Aware, Boundary-Aware & Multi-Task SSL Works
9. **Yu et al. (2019)** — *Uncertainty-aware Self-ensembling Model for Semi-supervised 3D Left Atrium Segmentation (UA-MT)*, MICCAI 2019, pp. 605–613.
10. **Ouali, Hudelot & Tami (2020)** — *Semi-Supervised Semantic Segmentation with Cross-Consistency Training (CCT)*, CVPR 2020, pp. 12674–12684.
11. **Luo et al. (2021)** — *Semi-supervised Medical Image Segmentation through Dual-Task Consistency (DTC)*, AAAI 2021, pp. 8801–8809.
12. **Chu, Li, Vo, Summers & Sizikova (2021)** — *Improving Weakly Supervised Lesion Segmentation Using Multi-Task Learning*, MIDL 2021 (PMLR 143; evaluated on CT liver lesions and dermoscopic skin lesions). Code: `https://github.com/esizikova/weaklesionmtl`.
13. **Lu et al. (2023)** — *Uncertainty-aware Pseudo-label and Consistency for Semi-supervised Medical Image Segmentation (UPC)*, Biomedical Signal Processing and Control 79:104203. Uses KL variance between student and teacher to rectify noisy pseudo-labels instead of hard thresholds. Code: `https://github.com/GXU-GMU-MICCAI/UPC-Pytorch`.
14. **Li, Lian, Luo & Li (2024)** — *Contour-aware Consistency for Semi-supervised Medical Image Segmentation (CAC)*, Biomedical Signal Processing and Control (March 2024). Shared encoder with vanilla + contour-enhanced auxiliary decoder and self-contrastive inconsistency loss. Code: `https://github.com/SmileJET/CAC4SSL`.
15. **BoANet (2024)** — *Boundary-Aware Uncertainty Suppression for Semi-Supervised Medical Image Segmentation*, IEEE Computer Society Digital Library (2024, `10422862`). Dual-task foreground/background maps with geometric boundary constraint loss and weighted CE.
16. **Boundary Feature Alignment (2025)** — *Boundary feature alignment for semi-supervised medical image segmentation*, Pattern Recognition, `doi:10.1016/j.patcog.2025.111946` (published online 19 June 2025).
17. **Wang, Zhang & Li (2026)** — *SegMan-based dual-prior network with boundary-augmented hybrid attention for robust skin lesion segmentation*, PLoS One 21(3):e0344622 (`doi:10.1371/journal.pone.0344622`).

---

## 2. Literature Comparison Matrix

| Method | Year | Domain / Dataset | Supervision | Seg. | Cls. | Boundary Mechanism | Uncertainty Mechanism | Pseudo-Label Strategy | Relationship to MT-BA-SSL |
|---|---:|---|---|:---:|:---:|---|---|---|---|
| Mean Teacher | 2017 | General | SSL | — | ✓ | None | None | EMA soft consistency | EMA teacher foundation |
| FixMatch | 2020 | General | SSL | — | ✓ | None | Hard threshold `τ=0.95` | Hard pseudo-label (weak→strong) | Static threshold failure mode |
| UA-MT | 2019 | 3D LA MRI | SSL | ✓ | — | None | MC-Dropout variance | Uncertainty-filtered EMA MSE | Prior uncertainty-aware SSL (multi-pass) |
| CCT | 2020 | Natural / Seg. | SSL | ✓ | — | None | None | Multi-decoder feature perturbation | Perturbation consistency baseline |
| DTC | 2021 | 3D LA / Pancreas | SSL | ✓ | — | Signed distance map (SDM) | None | Dual-task consistency | Prior geometry-consistency SSL |
| MB-DCNN | 2020 | ISIC 2017 / PH2 | Full sup. | ✓ | ✓ | None | None | Supervised mutual bootstrapping | Prior skin lesion seg+cls coupling |
| Chu et al. | 2021 | CT / Dermoscopy | Weakly sup. | ✓ | Aux. | None | None | RECIST-cluster aux. label | Prior multi-task lesion seg. |
| UPC | 2023 | 3D LA MRI | SSL | ✓ | — | None | KL variance (student vs teacher) | Continuous uncertainty rectification | Replaces fixed threshold (like MT-BA-SSL) |
| CAC | 2024 | LA / Pancreas / ACDC | SSL | ✓ | — | Contour-enhanced decoder | Dual-decoder disagreement | Combined pseudo-label + self-contrast | Prior contour-aware SSL |
| BoANet | 2024 | LA / Pancreas / BraTS | SSL | ✓ | — | `FG × BG` boundary mask | Uncertainty suppression | Mean Teacher + weighted CE | Prior boundary-uncertainty SSL |
| BFA | 2025 | 3D Med. Seg. | SSL | ✓ | — | Boundary feature alignment | Feature alignment | Boundary-aware SSL | Recent boundary-focused SSL |
| **MT-BA-SSL** | **2026** | **HAM10000 (2D)** | **SSL (10% L)** | **✓** | **Aux. (7-cls)** | **Differentiable 3×3 Sobel Dice** | **Continuous exp. entropy `w(p)`** | **Single-pass weak→strong + v2 EMA** | **Subject of this audit & revision** |

---

## 3. Refined & Defensible Novelty Positioning

### Claims **Withdrawn** (Overstated / Refuted by Prior Literature)
- Do **not** claim U-Net, Sobel edge filters, Shannon entropy, EMA teachers, or multi-task seg+cls learning are individually novel.
- Do **not** claim to be the *"first boundary-aware SSL framework"* (preceded by DTC 2021, CAC 2024, BoANet 2024, BFA 2025).
- Do **not** claim to be the *"first uncertainty-aware SSL method replacing fixed thresholds"* (preceded by UA-MT 2019, UPC 2023).
- Do **not** claim to be the *"first multi-task weakly/semi-supervised lesion segmentation method"* (preceded by MB-DCNN 2020 for full sup. and Chu et al. 2021 for weakly sup. dermoscopy).
- Do **not** claim SOTA performance or clinical validation.

### Defensible, Narrower Contributions (Pending Full-Data v2 Confirmation)
1. **Diagnostic Characterization of Boundary-Pixel Exclusion in Dermoscopic SSL:** Quantifying how static confidence thresholds disproportionately exclude uncertain lesion-boundary transition pixels relative to interior/background pixels across multiple thresholds and boundary-band widths—explicitly paired with pseudo-label error rates (showing retained-vs-discarded accuracy trade-offs rather than assuming discarded pixels are always correct).
2. **Lightweight Integration of Single-Pass Entropy Weighting + Differentiable Sobel Boundary Dice + Auxiliary Diagnostic Head:** A computationally inexpensive (`+1.64%` parameters at matched `[16,32,64,128]` width, zero MC-Dropout passes, zero offline EDT precomputation) formulation designed specifically for 2D dermoscopic SSL.
3. **Open Reproducibility & Failure-Audit Framework:** Full disclosure of implementation bugs (double-sigmoid Dice, capacity mismatch, image-level splitting, hardcoded ablations), automated regression tests, lesion-grouped nested split scripts, and transparent rare-class diagnostic failure analysis (`DF`/`VASC` recall collapse).
