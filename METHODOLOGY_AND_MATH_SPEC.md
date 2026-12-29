# MT-BA-SSL Complete Mathematical Formulation & Algorithm 1 Specification

*(Synchronized 1-to-1 with `semiSeg/src/proposed_model.py`, `semiSeg/src/proposed_losses.py`, `semiSeg/src/proposed_ssl.py`, and `semiSeg/src/run_phase2_suite.py`.)*

---

## 1. Notation & Hyperparameters

| Symbol | Meaning | Default Value |
|---|---|---|
| $X_L, Y_L, C_L$ | Labeled RGB image, binary lesion mask $\{0,1\}^{H\times W}$, 7-class label $\{0,\dots,6\}$ | $H=W=192$, batch $B=16$ |
| $X_U^w, X_U^s$ | Weakly & strongly augmented unlabeled views (shared geometry, photometric-only strong delta) | Batch $B=16$ |
| $F_\theta, F_{\theta'}$ | Student and detached EMA teacher `MultiTaskUNet` networks | Channels $[16,32,64,128]$ (1,998,152 params) |
| $S, P=\sigma(S)$ | Segmentation logits and sigmoid probabilities | $(B,1,192,192)$ |
| $\hat{c}$ | Auxiliary 7-class diagnostic logits | $(B,7)$ |
| $\alpha$ | EMA teacher decay coefficient | `0.99` |
| $\gamma, \beta_{\min}$ | Entropy exponential decay rate & lower clamp floor | `1.5`, `0.20` *(note: $\exp(-1.5)=0.2231>0.20$)* |
| $w_{\mathrm{bnd}}, w_{\mathrm{cls}}$ | Supervised boundary & classification loss weights | `0.3`, `0.2` |
| $\lambda_{\max}$ | Peak unsupervised segmentation consistency weight | `1.0` |
| $\tau_{\mathrm{cls}}$ | Optional pseudo-labeled classification confidence threshold | `0.70` |
| $T_{\mathrm{warm}}, T_u, T_b$ | Supervised warm-up, unsupervised seg. ramp-up, and boundary ramp-up epochs | `5`, `10`, `10` |
| $s$ | Soft Boundary Dice smoothing constant | `1.0` |
| $\epsilon_e, \epsilon_g$ | Entropy clamp epsilon, Sobel gradient stability epsilon | `1e-7`, `1e-7` (`legacy_eps`) or `1e-12` (`safe_zero`) |
| $\text{ls}$ | Cross-entropy label smoothing | `0.05` |

---

## 2. Exact Loss Functions

### 2.1 Supervised Multi-Task Objective
$$\mathcal{L}_{\mathrm{BCE}}(S_L, Y_L) = -\frac{1}{|\Omega|}\sum_{i\in\Omega}\bigl[Y_{L,i}\log\sigma(S_{L,i})+(1-Y_{L,i})\log(1-\sigma(S_{L,i}))\bigr]$$
$$\mathcal{L}_{\mathrm{Dice}}(P_L, Y_L) = 1 - \frac{2\sum_{i\in\Omega}P_{L,i}Y_{L,i}+\epsilon}{\sum_{i\in\Omega}P_{L,i}+\sum_{i\in\Omega}Y_{L,i}+\epsilon}$$
$$\mathcal{L}_{\mathrm{CE}}(\hat{c}_L, C_L) = \text{CrossEntropy}(\hat{c}_L, C_L;\; \text{label\_smoothing}=0.05,\; \text{weight}=\mathbf{w}_c)$$
$$\mathcal{L}_{\mathrm{sup}} = 0.5\,\mathcal{L}_{\mathrm{BCE}}(S_L, Y_L) + 0.5\,\mathcal{L}_{\mathrm{Dice}}(P_L, Y_L) + w_{\mathrm{bnd}}\,\mathcal{L}_{\mathrm{bnd}}(P_L, Y_L) + w_{\mathrm{cls}}\,\mathcal{L}_{\mathrm{CE}}(\hat{c}_L, C_L)$$

### 2.2 Continuous Shannon-Entropy Confidence Weighting
With $p = \mathrm{clamp}(P_U^w, \epsilon_e, 1-\epsilon_e)$ and entropy in bits:
$$H(p) = -p\log_2 p - (1-p)\log_2(1-p) \in [0,1]$$
$$w(p) = \mathrm{clamp}\!\bigl(\exp(-\gamma H(p)),\;\beta_{\min},\;1.0\bigr)$$
*(When comparing mechanisms: `uniform`: $1$; `max_prob`: $\max(p, 1-p)$; `entropy_linear`: $\mathrm{clamp}(1-H(p), \beta_{\min}, 1)$; `hard_tau`: $\mathbb{I}[\max(p,1-p)\ge\tau]$.)*

### 2.3 Unsupervised Segmentation Consistency (Detached Teacher)
Pseudo-label $\hat{Y}_U = \mathbb{I}(P_U^w > 0.5)$, pixel weight map $W = w(P_U^w)$:
$$\mathcal{L}_{\mathrm{wBCE}} = \frac{\sum_{i\in\Omega} W_i\cdot\ell_{\mathrm{BCE}}(S_{U,i}^s, \hat{Y}_{U,i})}{\sum_{i\in\Omega} W_i + \epsilon}, \qquad \mathcal{L}_{\mathrm{wDice}} = 1 - \frac{2\sum_{i\in\Omega} W_i P_{U,i}^s \hat{Y}_{U,i} + \epsilon}{\sum_{i\in\Omega} W_i P_{U,i}^s + \sum_{i\in\Omega} W_i \hat{Y}_{U,i} + \epsilon}$$
$$\mathcal{L}_{\mathrm{unsup}}^{\mathrm{seg}} = 0.5\,\mathcal{L}_{\mathrm{wBCE}} + 0.5\,\mathcal{L}_{\mathrm{wDice}}$$

### 2.4 Differentiable Boundary Dice Loss
Using fixed $3\times3$ Sobel kernels $K_x, K_y$ scaled by $1/4$ (selectable `padding_mode` $\in\{\texttt{zero}, \texttt{reflect}, \texttt{replicate}, \texttt{valid}\}$ and `norm_mode` $\in\{\texttt{legacy\_eps}, \texttt{safe\_zero}, \texttt{floor\_sub}\}$):
$$G_x(P) = \mathrm{pad}(P)*K_x,\qquad G_y(P) = \mathrm{pad}(P)*K_y$$
$$E(P) = \begin{cases}\mathrm{clamp}\bigl(\sqrt{G_x^2+G_y^2+10^{-7}},\,0,\,1\bigr) & \text{(legacy\_eps)}\\\mathrm{clamp}\bigl(\mathbb{I}[G_x^2+G_y^2>0]\sqrt{G_x^2+G_y^2+10^{-12}},\,0,\,1\bigr) & \text{(safe\_zero)}\\\mathrm{clamp}\bigl(\sqrt{G_x^2+G_y^2+10^{-7}}-\sqrt{10^{-7}},\,0,\,1\bigr) & \text{(floor\_sub)}\end{cases}$$
$$\mathcal{L}_{\mathrm{bnd}}(P_s, T_w) = 1 - \frac{2\sum E(P_s)E(T_w) + s}{\sum E(P_s) + \sum E(T_w) + s} \quad \text{(linear denom.; squared denom. available via \texttt{dice\_mode='squared'})}$$
Teacher target $T_w = P_U^w$ (soft probabilities by default; binary $\hat{Y}_U$ optional via `boundary_target_mode='hard'`).

### 2.5 Optional Unsupervised Classification Consistency Extension
*(Clearly separated from base segmentation SSL; toggled by `cls_semi_supervised`.)*
With teacher class probabilities $q_U^w = \mathrm{softmax}(\hat{c}_U^w)$, $\hat{y}_U^c = \arg\max q_U^w$, and mask $m_c = \mathbb{I}(\max q_U^w \ge \tau_{\mathrm{cls}})$:
$$\mathcal{L}_{\mathrm{unsup}}^{\mathrm{cls}} = \frac{\sum_{b} m_{c,b}\cdot\mathrm{CE}(\hat{c}_{U,b}^s, \hat{y}_{U,b}^c)}{\sum_b m_{c,b} + \epsilon}$$

### 2.6 Scheduling & Combined Objective
Sigmoid ramp-up (after optional supervised warm-up $T_{\mathrm{warm}}$):
$$\lambda(t; T_{\mathrm{ramp}}, \lambda_{\max}) = \begin{cases}0 & t < T_{\mathrm{warm}}\\ \lambda_{\max}\exp\!\bigl(-5(1-\min(1, \frac{t-T_{\mathrm{warm}}}{T_{\mathrm{ramp}}}))^2\bigr) & t \ge T_{\mathrm{warm}}\end{cases}$$
$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{sup}} + \lambda_u(t)\,\mathcal{L}_{\mathrm{unsup}}^{\mathrm{seg}} + \lambda_b(t)\,\mathcal{L}_{\mathrm{bnd}}(P_U^s, T_w) + \lambda_u(t)\,w_{\mathrm{cls}}\,\mathcal{L}_{\mathrm{unsup}}^{\mathrm{cls}}\cdot\mathbb{I}[\text{cls\_semi\_supervised}]$$
EMA update after each optimizer step (AdamW, weight decay $10^{-4}$, grad clip $\|\nabla\|_2\le 5.0$, cosine LR $10^{-3}\to 10^{-6}$):
$$\alpha_{\mathrm{eff}}(k) = \min\!\bigl(\alpha,\,1-\tfrac{1}{k+1}\bigr),\qquad \theta' \leftarrow \alpha_{\mathrm{eff}}(k)\,\theta' + \bigl(1-\alpha_{\mathrm{eff}}(k)\bigr)\,\theta$$
*(BatchNorm running buffers are copied from student to teacher at each step.)*

---

## 3. Accurate Computational Terminology (Replaces "Single-Pass Method")
| Method | Teacher Fwd Passes / Unlab. Step | Student Fwd Passes / Unlab. Step | Extra Uncertainty Op | Inference Passes |
|---|---|---|---|---|
| **UA-MT (2D adapt.)** | **$T=8$ MC-Dropout passes** | 1 | Epistemic entropy across $T=8$ | 1 |
| **UPC (2D adapt.)** | 1 | 1 | Pixel-wise Bernoulli KL variance | 1 |
| **Mean Teacher / FixMatch** | 1 | 1 | Static $\max(p,1-p)\ge\tau$ | 1 |
| **MT-BA-SSL** | **1 (no MC-Dropout)** | **1** | Analytic $H(p)$ + $3\times3$ Sobel | **1 (EMA teacher $F_{\theta'}$)** |

*Correct wording:* **"Single-pass uncertainty estimation (no repeated MC-Dropout inference)"**, NOT "single-pass training."

---

## 4. Reproducible Algorithm 1 (19 Steps)
1. Initialize student $F_\theta$ (`MultiTaskUNet [16,32,64,128]`).
2. Initialize EMA teacher $F_{\theta'}\leftarrow\text{deepcopy}(F_\theta)$ with `requires_grad=False`.
3. For epoch $t=1,\dots,T$: compute $\lambda_u(t)$ and $\lambda_b(t)$ using warm-up $T_{\mathrm{warm}}$ and ramp-up horizons $T_u, T_b$.
4. Sample labeled mini-batch $(X_L, Y_L, C_L)$ from $\mathcal{D}_L$ and unlabeled images $X_U$ from $\mathcal{D}_U$ (masks/labels strictly withheld).
5. Apply **shared geometric transform** $g$ (flips, $\pm15^\circ$ rotation) to $X_U$ to preserve pixel alignment.
6. Construct weak view $X_U^w = g(X_U)$ and strong view $X_U^s = \phi_{\mathrm{photo}}(X_U^w)$ (ColorJitter, blur, Gaussian noise only).
7. **Teacher forward pass (detached):** under `torch.no_grad()`, compute $(S_U^w, \hat{c}_U^w) = F_{\theta'}(X_U^w)$, $P_U^w = \sigma(S_U^w)$.
8. Generate hard pseudo-labels $\hat{Y}_U = \mathbb{I}(P_U^w > 0.5)$ and soft/hard boundary target $T_w$.
9. Compute continuous pixel-wise entropy confidence weight map $W = w(P_U^w)$.
10. **Student forward pass (labeled):** $(S_L, \hat{c}_L) = F_\theta(X_L)$, $P_L = \sigma(S_L)$.
11. **Student forward pass (unlabeled strong):** $(S_U^s, \hat{c}_U^s) = F_\theta(X_U^s)$, $P_U^s = \sigma(S_U^s)$.
12. Compute supervised segmentation loss $0.5\mathcal{L}_{\mathrm{BCE}}(S_L, Y_L) + 0.5\mathcal{L}_{\mathrm{Dice}}(P_L, Y_L)$ + $w_{\mathrm{bnd}}\mathcal{L}_{\mathrm{bnd}}(P_L, Y_L)$.
13. Compute auxiliary diagnostic loss $w_{\mathrm{cls}}\mathcal{L}_{\mathrm{CE}}(\hat{c}_L, C_L)$.
14. Compute entropy-weighted unsupervised consistency loss $\mathcal{L}_{\mathrm{unsup}}^{\mathrm{seg}}$.
15. Compute differentiable Sobel Boundary Dice loss $\mathcal{L}_{\mathrm{bnd}}(P_U^s, T_w)$.
16. *(Optional extension only)* If `cls_semi_supervised=True`, compute thresholded $\mathcal{L}_{\mathrm{unsup}}^{\mathrm{cls}}$.
17. Combine $\mathcal{L}_{\mathrm{total}}$, backpropagate, clip $\|\nabla\|_2\le 5.0$, and step AdamW.
18. Update EMA teacher $\theta'\leftarrow\alpha_{\mathrm{eff}}\theta' + (1-\alpha_{\mathrm{eff}})\theta$ and copy BatchNorm buffers; step cosine LR scheduler after epoch.
19. Evaluate **EMA teacher** $F_{\theta'}$ on validation cohort ($\mathcal{D}_{\mathrm{val}}$); atomically save `best_model.pth` strictly by highest `val_dice` and `last_model.pth` for recovery. At final inference, load **`best_model.pth`** (the EMA teacher weights).
