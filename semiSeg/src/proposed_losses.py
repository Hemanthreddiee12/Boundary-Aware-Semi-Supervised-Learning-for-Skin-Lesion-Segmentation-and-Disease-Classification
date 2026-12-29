"""
Proposed Losses for Phase 6:
1. SobelBoundaryExtractor: Differentiable GPU-vectorized boundary contour extraction.
2. BoundaryDiceLoss: Penalizes mismatch along lesion edges, directly resolving Edge Conservatism.
3. EntropyAdaptiveWeight: Continuous uncertainty-adaptive confidence weighting replacing hard thresholds.
4. MultiTaskLoss: Unified objective balancing segmentation, edge fidelity, and 7-class disease classification.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from semiSeg.src.losses import DiceLoss


class SobelBoundaryExtractor(nn.Module):
    """
    Differentiable boundary extractor using fixed 2D Sobel convolutional kernels.

    Supports configurable normalization & padding modes for mathematical auditing:
    - norm_mode:
        * 'legacy_eps' : sqrt(Gx^2 + Gy^2 + 1e-7)  [default for backward compatibility; ~3.16e-4 flat floor]
        * 'safe_zero'  : where(Gx^2 + Gy^2 > 0, sqrt(Gx^2 + Gy^2 + 1e-12), 0.0) [exact 0 on flat regions]
        * 'floor_sub'  : clamp(sqrt(Gx^2 + Gy^2 + 1e-7) - sqrt(1e-7), 0, 1)
    - padding_mode:
        * 'zero'       : standard conv2d padding=1 [default; introduces border artifacts on frame-touching lesions]
        * 'reflect'    : F.pad(..., mode='reflect') + valid conv2d
        * 'replicate'  : F.pad(..., mode='replicate') + valid conv2d
        * 'valid'      : unpadded valid conv2d (output H-2 x W-2)
    """
    def __init__(self, in_channels: int = 1, norm_mode: str = 'legacy_eps', padding_mode: str = 'zero'):
        super().__init__()
        self.norm_mode = norm_mode.lower()
        self.padding_mode = padding_mode.lower()
        if self.norm_mode not in ('legacy_eps', 'safe_zero', 'floor_sub'):
            raise ValueError(f"Unknown norm_mode: {norm_mode}")
        if self.padding_mode not in ('zero', 'reflect', 'replicate', 'valid'):
            raise ValueError(f"Unknown padding_mode: {padding_mode}")

        kx = torch.tensor([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0],
                           [ 0.0,  0.0,  0.0],
                           [ 1.0,  2.0,  1.0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0
        self.register_buffer('kernel_x', kx)
        self.register_buffer('kernel_y', ky)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in float32 so 1e-12/1e-7 never underflow to 0 under FP16 CUDA AMP
        in_dtype = x.dtype
        xf = x.float()
        kx = self.kernel_x.to(device=xf.device, dtype=torch.float32)
        ky = self.kernel_y.to(device=xf.device, dtype=torch.float32)
        if self.padding_mode == 'zero':
            gx = F.conv2d(xf, kx, padding=1)
            gy = F.conv2d(xf, ky, padding=1)
        elif self.padding_mode == 'valid':
            gx = F.conv2d(xf, kx, padding=0)
            gy = F.conv2d(xf, ky, padding=0)
        else:
            x_pad = F.pad(xf, (1, 1, 1, 1), mode=self.padding_mode)
            gx = F.conv2d(x_pad, kx, padding=0)
            gy = F.conv2d(x_pad, ky, padding=0)

        g2 = gx ** 2 + gy ** 2
        if self.norm_mode == 'legacy_eps':
            edge = torch.sqrt(g2 + 1e-7)
        elif self.norm_mode == 'safe_zero':
            # Safe zero-gradient branch avoids NaN backward at exact 0 while keeping flat regions strictly 0
            safe_g2 = torch.where(g2 > 0.0, g2, torch.ones_like(g2))
            edge = torch.where(g2 > 0.0, torch.sqrt(safe_g2 + 1e-12), torch.zeros_like(g2))
        else:  # 'floor_sub'
            edge = torch.clamp(torch.sqrt(g2 + 1e-7) - (1e-7 ** 0.5), min=0.0)
        return torch.clamp(edge, 0.0, 1.0).to(dtype=in_dtype if in_dtype == torch.float32 else torch.float32)


class MorphologicalBoundaryExtractor(nn.Module):
    """Differentiable morphological gradient boundary extractor (max_pool dilation - erosion)."""
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dil = F.max_pool2d(x, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        ero = -F.max_pool2d(-x, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        return torch.clamp(dil - ero, 0.0, 1.0)


class LaplacianBoundaryExtractor(nn.Module):
    """Differentiable absolute Laplacian boundary extractor (3x3 4-neighbor kernel)."""
    def __init__(self):
        super().__init__()
        kl = torch.tensor([[0.0,  1.0, 0.0],
                           [1.0, -4.0, 1.0],
                           [0.0,  1.0, 0.0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0
        self.register_buffer('kernel_l', kl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kl = self.kernel_l.to(device=x.device, dtype=x.dtype)
        return torch.clamp(torch.abs(F.conv2d(x, kl, padding=1)), 0.0, 1.0)


class BoundaryDiceLoss(nn.Module):
    """
    Boundary Dice Loss:
    Measures contour overlap between predicted boundary map E(P) and target boundary map E(Y).
    Supports 'sobel' (default), 'morphological', and 'laplacian' differentiable operators,
    configurable Sobel norm_mode & padding_mode, and 'linear' vs 'squared' soft Dice denominator.
    """
    def __init__(
        self,
        smooth: float = 1.0,
        operator: str = 'sobel',
        norm_mode: str = 'legacy_eps',
        padding_mode: str = 'zero',
        dice_mode: str = 'linear',
    ):
        super().__init__()
        self.smooth = smooth
        self.operator = operator.lower()
        self.norm_mode = norm_mode.lower()
        self.padding_mode = padding_mode.lower()
        self.dice_mode = dice_mode.lower()
        if self.dice_mode not in ('linear', 'squared'):
            raise ValueError(f"Unknown dice_mode: {dice_mode}. Choose 'linear' or 'squared'.")
        if self.operator == 'sobel':
            self.extractor = SobelBoundaryExtractor(norm_mode=self.norm_mode, padding_mode=self.padding_mode)
        elif self.operator == 'morphological':
            self.extractor = MorphologicalBoundaryExtractor()
        elif self.operator == 'laplacian':
            self.extractor = LaplacianBoundaryExtractor()
        else:
            raise ValueError(f"Unknown boundary operator: {operator}. Choose 'sobel', 'morphological', or 'laplacian'.")

    def forward(self, pred_probs: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:
        # Compute boundary maps and reduction strictly in float32 for FP16 AMP numerical safety
        pred_edges = self.extractor(pred_probs.float()).float()
        target_edges = self.extractor(target_masks.float()).float()

        intersection = (pred_edges * target_edges).sum(dim=(2, 3))
        if self.dice_mode == 'squared':
            union = (pred_edges ** 2).sum(dim=(2, 3)) + (target_edges ** 2).sum(dim=(2, 3))
        else:
            union = pred_edges.sum(dim=(2, 3)) + target_edges.sum(dim=(2, 3))

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


def compute_entropy_adaptive_weight(
    probs: torch.Tensor,
    gamma: float = 1.5,
    min_weight: float = 0.20,
    eps: float = 1e-7
) -> torch.Tensor:
    """
    Entropy-Adaptive Confidence Weighting:
        H(p) = -p * log2(p) - (1 - p) * log2(1 - p)  in [0, 1]
        w(p) = clamp(exp(-gamma * H(p)), min=min_weight, max=1.0)

    Note on clamp behavior:
        At p = 0.50, H(p) = 1.0, so exp(-1.5 * 1.0) = 0.22313 > 0.20.
        Therefore, with gamma = 1.5 and min_weight = 0.20, the lower clamp is NOT activated;
        it activates only when gamma > ln(1 / min_weight) (~1.6094 for min_weight = 0.20).
    """
    p = torch.clamp(probs, eps, 1.0 - eps)
    entropy = -p * torch.log2(p) - (1.0 - p) * torch.log2(1.0 - p)
    raw_weight = torch.exp(-gamma * entropy)
    return torch.clamp(raw_weight, min=min_weight, max=1.0)


def compute_confidence_weight(
    probs: torch.Tensor,
    mode: str = 'entropy_exp',
    gamma: float = 1.5,
    min_weight: float = 0.20,
    threshold: float = 0.90,
    eps: float = 1e-7
) -> torch.Tensor:
    """
    Unified confidence weighting dispatcher for controlled weighting comparisons:
    - 'entropy_exp'    : clamp(exp(-gamma * H(p)), min_weight, 1.0)
    - 'entropy_linear' : clamp(1 - H(p), min_weight, 1.0)
    - 'max_prob'       : max(p, 1 - p)
    - 'uniform'        : all ones
    - 'hard_tau'       : 1 if max(p, 1 - p) >= threshold else 0
    """
    m = mode.lower()
    if m == 'entropy_exp':
        return compute_entropy_adaptive_weight(probs, gamma=gamma, min_weight=min_weight, eps=eps)
    elif m == 'entropy_linear':
        p = torch.clamp(probs, eps, 1.0 - eps)
        h = -p * torch.log2(p) - (1.0 - p) * torch.log2(1.0 - p)
        return torch.clamp(1.0 - h, min=min_weight, max=1.0)
    elif m == 'max_prob':
        return torch.maximum(probs, 1.0 - probs)
    elif m == 'uniform':
        return torch.ones_like(probs)
    elif m == 'hard_tau':
        return ((probs >= threshold) | (probs <= (1.0 - threshold))).float()
    else:
        raise ValueError(f"Unknown weighting mode: {mode}")


class MultiTaskLoss(nn.Module):
    """
    Composite Multi-Task Loss:
        L_total = (bce_weight * L_BCE + dice_weight * L_Dice) + boundary_weight * L_bnd + cls_weight * L_cls

    FIX (audit): Previously called DiceLoss(from_logits=True) on already-sigmoided `probs`,
    causing a double-sigmoid bug (perfect logits produced loss_dice ~ 0.345 instead of ~0.0).
    Now uses DiceLoss(from_logits=False) directly on `probs`.
    """
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        boundary_weight: float = 0.3,
        cls_weight: float = 0.2,
        label_smoothing: float = 0.05,
        boundary_operator: str = 'sobel',
        boundary_norm_mode: str = 'legacy_eps',
        boundary_padding_mode: str = 'zero',
        boundary_dice_mode: str = 'linear',
        cls_class_weights: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.cls_weight = cls_weight

        self.bce_fn = nn.BCEWithLogitsLoss()
        self.dice_fn = DiceLoss(from_logits=False)
        self.boundary_fn = BoundaryDiceLoss(
            operator=boundary_operator,
            norm_mode=boundary_norm_mode,
            padding_mode=boundary_padding_mode,
            dice_mode=boundary_dice_mode,
        )
        self.cls_fn = nn.CrossEntropyLoss(weight=cls_class_weights, label_smoothing=label_smoothing)

    def forward(
        self,
        seg_logits: torch.Tensor,
        target_masks: torch.Tensor,
        cls_logits: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        loss_dict = {}

        # 1. Segmentation Losses (single sigmoid only!)
        probs = torch.sigmoid(seg_logits)
        loss_bce = self.bce_fn(seg_logits, target_masks.float())
        loss_dice = self.dice_fn(probs, target_masks.float())
        loss_seg = self.bce_weight * loss_bce + self.dice_weight * loss_dice
        loss_dict['loss_bce'] = loss_bce.item()
        loss_dict['loss_dice'] = loss_dice.item()
        loss_dict['loss_seg'] = loss_seg.item()

        # 2. Boundary Edge Loss
        if self.boundary_weight > 0:
            loss_bound = self.boundary_fn(probs, target_masks)
            loss_dict['loss_boundary'] = loss_bound.item()
            total_loss = loss_seg + self.boundary_weight * loss_bound
        else:
            loss_dict['loss_boundary'] = 0.0
            total_loss = loss_seg

        # 3. Diagnostic Classification Loss
        if self.cls_weight > 0 and cls_logits is not None and target_labels is not None:
            loss_cls = self.cls_fn(cls_logits, target_labels)
            loss_dict['loss_cls'] = loss_cls.item()
            total_loss = total_loss + self.cls_weight * loss_cls
        else:
            loss_dict['loss_cls'] = 0.0

        loss_dict['loss_total'] = total_loss.item()
        return total_loss, loss_dict
