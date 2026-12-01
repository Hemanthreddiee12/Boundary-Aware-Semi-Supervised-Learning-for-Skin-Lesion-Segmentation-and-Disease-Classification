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
    Computes normalized gradient magnitude: E = sqrt(Gx^2 + Gy^2 + eps).
    """
    def __init__(self, in_channels: int = 1):
        super().__init__()
        # Sobel X: horizontal gradient
        kx = torch.tensor([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0

        # Sobel Y: vertical gradient
        ky = torch.tensor([[-1.0, -2.0, -1.0],
                           [ 0.0,  0.0,  0.0],
                           [ 1.0,  2.0,  1.0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0

        self.register_buffer('kernel_x', kx)
        self.register_buffer('kernel_y', ky)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, 1, H, W) in [0, 1] range (probabilities or soft masks)
        Returns:
            edge_map: Tensor of shape (B, 1, H, W) normalized in [0, 1]
        """
        kx = self.kernel_x.to(device=x.device, dtype=x.dtype)
        ky = self.kernel_y.to(device=x.device, dtype=x.dtype)
        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        edge = torch.sqrt(gx ** 2 + gy ** 2 + 1e-7)
        return torch.clamp(edge, 0.0, 1.0)


class BoundaryDiceLoss(nn.Module):
    """
    Boundary Dice Loss:
    Measures contour overlap between predicted boundary map E(P) and target boundary map E(Y).
    Ensures subtle and ambiguous lesion boundaries receive active gradient guidance.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
        self.extractor = SobelBoundaryExtractor()

    def forward(self, pred_probs: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_probs: Predicted probabilities (after sigmoid), shape (B, 1, H, W)
            target_masks: Ground truth or pseudo-labels, shape (B, 1, H, W)
        """
        pred_edges = self.extractor(pred_probs)
        target_edges = self.extractor(target_masks.float())

        intersection = (pred_edges * target_edges).sum(dim=(2, 3))
        union = pred_edges.sum(dim=(2, 3)) + target_edges.sum(dim=(2, 3))

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


def compute_entropy_adaptive_weight(
    probs: torch.Tensor,
    gamma: float = 1.5,
    min_weight: float = 0.20
) -> torch.Tensor:
    """
    Entropy-Adaptive Confidence Weighting:
    Replaces static binary threshold tau=0.90 with continuous entropy modulation.
    
    Formula:
        H(p) = -p * log2(p + eps) - (1 - p) * log2(1 - p + eps)
        w(x) = exp(-gamma * H(p))
    
    Properties:
    - Pure foreground (p=1.0) or background (p=0.0): H(p)=0 -> w(x)=1.0 (Full confidence)
    - Ambiguous border (p=0.5): H(p)=1.0 -> w(x)=exp(-gamma) ~ 0.22 (Maintains active gradient!)
    - Never drops to 0.0, completely preventing the 'Edge Conservatism' contour retraction bug.
    """
    eps = 1e-7
    p = torch.clamp(probs, eps, 1.0 - eps)
    entropy = -p * torch.log2(p) - (1.0 - p) * torch.log2(1.0 - p)
    # Normalized weight in [min_weight, 1.0]
    raw_weight = torch.exp(-gamma * entropy)
    return torch.clamp(raw_weight, min=min_weight, max=1.0)


class MultiTaskLoss(nn.Module):
    """
    Composite Multi-Task Loss:
    L_total = L_seg + lambda_bound * L_bound + lambda_cls * L_cls
    
    where:
    - L_seg = 0.5 * BCE + 0.5 * SoftDice
    - L_bound = BoundaryDiceLoss
    - L_cls = CrossEntropyLoss (7-class disease diagnosis)
    """
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        boundary_weight: float = 0.3,
        cls_weight: float = 0.2,
        label_smoothing: float = 0.05
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.cls_weight = cls_weight

        self.bce_fn = nn.BCEWithLogitsLoss()
        self.dice_fn = DiceLoss()
        self.boundary_fn = BoundaryDiceLoss()
        self.cls_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        seg_logits: torch.Tensor,
        target_masks: torch.Tensor,
        cls_logits: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass computing all multi-task components.
        """
        loss_dict = {}

        # 1. Segmentation Losses
        probs = torch.sigmoid(seg_logits)
        loss_bce = self.bce_fn(seg_logits, target_masks)
        loss_dice = self.dice_fn(probs, target_masks)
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

        # 3. Diagnostic Classification Loss (if provided and enabled)
        if self.cls_weight > 0 and cls_logits is not None and target_labels is not None:
            loss_cls = self.cls_fn(cls_logits, target_labels)
            loss_dict['loss_cls'] = loss_cls.item()
            total_loss = total_loss + self.cls_weight * loss_cls
        else:
            loss_dict['loss_cls'] = 0.0

        loss_dict['loss_total'] = total_loss.item()
        return total_loss, loss_dict
