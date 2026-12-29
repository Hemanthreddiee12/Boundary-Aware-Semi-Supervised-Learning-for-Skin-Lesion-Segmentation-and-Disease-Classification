import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Differentiable Soft Dice Loss for binary segmentation.

    Args:
        smooth: Additive smoothing constant to prevent division by zero.
        from_logits: If True (default), applies sigmoid to predictions internally.
            If False, assumes inputs are already probabilities in [0, 1].
            Passing probabilities when from_logits=True causes a double-sigmoid bug.
    """
    def __init__(self, smooth: float = 1e-5, from_logits: bool = True):
        super().__init__()
        self.smooth = smooth
        self.from_logits = from_logits

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(preds) if self.from_logits else preds
        probs_flat = probs.reshape(probs.size(0), -1)
        targets_flat = targets.reshape(targets.size(0), -1).float()

        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class WeightedSoftDiceLoss(nn.Module):
    """
    Pixel-weighted Soft Dice Loss operating directly on probabilities in [0, 1].
    Computes 1 - (2 * sum(w * p * y) + smooth) / (sum(w * p) + sum(w * y) + smooth) per sample.
    """
    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, probs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        w = weights.reshape(probs.size(0), -1).float()
        p = probs.reshape(probs.size(0), -1)
        y = targets.reshape(targets.size(0), -1).float()

        intersection = (w * p * y).sum(dim=1)
        denom = (w * p).sum(dim=1) + (w * y).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """
    Compound Binary Cross-Entropy + Soft Dice Loss.
    Standard, stable loss for medical lesion segmentation.
    """
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return self.bce_weight * loss_bce + self.dice_weight * loss_dice


class FocalDiceLoss(nn.Module):
    """
    Binary Focal Loss + Soft Dice Loss for handling hard boundary pixels.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, dice_weight: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = (self.alpha * (1.0 - pt) ** self.gamma * bce_loss).mean()
        dice_loss = self.dice(logits, targets)
        return (1.0 - self.dice_weight) * focal_loss + self.dice_weight * dice_loss
