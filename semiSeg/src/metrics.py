from typing import Dict
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_boundary_f1(pred_bin: torch.Tensor, target_bin: torch.Tensor, tolerance: int = 2, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute Boundary F1 (BF1) score on binary masks (B, 1, H, W) using morphological operations on GPU/CPU.
    """
    # Extract 1-pixel morphological boundary: dilate - erode
    pred_dil = F.max_pool2d(pred_bin, kernel_size=3, stride=1, padding=1)
    pred_ero = -F.max_pool2d(-pred_bin, kernel_size=3, stride=1, padding=1)
    pred_bound = (pred_dil - pred_ero) > 0.5

    targ_dil = F.max_pool2d(target_bin, kernel_size=3, stride=1, padding=1)
    targ_ero = -F.max_pool2d(-target_bin, kernel_size=3, stride=1, padding=1)
    targ_bound = (targ_dil - targ_ero) > 0.5

    # Dilate boundaries by tolerance radius
    k = 2 * tolerance + 1
    pred_tol = F.max_pool2d(pred_bound.float(), kernel_size=k, stride=1, padding=tolerance) > 0.5
    targ_tol = F.max_pool2d(targ_bound.float(), kernel_size=k, stride=1, padding=tolerance) > 0.5

    # Precision: fraction of predicted boundary pixels within tolerance of ground-truth boundary
    bound_match_p = (pred_bound & targ_tol).float().sum(dim=(1, 2, 3))
    total_p = pred_bound.float().sum(dim=(1, 2, 3))
    prec_b = (bound_match_p + eps) / (total_p + eps)

    # Recall: fraction of ground-truth boundary pixels within tolerance of predicted boundary
    bound_match_r = (targ_bound & pred_tol).float().sum(dim=(1, 2, 3))
    total_r = targ_bound.float().sum(dim=(1, 2, 3))
    rec_b = (bound_match_r + eps) / (total_r + eps)

    bf1 = (2.0 * prec_b * rec_b) / (prec_b + rec_b + eps)
    return bf1.mean()


@torch.no_grad()
def compute_segmentation_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> Dict[str, float]:
    """
    Compute sample-wise segmentation metrics (Dice, IoU, Precision, Recall, Boundary F1)
    averaged over the batch.
    """
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = (targets >= 0.5).float()

    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    tp = (preds_flat * targets_flat).sum(dim=1)
    fp = (preds_flat * (1.0 - targets_flat)).sum(dim=1)
    fn = ((1.0 - preds_flat) * targets_flat).sum(dim=1)

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    bf1 = compute_boundary_f1(preds, targets)

    return {
        'dice': float(dice.mean().item()),
        'iou': float(iou.mean().item()),
        'precision': float(precision.mean().item()),
        'recall': float(recall.mean().item()),
        'boundary_f1': float(bf1.item())
    }
