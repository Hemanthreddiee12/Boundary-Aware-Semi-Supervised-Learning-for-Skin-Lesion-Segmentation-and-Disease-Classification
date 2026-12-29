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


def compute_detailed_segmentation_metrics_np(pred_bin, target_bin, eps: float = 1e-6) -> Dict[str, float]:
    """
    Exact per-image binary segmentation metrics on numpy arrays (H, W):
    Dice, IoU, Precision, Recall, Specificity, Relative Area Error,
    Signed Boundary Displacement (+ outward / over-seg, - inward / under-seg),
    HD95 (pixels), ASSD (pixels), and Boundary F1 at tolerances {1, 2, 3, 5} px.
    """
    import numpy as np
    from scipy.ndimage import distance_transform_edt, binary_erosion

    pred = (np.asarray(pred_bin) >= 0.5).astype(bool)
    gt = (np.asarray(target_bin) >= 0.5).astype(bool)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    # Empty-mask conventions: if both empty, perfect overlap
    if pred.sum() == 0 and gt.sum() == 0:
        return {
            'dice': 1.0, 'iou': 1.0, 'precision': 1.0, 'recall': 1.0, 'specificity': 1.0,
            'area_ratio': 1.0, 'relative_area_error': 0.0, 'signed_boundary_displacement_px': 0.0,
            'hd95_px': 0.0, 'assd_px': 0.0,
            'bf1_1px': 1.0, 'bf1_2px': 1.0, 'bf1_3px': 1.0, 'bf1_5px': 1.0,
        }

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)

    gt_area = float(gt.sum())
    pred_area = float(pred.sum())
    area_ratio = pred_area / gt_area if gt_area > 0 else float('nan')
    rel_area_err = (pred_area - gt_area) / gt_area if gt_area > 0 else float('nan')

    st = np.ones((3, 3), dtype=bool)
    pb = pred ^ binary_erosion(pred, structure=st, border_value=0)
    gb = gt ^ binary_erosion(gt, structure=st, border_value=0)

    if pb.sum() > 0 and gb.sum() > 0:
        dt_gt = distance_transform_edt(~gb)
        dt_pr = distance_transform_edt(~pb)
        d_p2g = dt_gt[pb]
        d_g2p = dt_pr[gb]
        all_d = np.concatenate([d_p2g, d_g2p])
        hd95 = float(np.percentile(all_d, 95))
        assd = float(all_d.mean())
        sign_map = np.where(gt, -1.0, 1.0)
        signed_disp = float((dt_gt * sign_map)[pb].mean())
        bf1_tols = {}
        for tol in (1, 2, 3, 5):
            pr_hit = float((d_p2g <= tol).mean())
            gt_hit = float((d_g2p <= tol).mean())
            bf1_tols[f'bf1_{tol}px'] = (2.0 * pr_hit * gt_hit) / (pr_hit + gt_hit + eps)
    else:
        hd95 = float('nan')
        assd = float('nan')
        signed_disp = float('nan')
        bf1_tols = {f'bf1_{t}px': 0.0 for t in (1, 2, 3, 5)}

    return {
        'dice': float(dice),
        'iou': float(iou),
        'precision': float(precision),
        'recall': float(recall),
        'specificity': float(specificity),
        'area_ratio': float(area_ratio),
        'relative_area_error': float(rel_area_err),
        'signed_boundary_displacement_px': signed_disp,
        'hd95_px': hd95,
        'assd_px': assd,
        **bf1_tols,
    }
