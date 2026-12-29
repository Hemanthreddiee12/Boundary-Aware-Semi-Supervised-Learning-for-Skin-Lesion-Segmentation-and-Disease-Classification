"""
Proposed Multi-Task Boundary-Aware Semi-Supervised Learning Trainer (MT-BA-SSL).

Addresses Edge Conservatism and Boundary Blindness through:
1. Multi-Task Joint Shared Encoder (Lesion Segmentation + 7-Class Disease Classification)
2. Morphological Boundary Contour Guidance (Sobel Boundary Dice Consistency)
3. Entropy-Adaptive Dynamic Confidence Modulation (Smooth Gradient Guidance)
"""

from typing import Optional, Dict, Any, Tuple
import time
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.proposed_losses import (
    BoundaryDiceLoss,
    MultiTaskLoss,
    compute_confidence_weight,
)
from semiSeg.src.losses import DiceLoss, WeightedSoftDiceLoss
from semiSeg.src.metrics import compute_segmentation_metrics
from semiSeg.src.ssl import EMA, get_rampup_weight


class ProposedSSLTrainer:
    """
    Corrected Trainer for Multi-Task Boundary-Aware Semi-Supervised Learning (MT-BA-SSL v2).

    Key audit fixes over v1:
    1. Eliminates double-sigmoid bug in unsupervised Dice loss (uses WeightedSoftDiceLoss
       directly on probabilities) and supervised MultiTaskLoss (DiceLoss(from_logits=False)).
    2. Adds optional true EMA teacher network (use_ema=True by default; set False for legacy mode).
    3. Uses sample-weighted validation averaging across all validation instances.
    4. Supports configurable confidence weighting modes, boundary operators, separate boundary
       ramp-up horizon, supervised warm-up epochs, and explicit semi-supervised vs supervised-only
       classification head toggle.
    """
    def __init__(
        self,
        model: MultiTaskUNet,
        train_labeled_loader: DataLoader,
        train_unlabeled_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: torch.device = torch.device('cuda'),
        exp_dir: Path = Path('semiSeg/checkpoints/proposed_run'),
        ssl_weight: float = 1.0,
        rampup_epochs: int = 10,
        boundary_rampup_epochs: Optional[int] = None,
        warmup_epochs: int = 0,
        boundary_weight: float = 0.3,
        cls_weight: float = 0.2,
        cls_semi_supervised: bool = True,
        entropy_gamma: float = 1.5,
        entropy_min_weight: float = 0.20,
        cls_threshold: float = 0.70,
        use_entropy_weight: bool = True,
        weighting_mode: Optional[str] = None,
        boundary_operator: str = 'sobel',
        boundary_norm_mode: str = 'legacy_eps',
        boundary_padding_mode: str = 'zero',
        boundary_dice_mode: str = 'linear',
        use_ema: bool = True,
        ema_alpha: float = 0.99,
        threshold: float = 0.90,
        use_amp: bool = False,
        boundary_target_mode: str = 'soft',
    ):
        self.model = model.to(device)
        self.labeled_loader = train_labeled_loader
        self.unlabeled_loader = train_unlabeled_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.exp_dir = Path(exp_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        self.ssl_weight = ssl_weight
        self.rampup_epochs = rampup_epochs
        self.boundary_rampup_epochs = rampup_epochs if boundary_rampup_epochs is None else boundary_rampup_epochs
        self.warmup_epochs = warmup_epochs
        self.boundary_weight = boundary_weight
        self.cls_weight = cls_weight
        self.cls_semi_supervised = cls_semi_supervised
        self.entropy_gamma = entropy_gamma
        self.entropy_min_weight = entropy_min_weight
        self.cls_threshold = cls_threshold
        self.use_entropy_weight = use_entropy_weight
        self.weighting_mode = weighting_mode or ('entropy_exp' if use_entropy_weight else 'hard_tau')
        self.boundary_operator = boundary_operator
        self.boundary_norm_mode = boundary_norm_mode
        self.boundary_padding_mode = boundary_padding_mode
        self.boundary_dice_mode = boundary_dice_mode
        self.boundary_target_mode = boundary_target_mode
        self.use_ema = use_ema
        self.ema_alpha = ema_alpha
        self.threshold = threshold
        self.use_amp = use_amp and (device.type == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None

        self.teacher = EMA(self.model, alpha=self.ema_alpha) if self.use_ema else None

        # Loss functions (corrected single-sigmoid implementations + explicit Sobel settings)
        self.criterion_sup = MultiTaskLoss(
            bce_weight=0.5,
            dice_weight=0.5,
            boundary_weight=self.boundary_weight,
            cls_weight=self.cls_weight,
            boundary_operator=self.boundary_operator,
            boundary_norm_mode=self.boundary_norm_mode,
            boundary_padding_mode=self.boundary_padding_mode,
            boundary_dice_mode=self.boundary_dice_mode,
        ).to(device)
        self.boundary_fn = BoundaryDiceLoss(
            operator=self.boundary_operator,
            norm_mode=self.boundary_norm_mode,
            padding_mode=self.boundary_padding_mode,
            dice_mode=self.boundary_dice_mode,
        ).to(device)
        self.weighted_dice_fn = WeightedSoftDiceLoss().to(device)

        self.history = {
            'train_loss_sup': [],
            'train_loss_unsup': [],
            'train_loss_unsup_seg': [],
            'train_loss_unsup_bound': [],
            'train_loss_unsup_cls': [],
            'train_total_loss': [],
            'entropy_weight_mean': [],
            'val_loss': [],
            'val_dice': [],
            'val_iou': [],
            'val_precision': [],
            'val_recall': [],
            'val_boundary_f1': [],
            'val_cls_acc': [],
            'learning_rate': [],
            'epoch_times': []
        }

        self.best_val_dice = -1.0
        self.best_epoch = -1

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        start_time = time.time()

        if epoch <= self.warmup_epochs:
            current_weight = 0.0
            current_bnd_weight = 0.0
        else:
            eff_ep = epoch - self.warmup_epochs
            current_weight = get_rampup_weight(eff_ep, self.rampup_epochs, max_weight=self.ssl_weight)
            current_bnd_weight = get_rampup_weight(eff_ep, self.boundary_rampup_epochs, max_weight=self.boundary_weight)

        loss_sup_sum = 0.0
        loss_unsup_sum = 0.0
        loss_unsup_seg_sum = 0.0
        loss_unsup_bound_sum = 0.0
        loss_unsup_cls_sum = 0.0
        total_loss_sum = 0.0
        weight_mean_sum = 0.0

        unlabeled_iter = iter(self.unlabeled_loader)
        num_batches = len(self.labeled_loader)
        teacher_net = self.teacher.model if self.use_ema else self.model

        for batch_idx, labeled_batch in enumerate(self.labeled_loader):
            sup_imgs = labeled_batch[0].to(self.device, non_blocking=True)
            sup_masks = labeled_batch[1].to(self.device, non_blocking=True)
            sup_labels = labeled_batch[2].to(self.device, non_blocking=True)

            try:
                unlabeled_batch = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(self.unlabeled_loader)
                unlabeled_batch = next(unlabeled_iter)

            unsup_weak = unlabeled_batch[0].to(self.device, non_blocking=True)
            unsup_strong = unlabeled_batch[1].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            # 3. Supervised Multi-Task Forward Pass
            sup_seg_logits, sup_cls_logits = self.model(sup_imgs, return_cls=True)
            loss_sup, _ = self.criterion_sup(
                sup_seg_logits, sup_masks, sup_cls_logits, sup_labels
            )

            if current_weight > 0.0 or current_bnd_weight > 0.0:
                # 4. Unlabeled Weak Forward Pass (Teacher, No Grad)
                with torch.no_grad():
                    weak_seg_logits, weak_cls_logits = teacher_net(unsup_weak, return_cls=True)
                    weak_probs = torch.sigmoid(weak_seg_logits)
                    pseudo_masks = (weak_probs > 0.5).float()

                    confidence_weights = compute_confidence_weight(
                        weak_probs,
                        mode=self.weighting_mode,
                        gamma=self.entropy_gamma,
                        min_weight=self.entropy_min_weight,
                        threshold=self.threshold,
                    )

                    if self.cls_semi_supervised and self.cls_weight > 0:
                        weak_cls_probs = F.softmax(weak_cls_logits, dim=-1)
                        max_prob, pseudo_cls = weak_cls_probs.max(dim=-1)
                        cls_conf_mask = (max_prob >= self.cls_threshold).float()
                    else:
                        pseudo_cls = None
                        cls_conf_mask = torch.zeros(unsup_weak.size(0), device=self.device)

                # 5. Unlabeled Strong Forward Pass (Student, With Gradients)
                strong_seg_logits, strong_cls_logits = self.model(unsup_strong, return_cls=True)
                strong_probs = torch.sigmoid(strong_seg_logits)

                # 6a. Weighted Segmentation Consistency (no double-sigmoid!)
                bce_unsup = F.binary_cross_entropy_with_logits(
                    strong_seg_logits, pseudo_masks, reduction='none'
                )
                loss_bce_unsup = (bce_unsup * confidence_weights).sum() / (confidence_weights.sum() + 1e-5)
                loss_dice_unsup = self.weighted_dice_fn(strong_probs, pseudo_masks, confidence_weights)
                loss_unsup_seg = 0.5 * loss_bce_unsup + 0.5 * loss_dice_unsup

                # 6b. Morphological / Sobel Boundary Consistency Loss
                if current_bnd_weight > 0:
                    bnd_target = pseudo_masks if self.boundary_target_mode == 'hard' else weak_probs
                    loss_unsup_bound = self.boundary_fn(strong_probs, bnd_target)
                else:
                    loss_unsup_bound = torch.tensor(0.0, device=self.device)

                # 6c. Optional Semi-Supervised Diagnostic Classification Consistency
                if self.cls_semi_supervised and self.cls_weight > 0 and cls_conf_mask.sum() > 0:
                    loss_ce_cls = F.cross_entropy(strong_cls_logits, pseudo_cls, reduction='none')
                    loss_unsup_cls = (loss_ce_cls * cls_conf_mask).sum() / (cls_conf_mask.sum() + 1e-5)
                else:
                    loss_unsup_cls = torch.tensor(0.0, device=self.device)

                loss_unsup = (
                    current_weight * loss_unsup_seg
                    + current_bnd_weight * loss_unsup_bound
                    + current_weight * self.cls_weight * loss_unsup_cls
                )
                w_mean = confidence_weights.mean().item()
            else:
                loss_unsup_seg = torch.tensor(0.0, device=self.device)
                loss_unsup_bound = torch.tensor(0.0, device=self.device)
                loss_unsup_cls = torch.tensor(0.0, device=self.device)
                loss_unsup = torch.tensor(0.0, device=self.device)
                w_mean = 0.0

            total_loss = loss_sup + loss_unsup
            total_loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            if self.use_ema and self.teacher is not None:
                self.teacher.update(self.model)

            loss_sup_sum += loss_sup.item()
            loss_unsup_sum += loss_unsup.item()
            loss_unsup_seg_sum += loss_unsup_seg.item()
            loss_unsup_bound_sum += loss_unsup_bound.item()
            loss_unsup_cls_sum += loss_unsup_cls.item()
            total_loss_sum += total_loss.item()
            weight_mean_sum += w_mean

        epoch_time = time.time() - start_time
        return {
            'train_loss_sup': loss_sup_sum / num_batches,
            'train_loss_unsup': loss_unsup_sum / num_batches,
            'train_loss_unsup_seg': loss_unsup_seg_sum / num_batches,
            'train_loss_unsup_bound': loss_unsup_bound_sum / num_batches,
            'train_loss_unsup_cls': loss_unsup_cls_sum / num_batches,
            'train_total_loss': total_loss_sum / num_batches,
            'entropy_weight_mean': weight_mean_sum / num_batches,
            'epoch_time': epoch_time
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        eval_model = self.teacher.model if self.use_ema and self.teacher is not None else self.model
        eval_model.eval()
        val_loss_sum = 0.0
        val_cls_correct = 0
        val_cls_total = 0

        total_dice = 0.0
        total_iou = 0.0
        total_prec = 0.0
        total_rec = 0.0
        total_bf1 = 0.0
        total_samples = 0

        for batch in self.val_loader:
            imgs = batch[0].to(self.device, non_blocking=True)
            masks = batch[1].to(self.device, non_blocking=True)
            labels = batch[2].to(self.device, non_blocking=True)
            bs = imgs.size(0)

            seg_logits, cls_logits = eval_model(imgs, return_cls=True)
            loss, _ = self.criterion_sup(seg_logits, masks, cls_logits, labels)
            val_loss_sum += loss.item() * bs

            seg_metrics = compute_segmentation_metrics(seg_logits, masks, threshold=0.5)
            total_dice += seg_metrics['dice'] * bs
            total_iou += seg_metrics['iou'] * bs
            total_prec += seg_metrics['precision'] * bs
            total_rec += seg_metrics['recall'] * bs
            total_bf1 += seg_metrics['boundary_f1'] * bs
            total_samples += bs

            cls_preds = cls_logits.argmax(dim=-1)
            val_cls_correct += (cls_preds == labels).sum().item()
            val_cls_total += labels.size(0)

        denom = max(total_samples, 1)
        return {
            'val_loss': val_loss_sum / denom,
            'val_dice': total_dice / denom,
            'val_iou': total_iou / denom,
            'val_precision': total_prec / denom,
            'val_recall': total_rec / denom,
            'val_boundary_f1': total_bf1 / denom,
            'val_cls_acc': (val_cls_correct / val_cls_total) if val_cls_total > 0 else 0.0
        }

    def fit(self, num_epochs: int = 50) -> Dict[str, list]:
        print(f"\n==========================================================================================")
        print(f"STARTING PROPOSED MULTI-TASK BOUNDARY-AWARE SSL TRAINING ({num_epochs} Epochs)")
        print(f"Device: {self.device} | SSL Weight: {self.ssl_weight} | Boundary Weight: {self.boundary_weight}")
        print(f"Checkpoints: {self.exp_dir}")
        print(f"==========================================================================================\n")

        for epoch in range(1, num_epochs + 1):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()

            curr_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler:
                self.scheduler.step()

            # Record history
            self.history['train_loss_sup'].append(train_metrics['train_loss_sup'])
            self.history['train_loss_unsup'].append(train_metrics['train_loss_unsup'])
            self.history['train_loss_unsup_seg'].append(train_metrics['train_loss_unsup_seg'])
            self.history['train_loss_unsup_bound'].append(train_metrics['train_loss_unsup_bound'])
            self.history['train_loss_unsup_cls'].append(train_metrics['train_loss_unsup_cls'])
            self.history['train_total_loss'].append(train_metrics['train_total_loss'])
            self.history['entropy_weight_mean'].append(train_metrics['entropy_weight_mean'])
            self.history['val_loss'].append(val_metrics['val_loss'])
            self.history['val_dice'].append(val_metrics['val_dice'])
            self.history['val_iou'].append(val_metrics['val_iou'])
            self.history['val_precision'].append(val_metrics['val_precision'])
            self.history['val_recall'].append(val_metrics['val_recall'])
            self.history['val_boundary_f1'].append(val_metrics['val_boundary_f1'])
            self.history['val_cls_acc'].append(val_metrics['val_cls_acc'])
            self.history['learning_rate'].append(curr_lr)
            self.history['epoch_times'].append(train_metrics['epoch_time'])

            # Log progress
            is_best = val_metrics['val_dice'] > self.best_val_dice
            best_mark = " [BEST]" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} [{train_metrics['epoch_time']:.1f}s] | "
                f"SupLoss: {train_metrics['train_loss_sup']:.4f}  UnsupLoss: {train_metrics['train_loss_unsup']:.4f} | "
                f"Val Dice: {val_metrics['val_dice']:.4f}  IoU: {val_metrics['val_iou']:.4f}  "
                f"Prec: {val_metrics['val_precision']:.4f}  Rec: {val_metrics['val_recall']:.4f}  "
                f"BF1: {val_metrics['val_boundary_f1']:.4f}  ClsAcc: {val_metrics['val_cls_acc']*100:.1f}%{best_mark}",
                flush=True
            )

            # Checkpoint saving
            if is_best:
                self.best_val_dice = val_metrics['val_dice']
                self.best_epoch = epoch
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_dice': self.best_val_dice,
                    'val_metrics': val_metrics
                }, self.exp_dir / 'best_model.pth')

            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_val_dice': self.best_val_dice,
                'val_metrics': val_metrics
            }, self.exp_dir / 'last_model.pth')

        # Save History JSON
        with open(self.exp_dir / 'training_history.json', 'w') as f:
            json.dump({
                'best_epoch': self.best_epoch,
                'best_val_dice': self.best_val_dice,
                'history': self.history
            }, f, indent=2)

        self._plot_curves()
        print(f"\nTraining Complete! Best Val Dice: {self.best_val_dice:.4f} at Epoch {self.best_epoch}")
        return self.history

    def _plot_curves(self):
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Losses
        ax = axes[0, 0]
        ax.plot(self.history['train_total_loss'], label='Train Total Loss', color='#1e3a8a', lw=2)
        ax.plot(self.history['train_loss_sup'], label='Supervised Loss', color='#0284c7', lw=1.5, ls='--')
        ax.plot(self.history['train_loss_unsup'], label='Unsupervised Loss', color='#d97706', lw=1.5, ls=':')
        ax.plot(self.history['val_loss'], label='Val Loss', color='#dc2626', lw=2)
        ax.set_title('Training & Validation Loss Trajectories', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()

        # 2. Segmentation Metrics (Dice, IoU, Boundary F1)
        ax = axes[0, 1]
        ax.plot(self.history['val_dice'], label='Val Dice', color='#16a34a', lw=2)
        ax.plot(self.history['val_iou'], label='Val IoU', color='#0284c7', lw=1.8)
        ax.plot(self.history['val_boundary_f1'], label='Val Boundary F1', color='#9333ea', lw=1.8)
        ax.axhline(self.best_val_dice, color='#16a34a', ls='--', alpha=0.5, label=f'Best Dice: {self.best_val_dice:.4f}')
        ax.set_title('Validation Segmentation Metrics (Boundary F1 & Overlap)', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.legend()

        # 3. Precision vs Recall (Observing Edge Conservatism Reversal)
        ax = axes[1, 0]
        ax.plot(self.history['val_precision'], label='Precision', color='#0284c7', lw=2)
        ax.plot(self.history['val_recall'], label='Recall', color='#ea580c', lw=2)
        ax.set_title('Precision vs Recall Dynamic Balancing', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.legend()

        # 4. Multi-Task Classification Accuracy & Entropy Weights
        ax = axes[1, 1]
        ax.plot([acc * 100 for acc in self.history['val_cls_acc']], label='Val Disease Cls Acc (%)', color='#2563eb', lw=2)
        ax.plot([w * 100 for w in self.history['entropy_weight_mean']], label='Mean Entropy Weight (%)', color='#d97706', lw=1.5, ls='--')
        ax.set_title('Multi-Task Diagnostic Classification & Confidence', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Percentage (%)')
        ax.legend()

        plt.tight_layout()
        plt.savefig(self.exp_dir / 'training_curves.png', dpi=300)
        plt.close()
