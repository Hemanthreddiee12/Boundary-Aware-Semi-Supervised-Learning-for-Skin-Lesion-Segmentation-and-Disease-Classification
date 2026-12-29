from typing import Optional, Dict, Any, Tuple
import time
import copy
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from semiSeg.src.losses import BCEDiceLoss, DiceLoss
from semiSeg.src.metrics import compute_segmentation_metrics


class EMA:
    """
    Exponential Moving Average (EMA) for updating teacher model parameters:
    theta_teacher = alpha * theta_teacher + (1 - alpha) * theta_student
    """
    def __init__(self, model: nn.Module, alpha: float = 0.99):
        self.alpha = alpha
        self.step = 0
        self.model = copy.deepcopy(model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def update(self, student: nn.Module):
        self.step += 1
        current_alpha = min(self.alpha, 1.0 - 1.0 / (self.step + 1))
        with torch.no_grad():
            for t_param, s_param in zip(self.model.parameters(), student.parameters()):
                t_param.data.mul_(current_alpha).add_(s_param.data, alpha=1.0 - current_alpha)
            # Synchronize BatchNorm running buffers
            for t_buf, s_buf in zip(self.model.buffers(), student.buffers()):
                t_buf.data.copy_(s_buf.data)


def get_rampup_weight(epoch: int, rampup_epochs: int, max_weight: float = 1.0, mode: str = 'sigmoid') -> float:
    """
    Calculates unsupervised loss weight multiplier over training epochs.
    """
    if rampup_epochs <= 0 or epoch >= rampup_epochs:
        return max_weight
    progress = max(0.0, float(epoch) / float(rampup_epochs))
    if mode == 'sigmoid':
        # Classic Laine & Aila Gaussian/sigmoid rampup
        return float(max_weight * np.exp(-5.0 * (1.0 - progress) ** 2))
    elif mode == 'linear':
        return float(max_weight * progress)
    return max_weight


class SSLTrainer:
    """
    Unified Semi-Supervised Learning Trainer supporting:
    1. 'pseudolabel' : Standard Pseudo-Labeling with confidence threshold tau (Lee, 2013)
    2. 'meanteacher'  : Mean Teacher EMA consistency regularization (Tarvainen & Valpola, 2017)
    3. 'fixmatch'     : Weak-to-strong consistency alignment with threshold tau (Sohn et al., 2020)
    """
    def __init__(
        self,
        student_model: nn.Module,
        train_labeled_loader: DataLoader,
        train_unlabeled_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: torch.device = torch.device('cuda'),
        exp_dir: Path = Path('semiSeg/checkpoints/ssl_run'),
        ssl_method: str = 'fixmatch',
        ssl_weight: float = 1.0,
        confidence_threshold: float = 0.90,
        rampup_epochs: int = 10,
        ema_alpha: float = 0.99,
        criterion_sup: Optional[nn.Module] = None
    ):
        self.student = student_model.to(device)
        self.labeled_loader = train_labeled_loader
        self.unlabeled_loader = train_unlabeled_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.exp_dir = Path(exp_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        self.ssl_method = ssl_method.lower()
        if self.ssl_method not in ['pseudolabel', 'meanteacher', 'fixmatch']:
            raise ValueError(f"Unknown ssl_method: {self.ssl_method}. Choose from 'pseudolabel', 'meanteacher', 'fixmatch'")

        self.ssl_weight = ssl_weight
        self.threshold = confidence_threshold
        self.rampup_epochs = rampup_epochs
        self.ema_alpha = ema_alpha

        self.criterion_sup = criterion_sup or BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
        self.dice_loss_fn = DiceLoss()

        # Mean Teacher EMA model initialization
        if self.ssl_method == 'meanteacher':
            self.teacher = EMA(self.student, alpha=self.ema_alpha)
        else:
            self.teacher = None

        self.history = {
            'train_loss_sup': [],
            'train_loss_unsup': [],
            'train_total_loss': [],
            'pseudo_label_fraction': [],
            'val_loss': [],
            'val_dice': [],
            'val_iou': [],
            'val_precision': [],
            'val_recall': [],
            'val_boundary_f1': [],
            'learning_rate': [],
            'epoch_time': []
        }

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.student.train()
        current_weight = get_rampup_weight(epoch, self.rampup_epochs, max_weight=self.ssl_weight)

        total_loss_sup = 0.0
        total_loss_unsup = 0.0
        total_loss_sum = 0.0
        total_mask_ratio = 0.0

        unlabeled_iter = iter(self.unlabeled_loader)
        num_batches = len(self.labeled_loader)

        for batch_idx, labeled_batch in enumerate(self.labeled_loader):
            # 1. Fetch Labeled Batch
            sup_imgs = labeled_batch[0].to(self.device, non_blocking=True)
            sup_masks = labeled_batch[1].to(self.device, non_blocking=True)

            # 2. Fetch Unlabeled Batch (Cycle if necessary)
            try:
                unlabeled_batch = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(self.unlabeled_loader)
                unlabeled_batch = next(unlabeled_iter)

            # UnlabeledDataset returns (weak_img, strong_img, img_id)
            unsup_weak = unlabeled_batch[0].to(self.device, non_blocking=True)
            unsup_strong = unlabeled_batch[1].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            # 3. Supervised Loss
            sup_preds = self.student(sup_imgs)
            loss_sup = self.criterion_sup(sup_preds, sup_masks)

            # 4. Unsupervised SSL Loss Computation
            loss_unsup = torch.tensor(0.0, device=self.device)
            mask_ratio = 0.0

            if self.ssl_method == 'pseudolabel':
                # Standard Pseudo-Labeling on weak images
                unsup_preds = self.student(unsup_weak)
                probs = torch.sigmoid(unsup_preds)
                pseudo_masks = (probs > 0.5).float()
                
                # Confidence Mask: Pixels where model is highly confident (foreground or background)
                conf_mask = ((probs >= self.threshold) | (probs <= (1.0 - self.threshold))).float()
                mask_ratio = conf_mask.mean().item()

                if conf_mask.sum() > 0:
                    bce_unsupervised = F.binary_cross_entropy_with_logits(
                        unsup_preds, pseudo_masks, reduction='none'
                    )
                    loss_unsup = (bce_unsupervised * conf_mask).sum() / (conf_mask.sum() + 1e-5)

            elif self.ssl_method == 'meanteacher':
                # Student predictions on strong images
                student_preds = self.student(unsup_strong)
                student_probs = torch.sigmoid(student_preds)

                # Teacher predictions on weak images (EMA, no grad)
                with torch.no_grad():
                    teacher_preds = self.teacher.model(unsup_weak)
                    teacher_probs = torch.sigmoid(teacher_preds)

                # Consistency Loss: MSE between student and teacher probabilities
                loss_unsup = F.mse_loss(student_probs, teacher_probs)
                mask_ratio = 1.0  # Dense pixel consistency across entire image

            elif self.ssl_method == 'fixmatch':
                # Weak predictions generate pseudo-labels (no grad)
                with torch.no_grad():
                    weak_preds = self.student(unsup_weak)
                    weak_probs = torch.sigmoid(weak_preds)
                    pseudo_masks = (weak_probs > 0.5).float()
                    conf_mask = ((weak_probs >= self.threshold) | (weak_probs <= (1.0 - self.threshold))).float()
                    mask_ratio = conf_mask.mean().item()

                # Strong predictions are supervised by weak pseudo-labels
                strong_preds = self.student(unsup_strong)

                if conf_mask.sum() > 0:
                    bce_unsup = F.binary_cross_entropy_with_logits(
                        strong_preds, pseudo_masks, reduction='none'
                    )
                    loss_bce_unsup = (bce_unsup * conf_mask).sum() / (conf_mask.sum() + 1e-5)

                    # FIX (audit): Previously called DiceLoss(from_logits=True) on strong_probs * conf_mask,
                    # triggering a double-sigmoid bug. Now computes weighted soft Dice directly on probabilities.
                    strong_probs = torch.sigmoid(strong_preds)
                    inter = (conf_mask * strong_probs * pseudo_masks).sum(dim=(1, 2, 3))
                    denom = (conf_mask * strong_probs).sum(dim=(1, 2, 3)) + (conf_mask * pseudo_masks).sum(dim=(1, 2, 3))
                    loss_dice_unsup = 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()
                    loss_unsup = 0.5 * loss_bce_unsup + 0.5 * loss_dice_unsup

            # 5. Combined Loss and Optimization
            total_batch_loss = loss_sup + current_weight * loss_unsup
            total_batch_loss.backward()

            nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=5.0)
            self.optimizer.step()

            # 6. Update EMA Teacher (for Mean Teacher)
            if self.ssl_method == 'meanteacher':
                self.teacher.update(self.student)

            total_loss_sup += loss_sup.item()
            total_loss_unsup += loss_unsup.item() if isinstance(loss_unsup, torch.Tensor) else loss_unsup
            total_loss_sum += total_batch_loss.item()
            total_mask_ratio += mask_ratio

        if self.scheduler:
            self.scheduler.step()

        return {
            'loss_sup': total_loss_sup / num_batches,
            'loss_unsup': total_loss_unsup / num_batches,
            'total_loss': total_loss_sum / num_batches,
            'mask_ratio': total_mask_ratio / num_batches,
            'ssl_weight': current_weight
        }

    @torch.no_grad()
    def validate_epoch(self) -> Dict[str, float]:
        # For Mean Teacher, evaluate on Teacher model; otherwise evaluate on Student
        eval_model = self.teacher.model if self.ssl_method == 'meanteacher' else self.student
        eval_model.eval()

        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0
        total_prec = 0.0
        total_rec = 0.0
        total_bf1 = 0.0
        total_samples = 0

        for batch in self.val_loader:
            images = batch[0].to(self.device, non_blocking=True)
            masks = batch[1].to(self.device, non_blocking=True)
            bs = images.size(0)

            outputs = eval_model(images)
            loss = self.criterion_sup(outputs, masks)

            total_loss += loss.item() * bs
            metrics = compute_segmentation_metrics(outputs, masks)
            total_dice += metrics['dice'] * bs
            total_iou += metrics['iou'] * bs
            total_prec += metrics['precision'] * bs
            total_rec += metrics['recall'] * bs
            total_bf1 += metrics['boundary_f1'] * bs
            total_samples += bs

        denom = max(total_samples, 1)
        return {
            'loss': total_loss / denom,
            'dice': total_dice / denom,
            'iou': total_iou / denom,
            'precision': total_prec / denom,
            'recall': total_rec / denom,
            'boundary_f1': total_bf1 / denom
        }

    def fit(self, epochs: int = 50, patience: int = 15) -> Dict[str, Any]:
        best_val_dice = -1.0
        best_epoch = 0
        patience_counter = 0

        print(f"Starting SSL Training: [{self.ssl_method.upper()}] on {self.device} ({epochs} epochs, Patience={patience})...")
        print(f"Checkpoints path: {self.exp_dir.resolve()}")
        print("-" * 105)

        for epoch in range(1, epochs + 1):
            t_start = time.time()
            train_m = self.train_epoch(epoch)
            val_m = self.validate_epoch()
            epoch_time = time.time() - t_start

            # Record history
            self.history['train_loss_sup'].append(train_m['loss_sup'])
            self.history['train_loss_unsup'].append(train_m['loss_unsup'])
            self.history['train_total_loss'].append(train_m['total_loss'])
            self.history['pseudo_label_fraction'].append(train_m['mask_ratio'])
            self.history['val_loss'].append(val_m['loss'])
            self.history['val_dice'].append(val_m['dice'])
            self.history['val_iou'].append(val_m['iou'])
            self.history['val_precision'].append(val_m['precision'])
            self.history['val_recall'].append(val_m['recall'])
            self.history['val_boundary_f1'].append(val_m['boundary_f1'])
            curr_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rate'].append(curr_lr)
            self.history['epoch_time'].append(epoch_time)

            is_best = val_m['dice'] > best_val_dice
            if is_best:
                best_val_dice = val_m['dice']
                best_epoch = epoch
                patience_counter = 0
                self._save_checkpoint(epoch, val_m, is_best=True)
            else:
                patience_counter += 1

            self._save_checkpoint(epoch, val_m, is_best=False)

            mark = "(*)" if is_best else "   "
            print(
                f"Ep {epoch:02d}/{epochs:02d} | "
                f"L_sup: {train_m['loss_sup']:.4f} | "
                f"L_unsup: {train_m['loss_unsup']:.4f} (w={train_m['ssl_weight']:.2f}) | "
                f"Conf: {train_m['mask_ratio']*100:.1f}% | "
                f"Val Dice: {val_m['dice']:.4f} {mark} | "
                f"IoU: {val_m['iou']:.4f} | "
                f"BF1: {val_m['boundary_f1']:.4f} | "
                f"{epoch_time:.1f}s"
            )

            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch} (No improvement for {patience} epochs).")
                break

        print("-" * 105)
        print(f"Best Validation Dice: {best_val_dice:.4f} at Epoch {best_epoch}")
        self._save_history()
        self._plot_curves()

        return {
            'best_epoch': best_epoch,
            'best_val_dice': best_val_dice,
            'epochs_run': len(self.history['val_dice'])
        }

    def _save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        save_model = self.teacher.model if self.ssl_method == 'meanteacher' else self.student
        state = {
            'epoch': epoch,
            'model_state_dict': save_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'ssl_method': self.ssl_method,
            'ssl_weight': self.ssl_weight,
            'confidence_threshold': self.threshold
        }
        torch.save(state, self.exp_dir / 'last_model.pth')
        if is_best:
            torch.save(state, self.exp_dir / 'best_model.pth')

    def _save_history(self):
        with open(self.exp_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)

    def _plot_curves(self):
        epochs_range = range(1, len(self.history['val_dice']) + 1)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss curves
        axes[0].plot(epochs_range, self.history['train_loss_sup'], label='Train Sup Loss', color='#e74c3c')
        axes[0].plot(epochs_range, self.history['train_loss_unsup'], label='Train Unsup Loss', color='#e67e22', linestyle='--')
        axes[0].plot(epochs_range, self.history['val_loss'], label='Val Loss', color='#2980b9')
        axes[0].set_title(f"Loss Curves ({self.ssl_method.upper()})", fontweight='bold')
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Segmentation Dice and IoU
        axes[1].plot(epochs_range, self.history['val_dice'], label='Val Dice', color='#27ae60', lw=2.0)
        axes[1].plot(epochs_range, self.history['val_iou'], label='Val IoU', color='#16a085', lw=2.0)
        axes[1].plot(epochs_range, self.history['val_boundary_f1'], label='Val Boundary F1', color='#8e44ad', lw=2.0)
        axes[1].set_title("Validation Segmentation Metrics", fontweight='bold')
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Score")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Confident Pseudo-Label Mask Ratio
        axes[2].plot(epochs_range, [r * 100 for r in self.history['pseudo_label_fraction']], label='Confident Mask %', color='#34495e', lw=2.0)
        axes[2].set_title("Pseudo-Label Confidence Filter %", fontweight='bold')
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("% Pixels Kept (tau)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.exp_dir / 'training_curves.png', dpi=300)
        plt.close()
