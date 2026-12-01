import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from semiSeg.src.losses import BCEDiceLoss
from semiSeg.src.metrics import compute_segmentation_metrics


class Trainer:
    """
    Production-grade, reusable Training Engine for Semi-Supervised & Supervised Skin Lesion Segmentation.
    Features:
    - GPU acceleration with native Automatic Mixed Precision (AMP)
    - Gradient clipping & AdamW optimizer
    - CosineAnnealingLR / Plateau LR scheduling
    - Real-time tracking of Dice, IoU, Precision, Recall, and Boundary F1
    - Early stopping with patience
    - Automated checkpointing (best_model.pth, training_history.json)
    - Automatic curve generation (Loss, Dice, IoU, Boundary F1)
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: Optional[torch.device] = None,
        exp_dir: Union[str, Path] = "semiSeg/checkpoints/default",
        use_amp: bool = False
    ):
        self.device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion or BCEDiceLoss()
        self.optimizer = optimizer or torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scheduler = scheduler
        self.exp_dir = Path(exp_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # GTX 1650 (TU117) lacks native tensor cores; FP32 is robust and fast (4.7 steps/s)
        self.use_amp = use_amp and (self.device.type == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None

        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_dice': [], 'val_dice': [],
            'train_iou': [],  'val_iou': [],
            'val_precision': [], 'val_recall': [],
            'val_boundary_f1': [],
            'learning_rate': [],
            'epoch_time': []
        }

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0
        num_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch[0].to(self.device, non_blocking=True)
            masks = batch[1].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            total_loss += loss.item()

            # Fast running train dice estimate
            with torch.no_grad():
                probs = torch.sigmoid(outputs) > 0.5
                inter = (probs & (masks > 0.5)).float().sum(dim=(1, 2, 3))
                union = probs.float().sum(dim=(1, 2, 3)) + masks.float().sum(dim=(1, 2, 3))
                batch_dice = ((2.0 * inter + 1e-5) / (union + 1e-5)).mean().item()
                total_dice += batch_dice
                total_iou += (inter / (union - inter + 1e-5)).mean().item()

        return {
            'loss': total_loss / num_batches,
            'dice': total_dice / num_batches,
            'iou': total_iou / num_batches
        }

    @torch.no_grad()
    def validate_epoch(self, loader: Optional[DataLoader] = None) -> Dict[str, float]:
        self.model.eval()
        loader = loader or self.val_loader
        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0
        total_prec = 0.0
        total_rec = 0.0
        total_bf1 = 0.0
        num_batches = len(loader)

        for batch in loader:
            images = batch[0].to(self.device, non_blocking=True)
            masks = batch[1].to(self.device, non_blocking=True)

            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

            total_loss += loss.item()
            metrics = compute_segmentation_metrics(outputs, masks)
            total_dice += metrics['dice']
            total_iou += metrics['iou']
            total_prec += metrics['precision']
            total_rec += metrics['recall']
            total_bf1 += metrics['boundary_f1']

        return {
            'loss': total_loss / num_batches,
            'dice': total_dice / num_batches,
            'iou': total_iou / num_batches,
            'precision': total_prec / num_batches,
            'recall': total_rec / num_batches,
            'boundary_f1': total_bf1 / num_batches
        }

    def fit(self, epochs: int = 25, patience: int = 7) -> Dict[str, Any]:
        best_val_dice = -1.0
        best_epoch = 0
        patience_counter = 0

        print(f"Starting training on {self.device.type.upper()} ({epochs} epochs, AMP={self.use_amp})...")
        print(f"Checkpoints directory: {self.exp_dir.resolve()}")
        print("-" * 90)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_metrics = self.train_epoch()
            val_metrics = self.validate_epoch()
            elapsed = time.time() - t0

            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['dice'])
                else:
                    self.scheduler.step()

            # Record history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_dice'].append(train_metrics['dice'])
            self.history['val_dice'].append(val_metrics['dice'])
            self.history['train_iou'].append(train_metrics['iou'])
            self.history['val_iou'].append(val_metrics['iou'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['val_recall'].append(val_metrics['recall'])
            self.history['val_boundary_f1'].append(val_metrics['boundary_f1'])
            self.history['learning_rate'].append(current_lr)
            self.history['epoch_time'].append(elapsed)

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] | "
                f"Train Loss: {train_metrics['loss']:.4f}  Dice: {train_metrics['dice']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f}  Dice: {val_metrics['dice']:.4f}  "
                f"IoU: {val_metrics['iou']:.4f}  BF1: {val_metrics['boundary_f1']:.4f}"
            )

            # Checkpoint best model
            if val_metrics['dice'] > best_val_dice:
                best_val_dice = val_metrics['dice']
                best_epoch = epoch
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_dice': best_val_dice,
                    'metrics': val_metrics
                }, self.exp_dir / "best_model.pth")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch}. Best Val Dice: {best_val_dice:.4f} at Epoch {best_epoch}.")
                    break

        # Save last checkpoint & history
        torch.save(self.model.state_dict(), self.exp_dir / "last_model.pth")
        with open(self.exp_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        self.plot_curves()

        print("-" * 90)
        print(f"Training Complete. Best Val Dice: {best_val_dice:.4f} (Saved to {self.exp_dir / 'best_model.pth'})")
        return {
            'best_val_dice': best_val_dice,
            'best_epoch': best_epoch,
            'history': self.history
        }

    def plot_curves(self):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        epochs = range(1, len(self.history['train_loss']) + 1)

        # Loss Curve
        axes[0].plot(epochs, self.history['train_loss'], label='Train Loss', color='#2980b9', lw=2)
        axes[0].plot(epochs, self.history['val_loss'], label='Val Loss', color='#e74c3c', lw=2)
        axes[0].set_title("BCE + Dice Loss", fontsize=11, fontweight='bold')
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        # Dice & IoU Curves
        axes[1].plot(epochs, self.history['train_dice'], label='Train Dice', color='#27ae60', lw=2, linestyle='--')
        axes[1].plot(epochs, self.history['val_dice'], label='Val Dice', color='#2ecc71', lw=2)
        axes[1].plot(epochs, self.history['val_iou'], label='Val IoU', color='#f39c12', lw=2)
        axes[1].set_title("Segmentation Accuracy (Dice & IoU)", fontsize=11, fontweight='bold')
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Score")
        axes[1].legend()

        # Boundary F1 Curve
        axes[2].plot(epochs, self.history['val_boundary_f1'], label='Val Boundary F1', color='#8e44ad', lw=2)
        axes[2].plot(epochs, self.history['val_precision'], label='Val Precision', color='#34495e', lw=1.5, linestyle=':')
        axes[2].plot(epochs, self.history['val_recall'], label='Val Recall', color='#16a085', lw=1.5, linestyle=':')
        axes[2].set_title("Boundary F1 & Detailed Metrics", fontsize=11, fontweight='bold')
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Score")
        axes[2].legend()

        plt.tight_layout()
        plt.savefig(self.exp_dir / "training_curves.png", dpi=200)
        plt.close()
