"""
Modern Semi-Supervised Medical Segmentation Baselines (Adapted to 2D Dermoscopy)
and Imbalance-Aware Classification Losses for Phase 2 Controlled Comparisons.

Methods implemented:
1. UA-MT (Yu et al., MICCAI 2019, adapted to 2D binary lesion segmentation):
   - EMA teacher performs T=8 stochastic forward passes with Dropout enabled + Gaussian noise.
   - Predictive binary Shannon entropy u(x) estimates epistemic uncertainty.
   - Consistency MSE loss is masked by u(x) < H_thresh(t), ramping from 0.75*ln(2) to ln(2).
   - Deviation documented: 2D U-Net with added dropout2d(0.2) at bottleneck/encoder (no 3D V-Net).

2. UPC (Lu et al., BSPC 2023, doi:10.1016/j.bspc.2022.104203, adapted to 2D binary segmentation):
   - EMA teacher & student produce probability maps on weak/strong views.
   - Pixel-wise symmetric KL variance (rectification weight exp(-var)) replaces hard thresholding.
   - Deviation documented: 2D binary sigmoid formulation rather than 3D multi-class LA/Pancreas.

3. MultiClassFocalLoss & compute_class_weights for HAM10000 imbalanced diagnostic head.
"""

from typing import Dict, Optional, Tuple
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from semiSeg.src.losses import BCEDiceLoss
from semiSeg.src.metrics import compute_segmentation_metrics
from semiSeg.src.ssl import EMA, get_rampup_weight


def compute_class_weights(class_counts: np.ndarray, mode: str = "effective_num", beta: float = 0.999) -> torch.Tensor:
    """Compute normalized class weights for imbalanced 7-class HAM10000 classification."""
    counts = np.asarray(class_counts, dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "inverse_freq":
        w = counts.sum() / (len(counts) * counts)
    elif mode == "sqrt_inverse":
        w = np.sqrt(counts.sum() / (len(counts) * counts))
    elif mode == "effective_num":
        eff = 1.0 - np.power(beta, counts)
        w = (1.0 - beta) / np.maximum(eff, 1e-8)
    else:
        raise ValueError(f"Unknown class weight mode: {mode}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class alpha weights and label smoothing."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.alpha,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


class UAMTTrainer:
    """
    2D Adaptation of Uncertainty-Aware Mean Teacher (Yu et al., MICCAI 2019).
    Uses T stochastic MC-Dropout forward passes on the EMA teacher (noise-perturbed input)
    to mask high-entropy consistency pixels via an exponential ramp-up threshold.
    """

    def __init__(
        self,
        model: nn.Module,
        train_labeled_loader: DataLoader,
        train_unlabeled_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: torch.device = torch.device("cpu"),
        exp_dir: Path = Path("checkpoints_v2/uamt"),
        ssl_weight: float = 1.0,
        rampup_epochs: int = 10,
        ema_alpha: float = 0.99,
        mc_passes: int = 8,
        noise_std: float = 0.1,
        use_amp: bool = False,
    ):
        self.model = model.to(device)
        self.teacher = EMA(self.model, alpha=ema_alpha)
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
        self.mc_passes = mc_passes
        self.noise_std = noise_std
        self.use_amp = use_amp and (device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        self.criterion_sup = BCEDiceLoss().to(device)
        self.history: Dict[str, list] = {
            "train_loss_sup": [], "train_loss_unsup": [], "train_loss_total": [],
            "val_dice": [], "val_iou": [], "val_boundary_f1": [], "lr": [], "kept_ratio": [],
        }

    def _enable_mc_dropout(self, net: nn.Module):
        net.eval()
        for m in net.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    def _mc_teacher_probs(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns mean teacher probability (B,1,H,W) and binary entropy in nats (B,1,H,W)."""
        self._enable_mc_dropout(self.teacher.model)
        preds = []
        with torch.no_grad():
            for _ in range(self.mc_passes):
                noise = torch.clamp(torch.randn_like(x) * self.noise_std, -0.2, 0.2)
                logits = self.teacher.model(x + noise)
                if isinstance(logits, tuple):
                    logits = logits[0]
                preds.append(torch.sigmoid(logits))
        mean_p = torch.stack(preds, dim=0).mean(dim=0)
        p_c = torch.clamp(mean_p, 1e-6, 1.0 - 1e-6)
        ent = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))
        return mean_p, ent

    def train_epoch(self, epoch: int, total_epochs: int) -> Dict[str, float]:
        self.model.train()
        lam_u = get_rampup_weight(epoch, self.rampup_epochs, max_weight=self.ssl_weight)
        # Threshold ramps from 0.75*ln(2) to ln(2) following Yu et al. (2019)
        h_thresh = float((0.75 + 0.25 * get_rampup_weight(epoch, max(total_epochs, 1), 1.0)) * np.log(2.0))

        unlab_iter = iter(self.unlabeled_loader)
        sup_sum = unsup_sum = tot_sum = kept_sum = 0.0
        n_steps = 0

        for lab_batch in self.labeled_loader:
            x_l, y_l = lab_batch[0].to(self.device), lab_batch[1].to(self.device)
            try:
                unlab_batch = next(unlab_iter)
            except StopIteration:
                unlab_iter = iter(self.unlabeled_loader)
                unlab_batch = next(unlab_iter)
            x_w, x_s = unlab_batch[0].to(self.device), unlab_batch[1].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                s_l = self.model(x_l)
                if isinstance(s_l, tuple):
                    s_l = s_l[0]
                loss_sup = self.criterion_sup(s_l, y_l)

                mean_p, ent = self._mc_teacher_probs(x_w)
                mask = (ent < h_thresh).float()

                s_u = self.model(x_s)
                if isinstance(s_u, tuple):
                    s_u = s_u[0]
                p_u = torch.sigmoid(s_u)
                mse_map = (p_u - mean_p) ** 2
                loss_unsup = (mse_map * mask).sum() / (mask.sum() + 1e-6)
                loss_total = loss_sup + lam_u * loss_unsup

            if self.scaler is not None:
                self.scaler.scale(loss_total).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()

            self.teacher.update(self.model)
            sup_sum += float(loss_sup.item())
            unsup_sum += float(loss_unsup.item())
            tot_sum += float(loss_total.item())
            kept_sum += float(mask.mean().item())
            n_steps += 1

        if self.scheduler is not None:
            self.scheduler.step()
        return {
            "train_loss_sup": sup_sum / max(n_steps, 1),
            "train_loss_unsup": unsup_sum / max(n_steps, 1),
            "train_loss_total": tot_sum / max(n_steps, 1),
            "kept_ratio": kept_sum / max(n_steps, 1),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    @torch.no_grad()
    def validate(self, use_teacher: bool = True) -> Dict[str, float]:
        net = self.teacher.model if use_teacher else self.model
        net.eval()
        dice_s = iou_s = bf1_s = 0.0
        total_n = 0
        for batch in self.val_loader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            logits = net(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.sigmoid(logits)
            bsz = x.size(0)
            m = compute_segmentation_metrics(probs, y)
            dice_s += m["dice"] * bsz
            iou_s += m["iou"] * bsz
            bf1_s += m["boundary_f1"] * bsz
            total_n += bsz
        return {
            "val_dice": dice_s / max(total_n, 1),
            "val_iou": iou_s / max(total_n, 1),
            "val_boundary_f1": bf1_s / max(total_n, 1),
        }


class UPCTrainer:
    """
    2D Adaptation of Uncertainty-aware Pseudo-label and Consistency (Lu et al., BSPC 2023,
    doi:10.1016/j.bspc.2022.104203).

    Uses pixel-wise binary KL divergence between student and EMA teacher predictions as
    continuous rectification variance: w_kl = exp(-KL(p_s || p_t)), applied jointly with
    KL uncertainty regularization (no hard threshold drop).
    """

    def __init__(
        self,
        model: nn.Module,
        train_labeled_loader: DataLoader,
        train_unlabeled_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: torch.device = torch.device("cpu"),
        exp_dir: Path = Path("checkpoints_v2/upc"),
        ssl_weight: float = 1.0,
        rampup_epochs: int = 10,
        ema_alpha: float = 0.99,
        use_amp: bool = False,
    ):
        self.model = model.to(device)
        self.teacher = EMA(self.model, alpha=ema_alpha)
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
        self.use_amp = use_amp and (device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        self.criterion_sup = BCEDiceLoss().to(device)
        self.history: Dict[str, list] = {
            "train_loss_sup": [], "train_loss_unsup": [], "train_loss_total": [],
            "val_dice": [], "val_iou": [], "val_boundary_f1": [], "lr": [], "mean_rect_w": [],
        }

    @staticmethod
    def _binary_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Pixel-wise Bernoulli KL(p || q) >= 0."""
        p = torch.clamp(p, eps, 1.0 - eps)
        q = torch.clamp(q, eps, 1.0 - eps)
        return p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))

    def train_epoch(self, epoch: int, total_epochs: int) -> Dict[str, float]:
        self.model.train()
        lam_u = get_rampup_weight(epoch, self.rampup_epochs, max_weight=self.ssl_weight)
        unlab_iter = iter(self.unlabeled_loader)
        sup_sum = unsup_sum = tot_sum = w_sum = 0.0
        n_steps = 0

        for lab_batch in self.labeled_loader:
            x_l, y_l = lab_batch[0].to(self.device), lab_batch[1].to(self.device)
            try:
                unlab_batch = next(unlab_iter)
            except StopIteration:
                unlab_iter = iter(self.unlabeled_loader)
                unlab_batch = next(unlab_iter)
            x_w, x_s = unlab_batch[0].to(self.device), unlab_batch[1].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                s_l = self.model(x_l)
                if isinstance(s_l, tuple):
                    s_l = s_l[0]
                loss_sup = self.criterion_sup(s_l, y_l)

                with torch.no_grad():
                    t_logits = self.teacher.model(x_w)
                    if isinstance(t_logits, tuple):
                        t_logits = t_logits[0]
                    p_t = torch.sigmoid(t_logits)
                    pseudo = (p_t > 0.5).float()

                s_u = self.model(x_s)
                if isinstance(s_u, tuple):
                    s_u = s_u[0]
                p_s = torch.sigmoid(s_u)

                # KL variance rectification (Lu et al., 2023)
                kl_var = self._binary_kl(p_s, p_t)
                exp_neg_var = torch.exp(-kl_var.detach())
                bce_map = F.binary_cross_entropy_with_logits(s_u, pseudo, reduction="none")
                loss_rect = (bce_map * exp_neg_var).mean() + kl_var.mean()
                # Soft consistency term between student and teacher probabilities
                loss_cons = ((p_s - p_t) ** 2 * exp_neg_var).mean()
                loss_unsup = loss_rect + loss_cons
                loss_total = loss_sup + lam_u * loss_unsup

            if self.scaler is not None:
                self.scaler.scale(loss_total).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()

            self.teacher.update(self.model)
            sup_sum += float(loss_sup.item())
            unsup_sum += float(loss_unsup.item())
            tot_sum += float(loss_total.item())
            w_sum += float(exp_neg_var.mean().item())
            n_steps += 1

        if self.scheduler is not None:
            self.scheduler.step()
        return {
            "train_loss_sup": sup_sum / max(n_steps, 1),
            "train_loss_unsup": unsup_sum / max(n_steps, 1),
            "train_loss_total": tot_sum / max(n_steps, 1),
            "mean_rect_w": w_sum / max(n_steps, 1),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    @torch.no_grad()
    def validate(self, use_teacher: bool = True) -> Dict[str, float]:
        net = self.teacher.model if use_teacher else self.model
        net.eval()
        dice_s = iou_s = bf1_s = 0.0
        total_n = 0
        for batch in self.val_loader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            logits = net(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.sigmoid(logits)
            bsz = x.size(0)
            m = compute_segmentation_metrics(probs, y)
            dice_s += m["dice"] * bsz
            iou_s += m["iou"] * bsz
            bf1_s += m["boundary_f1"] * bsz
            total_n += bsz
        return {
            "val_dice": dice_s / max(total_n, 1),
            "val_iou": iou_s / max(total_n, 1),
            "val_boundary_f1": bf1_s / max(total_n, 1),
        }
