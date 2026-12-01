"""
Phase 6 Proposed Method Training Script:
Executes the Multi-Task Boundary-Aware Entropy-Adaptive Semi-Supervised Learning (MT-BA-SSL)
benchmark on HAM10000.

Usage:
    python semiSeg/src/train_proposed.py --split 10 --epochs 50
    python semiSeg/src/train_proposed.py --split 20 --epochs 50
    python semiSeg/src/train_proposed.py --split 30 --epochs 50
"""

import sys
import os
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path('c:/Users/kandi/Downloads/FDM')
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from semiSeg.src.dataset import MultiTaskDataset, UnlabeledDataset
from semiSeg.src.transforms import WeakTransform, EvalTransform, SSLWeakStrongTransform
from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.proposed_ssl import ProposedSSLTrainer


def train_proposed(
    split: int = 10,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    ssl_weight: float = 1.0,
    boundary_weight: float = 0.3,
    cls_weight: float = 0.2,
    entropy_gamma: float = 1.5,
    rampup_epochs: int = 10
):
    SEED = 42
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 90)
    print(f"PHASE 6: PROPOSED METHOD TRAINING (MT-BA-SSL) - {split}% LABELED SPLIT")
    print("=" * 90)
    print(f"Compute Device   : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Precision Mode   : FP32 Native (Stable on Turing TU117)")
    print(f"Epochs           : {epochs}")
    print(f"Batch Size       : {batch_size}")
    print(f"Learning Rate    : {lr}")
    print(f"SSL Weight       : {ssl_weight} (Rampup: {rampup_epochs} epochs)")
    print(f"Boundary Weight  : {boundary_weight}")
    print(f"Cls Head Weight  : {cls_weight}")
    print(f"Entropy Gamma    : {entropy_gamma}")

    data_dir = ROOT_DIR / 'semiSeg/data'
    checkpoints_dir = ROOT_DIR / 'semiSeg/checkpoints'
    exp_dir = checkpoints_dir / f'proposed_{split}pct_mt_ba_ssl'

    # Load Split CSVs
    labeled_csv = data_dir / 'ssl_splits' / f'labeled_{split}.csv'
    unlabeled_pct = 100 - split
    unlabeled_csv = data_dir / 'ssl_splits' / f'unlabeled_{unlabeled_pct}.csv'
    val_csv = data_dir / 'validation.csv'

    labeled_df = pd.read_csv(labeled_csv)
    unlabeled_df = pd.read_csv(unlabeled_csv)
    val_df = pd.read_csv(val_csv)

    print(f"\nDataset Statistics:")
    print(f"  Labeled Samples  : {len(labeled_df):,}")
    print(f"  Unlabeled Samples: {len(unlabeled_df):,}")
    print(f"  Validation Samples: {len(val_df):,}")

    img_size = (192, 192)
    print(f"\nBuilding RAM-cached Datasets (Pre-resized {img_size})...")
    train_ds = MultiTaskDataset(labeled_df, transform=WeakTransform(img_size), base_size=img_size)
    unlabeled_ds = UnlabeledDataset(unlabeled_df, ssl_transform=SSLWeakStrongTransform(img_size), base_size=img_size)
    val_ds = MultiTaskDataset(val_df, transform=EvalTransform(img_size), base_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    unlabeled_loader = DataLoader(unlabeled_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)

    print(f"  Labeled Batches  : {len(train_loader)}")
    print(f"  Unlabeled Batches: {len(unlabeled_loader)}")
    print(f"  Validation Batches: {len(val_loader)}")

    # Initialize MultiTaskUNet Model
    model = MultiTaskUNet(in_channels=3, out_channels=1, num_classes=7).to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\nModel Initialized: MultiTaskUNet ({num_params:.2f}M parameters)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    trainer = ProposedSSLTrainer(
        model=model,
        train_labeled_loader=train_loader,
        train_unlabeled_loader=unlabeled_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        exp_dir=exp_dir,
        ssl_weight=ssl_weight,
        rampup_epochs=rampup_epochs,
        boundary_weight=boundary_weight,
        cls_weight=cls_weight,
        entropy_gamma=entropy_gamma
    )

    t_start = time.time()
    history = trainer.fit(num_epochs=epochs)
    t_total = time.time() - t_start

    print(f"\nTraining session for {split}% split concluded in {t_total / 60:.2f} minutes.")
    print(f"Best Val Dice: {trainer.best_val_dice:.4f} at Epoch {trainer.best_epoch}")
    return history, trainer.best_val_dice, trainer.best_epoch


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Phase 6 Proposed SSL Training")
    parser.add_argument('--split', type=int, default=10, choices=[10, 20, 30], help="Labeled split percentage")
    parser.add_argument('--epochs', type=int, default=50, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=16, help="Batch size")
    args = parser.parse_args()

    train_proposed(split=args.split, epochs=args.epochs, batch_size=args.batch_size)
