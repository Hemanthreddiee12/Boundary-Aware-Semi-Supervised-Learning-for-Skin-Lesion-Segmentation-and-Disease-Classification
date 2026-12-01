"""
Phase 7 Ablation Study Training Script:
Executes the ablation configurations for the Proposed MT-BA-SSL method on HAM10000.

Ablations:
1. no_multitask: Ablates the diagnostic classification head (cls_weight=0.0)
2. no_boundary: Ablates the Sobel Boundary Dice Loss (boundary_weight=0.0)
3. static_tau: Ablates Entropy-Adaptive confidence, uses static tau=0.90 thresholding (use_entropy_weight=False)

Usage:
    python semiSeg/src/train_ablations.py --ablation no_multitask --epochs 25
    python semiSeg/src/train_ablations.py --ablation no_boundary --epochs 25
    python semiSeg/src/train_ablations.py --ablation static_tau --epochs 25
"""

import sys
import os
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path('c:/Users/kandi\Downloads/FDM')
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


ABLATION_CONFIGS = {
    'no_multitask': {
        'desc': 'Ablation 1: w/o Multi-Task Classification (cls_weight=0.0)',
        'cls_weight': 0.0,
        'boundary_weight': 0.3,
        'use_entropy_weight': True,
        'threshold': 0.90,
        'dir_name': 'ablation_10pct_no_multitask'
    },
    'no_boundary': {
        'desc': 'Ablation 2: w/o Boundary-Aware Loss (boundary_weight=0.0)',
        'cls_weight': 0.2,
        'boundary_weight': 0.0,
        'use_entropy_weight': True,
        'threshold': 0.90,
        'dir_name': 'ablation_10pct_no_boundary'
    },
    'static_tau': {
        'desc': 'Ablation 3: w/ Static Thresholding tau=0.90 (use_entropy_weight=False)',
        'cls_weight': 0.2,
        'boundary_weight': 0.3,
        'use_entropy_weight': False,
        'threshold': 0.90,
        'dir_name': 'ablation_10pct_static_tau'
    },
    'full_proposed': {
        'desc': 'Full Proposed MT-BA-SSL (cls_weight=0.2, boundary_weight=0.3, entropy_weight=True)',
        'cls_weight': 0.2,
        'boundary_weight': 0.3,
        'use_entropy_weight': True,
        'threshold': 0.90,
        'dir_name': 'proposed_10pct_mt_ba_ssl'
    }
}


def run_ablation_training(
    ablation_key: str,
    split: int = 10,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    ssl_weight: float = 1.0,
    entropy_gamma: float = 1.5,
    rampup_epochs: int = 10
):
    if ablation_key not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation: {ablation_key}. Choose from {list(ABLATION_CONFIGS.keys())}")

    cfg = ABLATION_CONFIGS[ablation_key]

    SEED = 42
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 90)
    print(f"PHASE 7 ABLATION STUDY: {cfg['desc']}")
    print("=" * 90)
    print(f"Ablation Name    : {ablation_key}")
    print(f"Compute Device   : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Epochs           : {epochs}")
    print(f"Boundary Weight  : {cfg['boundary_weight']}")
    print(f"Cls Head Weight  : {cfg['cls_weight']}")
    print(f"Entropy Weighting: {cfg['use_entropy_weight']} (tau={cfg['threshold']})")
    print(f"SSL Weight       : {ssl_weight} (Rampup: {rampup_epochs} epochs)")

    data_dir = ROOT_DIR / 'semiSeg/data'
    checkpoints_dir = ROOT_DIR / 'semiSeg/checkpoints'
    exp_dir = checkpoints_dir / cfg['dir_name']

    # Load Split CSVs
    labeled_csv = data_dir / 'ssl_splits' / f'labeled_{split}.csv'
    unlabeled_pct = 100 - split
    unlabeled_csv = data_dir / 'ssl_splits' / f'unlabeled_{unlabeled_pct}.csv'
    val_csv = data_dir / 'validation.csv'

    labeled_df = pd.read_csv(labeled_csv)
    unlabeled_df = pd.read_csv(unlabeled_csv)
    val_df = pd.read_csv(val_csv)

    img_size = (192, 192)
    print(f"\nInitializing Datasets ({img_size})...")
    train_ds = MultiTaskDataset(labeled_df, transform=WeakTransform(img_size), base_size=img_size)
    unlabeled_ds = UnlabeledDataset(unlabeled_df, ssl_transform=SSLWeakStrongTransform(img_size), base_size=img_size)
    val_ds = MultiTaskDataset(val_df, transform=EvalTransform(img_size), base_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    unlabeled_loader = DataLoader(unlabeled_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)

    # MultiTaskUNet Model
    model = MultiTaskUNet(in_channels=3, out_channels=1, num_classes=7).to(device)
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
        boundary_weight=cfg['boundary_weight'],
        cls_weight=cfg['cls_weight'],
        entropy_gamma=entropy_gamma,
        use_entropy_weight=cfg['use_entropy_weight'],
        threshold=cfg['threshold']
    )

    t_start = time.time()
    history = trainer.fit(num_epochs=epochs)
    t_total = time.time() - t_start

    print(f"\nAblation [{ablation_key}] concluded in {t_total / 60:.2f} minutes.")
    print(f"Best Val Dice: {trainer.best_val_dice:.4f} at Epoch {trainer.best_epoch}")
    return history, trainer.best_val_dice, trainer.best_epoch


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Phase 7 Ablation Studies")
    parser.add_argument('--ablation', type=str, required=True, choices=list(ABLATION_CONFIGS.keys()),
                        help="Ablation configuration to execute")
    parser.add_argument('--split', type=int, default=10, choices=[10, 20, 30], help="Labeled split percentage")
    parser.add_argument('--epochs', type=int, default=25, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=16, help="Batch size")
    args = parser.parse_args()

    run_ablation_training(
        ablation_key=args.ablation,
        split=args.split,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
