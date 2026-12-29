"""
Phase 8: Final Independent Test Set Evaluation & Clinical Failure Analysis.

Unseals semiSeg/data/test.csv (1,503 samples) for the final, uncorrupted benchmark.
Evaluates:
1. Proposed MT-BA-SSL (MultiTaskUNet)
2. Supervised UNet 10% (Floor)
3. Supervised UNet 100% (Ceiling)
4. Supervised AttentionUNet 10%
5. Supervised DeepLabV3+ 10%
6. Supervised FPN 10%
7. FixMatch-Seg 10%
8. Mean Teacher 10%
9. Pseudo-Labeling 10%

Computes:
- Pixel-level segmentation metrics (Dice, IoU, Precision, Recall, Boundary F1)
- 7-Class Disease Classification metrics for MT-BA-SSL (Accuracy, Macro ROC-AUC, Per-Class AUC, Sensitivity, Specificity)
- Confusion Matrix
- Clinical Failure Cases (Melanoma boundary leakage, small lesion misses, hair occlusions)
- Saves publication-grade figures to semiSeg/results/eda/
"""

import sys
import os
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from semiSeg.src.dataset import MultiTaskDataset
from semiSeg.src.transforms import EvalTransform, denormalize_image
from semiSeg.src.models import UNet, AttentionUNet, DeepLabV3Plus, FPN
from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.proposed_losses import SobelBoundaryExtractor
from semiSeg.src.metrics import compute_segmentation_metrics


CLASS_NAMES = ['AKIEC', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'VASC']
CLASS_FULL_NAMES = {
    'AKIEC': 'Actinic Keratosis (Pre-cancerous)',
    'BCC': 'Basal Cell Carcinoma (Malignant)',
    'BKL': 'Benign Keratosis',
    'DF': 'Dermatofibroma (Benign)',
    'MEL': 'Melanoma (Malignant)',
    'NV': 'Melanocytic Nevus (Benign)',
    'VASC': 'Vascular Lesion (Benign)'
}


def load_model_checkpoint(model_type: str, ckpt_path: Path, device: torch.device):
    if model_type == 'multitask_unet':
        model = MultiTaskUNet(in_channels=3, out_channels=1, num_classes=7)
    elif model_type == 'unet':
        model = UNet(in_channels=3, out_channels=1, num_classes=7, features=[16, 32, 64, 128])
    elif model_type == 'attention_unet':
        model = AttentionUNet(in_channels=3, out_channels=1, num_classes=7, features=[16, 32, 64, 128])
    elif model_type == 'deeplabv3plus':
        model = DeepLabV3Plus(in_channels=3, out_channels=1, num_classes=7, features=[16, 32, 64, 128])
    elif model_type == 'fpn':
        model = FPN(in_channels=3, out_channels=1, num_classes=7, features=[16, 32, 64, 128])
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_model_on_test(model, loader, device, is_multitask: bool = False):
    total_dice = 0.0
    total_iou = 0.0
    total_prec = 0.0
    total_rec = 0.0
    total_bf1 = 0.0

    all_cls_logits = []
    all_cls_targets = []
    sample_eval_records = []

    sobel = SobelBoundaryExtractor().to(device)
    num_batches = len(loader)

    for batch_idx, batch in enumerate(loader):
        imgs = batch[0].to(device, non_blocking=True)
        masks = batch[1].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)

        if is_multitask:
            seg_logits, cls_logits = model(imgs, return_cls=True)
            all_cls_logits.append(cls_logits.cpu())
            all_cls_targets.append(labels.cpu())
        else:
            out = model(imgs)
            seg_logits = out[0] if isinstance(out, tuple) else out

        # Compute batch metrics on raw logits
        batch_metrics = compute_segmentation_metrics(seg_logits, masks, threshold=0.5)
        total_dice += batch_metrics['dice']
        total_iou += batch_metrics['iou']
        total_prec += batch_metrics['precision']
        total_rec += batch_metrics['recall']
        total_bf1 += batch_metrics['boundary_f1']

        # Per-sample metrics for failure case extraction
        probs = torch.sigmoid(seg_logits)
        for i in range(imgs.size(0)):
            p_i = probs[i:i+1]
            m_i = masks[i:i+1]
            m_metrics = compute_segmentation_metrics(seg_logits[i:i+1], m_i, threshold=0.5)
            sample_eval_records.append({
                'dice': m_metrics['dice'],
                'iou': m_metrics['iou'],
                'boundary_f1': m_metrics['boundary_f1'],
                'label': labels[i].item(),
                'pred_cls': cls_logits[i].argmax().item() if is_multitask else None
            })

    results = {
        'test_dice': total_dice / num_batches,
        'test_iou': total_iou / num_batches,
        'test_precision': total_prec / num_batches,
        'test_recall': total_rec / num_batches,
        'test_boundary_f1': total_bf1 / num_batches,
        'sample_records': sample_eval_records
    }

    if is_multitask and len(all_cls_logits) > 0:
        cat_logits = torch.cat(all_cls_logits, dim=0)
        cat_targets = torch.cat(all_cls_targets, dim=0)
        probs_cls = F.softmax(cat_logits, dim=-1).numpy()
        preds_cls = cat_logits.argmax(dim=-1).numpy()
        targets_cls = cat_targets.numpy()

        acc = (preds_cls == targets_cls).mean()
        try:
            macro_auc = roc_auc_score(targets_cls, probs_cls, multi_class='ovr', average='macro')
        except Exception:
            macro_auc = 0.0

        per_class_auc = {}
        for c_idx, c_name in enumerate(CLASS_NAMES):
            binary_target = (targets_cls == c_idx).astype(int)
            if binary_target.sum() > 0 and (1 - binary_target).sum() > 0:
                try:
                    c_auc = roc_auc_score(binary_target, probs_cls[:, c_idx])
                    per_class_auc[c_name] = float(c_auc)
                except Exception:
                    per_class_auc[c_name] = 0.5
            else:
                per_class_auc[c_name] = 0.5

        results['cls_accuracy'] = float(acc)
        results['macro_roc_auc'] = float(macro_auc)
        results['per_class_roc_auc'] = per_class_auc
        results['cls_preds'] = preds_cls
        results['cls_probs'] = probs_cls
        results['cls_targets'] = targets_cls

    return results


def run_phase8_test_evaluation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 90)
    print("PHASE 8: FINAL INDEPENDENT TEST SET EVALUATION & CLINICAL FAILURE ANALYSIS")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 90)

    data_dir = ROOT_DIR / 'semiSeg/data'
    checkpoints_dir = ROOT_DIR / 'semiSeg/checkpoints'
    results_dir = ROOT_DIR / 'semiSeg/results'
    eda_dir = results_dir / 'eda'
    eda_dir.mkdir(parents=True, exist_ok=True)

    test_csv = data_dir / 'test.csv'
    test_df = pd.read_csv(test_csv)
    print(f"\nUnsealed Quarantined Test Set: {len(test_df):,} dermoscopy samples")
    print("Test Set Class Distribution:")
    for c_name in CLASS_NAMES:
        c_count = (test_df['class'] == c_name).sum()
        print(f"  {c_name:<6} ({CLASS_FULL_NAMES[c_name]:<36}): {c_count:>4} samples ({c_count/len(test_df)*100:.1f}%)")

    img_size = (192, 192)
    print(f"\nBuilding RAM-Cached Test Dataset ({img_size})...")
    test_ds = MultiTaskDataset(test_df, transform=EvalTransform(img_size), base_size=img_size)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, pin_memory=True)

    # Models Registry to Evaluate on Test Set
    EVAL_MODELS = [
        ('Supervised Floor (UNet 10%)', 'unet', checkpoints_dir / 'baseline_10pct_unet_100ep/best_model.pth', False),
        ('Supervised AttentionUNet 10%', 'attention_unet', checkpoints_dir / 'baseline_10pct_attentionunet_100ep/best_model.pth', False),
        ('Supervised DeepLabV3+ 10%', 'deeplabv3plus', checkpoints_dir / 'baseline_10pct_deeplabv3plus_100ep/best_model.pth', False),
        ('Supervised FPN 10%', 'fpn', checkpoints_dir / 'baseline_10pct_fpn_100ep/best_model.pth', False),
        ('Pseudo-Labeling 10%', 'unet', checkpoints_dir / 'ssl_10pct_pseudolabel_unet/best_model.pth', False),
        ('Mean Teacher 10%', 'unet', checkpoints_dir / 'ssl_10pct_meanteacher_unet/best_model.pth', False),
        ('FixMatch-Seg 10%', 'unet', checkpoints_dir / 'ssl_10pct_fixmatch_unet/best_model.pth', False),
        ('Full Proposed (MT-BA-SSL)', 'multitask_unet', checkpoints_dir / 'proposed_10pct_mt_ba_ssl/best_model.pth', True),
        ('Supervised Ceiling (UNet 100%)', 'unet', checkpoints_dir / 'supervised_100pct_unet_100ep/best_model.pth', False),
    ]

    benchmark_rows = []
    multitask_details = None
    multitask_samples = None

    print("\n" + "=" * 90)
    print("BENCHMARKING ALL MODELS ON THE INDEPENDENT TEST SET (1,503 SAMPLES)")
    print("=" * 90)

    for name, m_type, ckpt, is_mt in EVAL_MODELS:
        if not ckpt.exists():
            print(f"Skipping {name}: Checkpoint not found at {ckpt}")
            continue

        print(f"\nEvaluating: {name} ...", end=" ", flush=True)
        t0 = time.time()
        model = load_model_checkpoint(m_type, ckpt, device)
        res = evaluate_model_on_test(model, test_loader, device, is_multitask=is_mt)
        elapsed = time.time() - t0

        print(f"Done in {elapsed:.1f}s | Dice: {res['test_dice']:.4f} | IoU: {res['test_iou']:.4f} | BF1: {res['test_boundary_f1']:.4f}")

        row = {
            'Model': name,
            'Model Architecture': m_type,
            'Test Dice': res['test_dice'],
            'Test IoU': res['test_iou'],
            'Test Precision': res['test_precision'],
            'Test Recall': res['test_recall'],
            'Test Boundary F1': res['test_boundary_f1'],
            'Diagnostic Cls Acc': f"{res['cls_accuracy']*100:.2f}%" if is_mt else "N/A",
            'Macro ROC-AUC': f"{res['macro_roc_auc']:.4f}" if is_mt else "N/A"
        }
        benchmark_rows.append(row)

        if is_mt:
            multitask_details = res
            multitask_samples = res['sample_records']

        # Free GPU memory
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save Benchmark CSV
    benchmark_df = pd.DataFrame(benchmark_rows)
    sup_floor_bf1 = benchmark_df.loc[benchmark_df['Model'] == 'Supervised Floor (UNet 10%)', 'Test Boundary F1'].values[0]
    benchmark_df['Delta BF1 vs Sup Floor'] = benchmark_df['Test Boundary F1'].apply(lambda x: f"{(x - sup_floor_bf1)*100:+.2f}%")

    csv_path = results_dir / 'phase8_test_set_benchmark.csv'
    benchmark_df.to_csv(csv_path, index=False)
    print(f"\nSaved Test Benchmark Matrix to: {csv_path}")

    # =========================================================================
    # MULTI-TASK DETAILED CLASSIFICATION ANALYSIS
    # =========================================================================
    if multitask_details is not None:
        targets = multitask_details['cls_targets']
        preds = multitask_details['cls_preds']
        probs = multitask_details['cls_probs']

        # Confusion Matrix
        cm = confusion_matrix(targets, preds)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        # Per-class sensitivity / specificity
        per_class_metrics = {}
        for idx, c_name in enumerate(CLASS_NAMES):
            tp = cm[idx, idx]
            fn = cm[idx, :].sum() - tp
            fp = cm[:, idx].sum() - tp
            tn = cm.sum() - (tp + fn + fp)
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            per_class_metrics[c_name] = {
                'Full Name': CLASS_FULL_NAMES[c_name],
                'ROC-AUC': multitask_details['per_class_roc_auc'].get(c_name, 0.5),
                'Sensitivity (Recall)': float(sens),
                'Specificity': float(spec),
                'Support': int(cm[idx, :].sum())
            }

        multitask_json = {
            'overall_accuracy': multitask_details['cls_accuracy'],
            'macro_roc_auc': multitask_details['macro_roc_auc'],
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': cm.tolist()
        }
        with open(results_dir / 'phase8_test_multitask_disease_metrics.json', 'w') as f:
            json.dump(multitask_json, f, indent=2)

        # -------------------------------------------------------------
        # Figure 1: Multi-Class ROC Curves
        # -------------------------------------------------------------
        plt.figure(figsize=(9, 7))
        colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33', '#a65628']
        for idx, c_name in enumerate(CLASS_NAMES):
            binary_tgt = (targets == idx).astype(int)
            fpr, tpr, _ = roc_curve(binary_tgt, probs[:, idx])
            auc_val = multitask_details['per_class_roc_auc'].get(c_name, 0.5)
            plt.plot(fpr, tpr, color=colors[idx], lw=2,
                     label=f"{c_name} ({CLASS_FULL_NAMES[c_name].split()[0]}): AUC = {auc_val:.3f}")

        plt.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.7, label='Random Chance (AUC = 0.500)')
        plt.title(f"Test Set Multi-Class ROC Curves (Macro AUC = {multitask_details['macro_roc_auc']:.3f})", fontsize=13, fontweight='bold')
        plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='bold')
        plt.ylabel('True Positive Rate (Sensitivity)', fontsize=11, fontweight='bold')
        plt.legend(loc='lower right', frameon=True, fontsize=9.5)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        roc_path = eda_dir / 'phase8_test_roc_curves.png'
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved ROC curves figure to: {roc_path}")

        # -------------------------------------------------------------
        # Figure 2: Normalized Confusion Matrix
        # -------------------------------------------------------------
        plt.figure(figsize=(8.5, 7.5))
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    cbar_kws={'label': 'Normalized Proportion'})
        plt.title(f"Test Set Diagnostic Confusion Matrix (Acc = {multitask_details['cls_accuracy']*100:.1f}%)", fontsize=13, fontweight='bold')
        plt.xlabel('Predicted Diagnosis', fontsize=11, fontweight='bold')
        plt.ylabel('True Ground-Truth Diagnosis', fontsize=11, fontweight='bold')
        plt.tight_layout()
        cm_path = eda_dir / 'phase8_test_confusion_matrix.png'
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved Confusion Matrix figure to: {cm_path}")

    # -------------------------------------------------------------
    # Figure 3: Segmentation Test Benchmark Comparison Bar Chart
    # -------------------------------------------------------------
    plt.figure(figsize=(14, 6))
    x = np.arange(len(benchmark_df))
    width = 0.35

    plt.bar(x - width/2, benchmark_df['Test Dice'], width, label='Test Dice Score', color='#2b5c8f', edgecolor='black', linewidth=1.1)
    plt.bar(x + width/2, benchmark_df['Test Boundary F1'], width, label='Test Boundary F1', color='#2a9d8f', edgecolor='black', linewidth=1.1)

    plt.xticks(x, [m.replace(' Baseline', '').replace(' Floor', '').replace(' Ceiling', '') for m in benchmark_df['Model']], rotation=30, ha='right', fontsize=9.5, fontweight='bold')
    plt.ylabel('Metric Score', fontsize=11, fontweight='bold')
    plt.title('Independent Test Set Performance Benchmark (1,503 Samples)', fontsize=13, fontweight='bold')
    plt.ylim(0.70, 0.98)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    bench_plot = eda_dir / 'phase8_test_segmentation_comparison.png'
    plt.savefig(bench_plot, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved Test Segmentation Comparison figure to: {bench_plot}")

    # =========================================================================
    # CLINICAL FAILURE CASES ANALYSIS
    # =========================================================================
    if multitask_samples is not None:
        for idx, rec in enumerate(multitask_samples):
            rec['image_id'] = test_df.iloc[idx]['image_id']
            rec['image_path'] = test_df.iloc[idx]['image_path']
            rec['mask_path'] = test_df.iloc[idx]['mask_path']
            rec['true_class'] = test_df.iloc[idx]['class']
            rec['mask_area'] = float(test_df.iloc[idx]['mask_area'])
            rec['mask_ratio'] = float(test_df.iloc[idx]['mask_ratio'])

        sorted_by_bf1 = sorted(multitask_samples, key=lambda s: s['boundary_f1'])
        worst_5_cases = sorted_by_bf1[:5]
        best_5_cases = sorted_by_bf1[-5:]

        # Find critical melanoma misclassifications (FIX: MEL is index 4, NOT 0 which is AKIEC)
        mel_idx = CLASS_NAMES.index('MEL')
        mel_misses = [s for s in multitask_samples if s['true_class'] == 'MEL' and s['pred_cls'] != mel_idx]

        failure_report = {
            'total_test_samples': len(multitask_samples),
            'melanoma_total': int((test_df['class'] == 'MEL').sum()),
            'melanoma_classification_misses': len(mel_misses),
            'worst_5_boundary_cases': [
                {
                    'image_id': c['image_id'],
                    'true_class': c['true_class'],
                    'pred_class': CLASS_NAMES[c['pred_cls']],
                    'boundary_f1': float(c['boundary_f1']),
                    'dice': float(c['dice']),
                    'mask_ratio': float(c['mask_ratio'])
                } for c in worst_5_cases
            ]
        }
        with open(results_dir / 'phase8_clinical_failure_cases.json', 'w') as f:
            json.dump(failure_report, f, indent=2)
        print(f"Saved Clinical Failure Cases summary to: {results_dir / 'phase8_clinical_failure_cases.json'}")

        # -------------------------------------------------------------
        # Figure 4: Visual Failure Cases
        # -------------------------------------------------------------
        best_ckpt = checkpoints_dir / 'proposed_10pct_mt_ba_ssl/best_model.pth'
        model = load_model_checkpoint('multitask_unet', best_ckpt, device)
        sobel = SobelBoundaryExtractor().to(device)

        fig, axes = plt.subplots(len(worst_5_cases), 4, figsize=(16, 3.6 * len(worst_5_cases)))
        with torch.no_grad():
            for r, case in enumerate(worst_5_cases):
                # Load and evaluate this sample
                row_match = test_df[test_df['image_id'] == case['image_id']].iloc[0]
                sample_ds = MultiTaskDataset(pd.DataFrame([row_match]), transform=EvalTransform(img_size), base_size=img_size)
                sample_tensor = sample_ds[0]
                img_t = sample_tensor[0].unsqueeze(0).to(device)
                mask_t = sample_tensor[1].unsqueeze(0).to(device)

                seg_logits, cls_logits = model(img_t, return_cls=True)
                pred_probs = torch.sigmoid(seg_logits)
                pred_mask = (pred_probs > 0.5).float()
                gt_edge = sobel(mask_t).detach().cpu().squeeze().numpy()
                pred_edge = sobel(pred_probs).detach().cpu().squeeze().numpy()

                img_np = denormalize_image(img_t.cpu().squeeze())
                if img_np.ndim == 3 and img_np.shape[0] == 3:
                    img_np = np.transpose(img_np, (1, 2, 0))

                axes[r, 0].imshow(img_np)
                axes[r, 0].set_title(f"Case {r+1}: {case['image_id']}\nTrue: {case['true_class']} | Pred: {CLASS_NAMES[case['pred_cls']]}", fontsize=9.5, fontweight='bold')
                axes[r, 0].axis('off')

                axes[r, 1].imshow(mask_t.cpu().squeeze(), cmap='gray')
                axes[r, 1].set_title(f"Ground Truth Mask\nArea Ratio: {case['mask_ratio']:.3f}", fontsize=9.5, fontweight='bold')
                axes[r, 1].axis('off')

                axes[r, 2].imshow(pred_mask.cpu().squeeze(), cmap='gray')
                axes[r, 2].set_title(f"Predicted Mask\nDice: {case['dice']:.3f}", fontsize=9.5, fontweight='bold')
                axes[r, 2].axis('off')

                overlay = np.zeros((*gt_edge.shape, 3))
                overlay[gt_edge > 0.1, 1] = 1.0   # Green = GT
                overlay[pred_edge > 0.1, 0] = 1.0  # Red = Pred
                axes[r, 3].imshow(overlay)
                axes[r, 3].set_title(f"Edge Contour (Green=GT, Red=Pred)\nBoundary F1: {case['boundary_f1']:.3f}", fontsize=9.5, fontweight='bold')
                axes[r, 3].axis('off')

        plt.tight_layout()
        fail_plot = eda_dir / 'phase8_clinical_failure_visualizations.png'
        plt.savefig(fail_plot, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved Clinical Failure Visualizations to: {fail_plot}")

    print("\n" + "=" * 90)
    print("PHASE 8 TEST EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 90)


if __name__ == '__main__':
    run_phase8_test_evaluation()
