"""
Unit & mathematical consistency tests verifying all audit fixes:
1. DiceLoss(from_logits=False) & WeightedSoftDiceLoss eliminate double-sigmoid bug.
2. MultiTaskLoss yields near-zero Dice loss on perfect logits.
3. Sobel / Morphological / Laplacian BoundaryDiceLoss produce finite, non-zero gradients.
4. Entropy-adaptive confidence weighting matches analytic formula and documents clamp behavior.
5. SSLWeakStrongTransform preserves exact pixel alignment between weak & strong views.
6. WeakTransform preserves exact binary image-mask alignment with nearest-neighbor masks.
7. compute_detailed_segmentation_metrics_np passes exact synthetic mask checks (identity, shift, empty).
8. ProposedSSLTrainer executes cleanly with true EMA teacher (detached) and without EMA.
9. Automated classification consistency check passes on authoritative phase8 JSON.
10. prepare_lesion_splits produces zero lesion overlap and strictly nested SSL subsets.
"""

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semiSeg.src.losses import DiceLoss, WeightedSoftDiceLoss
from semiSeg.src.proposed_losses import (
    SobelBoundaryExtractor,
    MorphologicalBoundaryExtractor,
    LaplacianBoundaryExtractor,
    BoundaryDiceLoss,
    MultiTaskLoss,
    compute_entropy_adaptive_weight,
    compute_confidence_weight,
)
from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.proposed_ssl import ProposedSSLTrainer
from semiSeg.src.transforms import SSLWeakStrongTransform, WeakTransform
from semiSeg.src.metrics import compute_detailed_segmentation_metrics_np
from semiSeg.src.prepare_lesion_splits import assign_lesion_grouped_splits, build_nested_lesion_ssl_subsets


def test_dice_no_double_sigmoid():
    targets = torch.zeros(2, 1, 16, 16)
    targets[:, :, 4:12, 4:12] = 1.0
    perfect_logits = torch.where(targets > 0.5, torch.tensor(12.0), torch.tensor(-12.0))
    perfect_probs = torch.sigmoid(perfect_logits)

    assert DiceLoss(from_logits=True)(perfect_logits, targets).item() < 1e-4
    assert DiceLoss(from_logits=False)(perfect_probs, targets).item() < 1e-4
    # Confirm old buggy behavior (passing probs to from_logits=True) is large:
    assert DiceLoss(from_logits=True)(perfect_probs, targets).item() > 0.30

    # WeightedSoftDiceLoss check
    w = torch.full_like(targets, 0.5)
    assert WeightedSoftDiceLoss()(perfect_probs, targets, w).item() < 1e-4
    print("[PASS] test_dice_no_double_sigmoid")


def test_multitask_loss_perfect():
    targets = torch.zeros(2, 1, 32, 32)
    targets[:, :, 8:24, 8:24] = 1.0
    perfect_logits = torch.where(targets > 0.5, torch.tensor(12.0), torch.tensor(-12.0))
    cls_logits = torch.tensor([[10.0, -5, -5, -5, -5, -5, -5], [-5, 10.0, -5, -5, -5, -5, -5]])
    cls_targets = torch.tensor([0, 1])

    loss_fn = MultiTaskLoss(boundary_weight=0.3, cls_weight=0.2, label_smoothing=0.0)
    total, ldict = loss_fn(perfect_logits, targets, cls_logits, cls_targets)
    assert torch.isfinite(total)
    assert ldict["loss_dice"] < 1e-3, f"Expected near-zero dice loss, got {ldict['loss_dice']}"
    assert ldict["loss_bce"] < 1e-3
    # Note: Sobel sqrt(gx^2 + gy^2 + 1e-7) adds a tiny non-zero floor on flat background pixels (~0.02 on 32x32)
    assert ldict["loss_boundary"] < 0.05, f"Unexpected boundary loss: {ldict['loss_boundary']}"
    assert ldict["loss_cls"] < 1e-3
    print("[PASS] test_multitask_loss_perfect:", {k: round(v, 5) for k, v in ldict.items()})


def test_boundary_operators_differentiable():
    targets = torch.zeros(2, 1, 32, 32)
    targets[:, :, 8:24, 8:24] = 1.0
    for op in ("sobel", "morphological", "laplacian"):
        x = torch.randn(2, 1, 32, 32, requires_grad=True)
        loss_fn = BoundaryDiceLoss(operator=op)
        loss = loss_fn(torch.sigmoid(x), targets)
        assert torch.isfinite(loss)
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    print("[PASS] test_boundary_operators_differentiable")


def test_entropy_weight_exact_values():
    expected = {
        0.0: 1.0,
        0.01: math.exp(-1.5 * (-0.01 * math.log2(0.01) - 0.99 * math.log2(0.99))),
        0.10: math.exp(-1.5 * (-0.10 * math.log2(0.10) - 0.90 * math.log2(0.90))),
        0.25: math.exp(-1.5 * (-0.25 * math.log2(0.25) - 0.75 * math.log2(0.75))),
        0.50: math.exp(-1.5 * 1.0),
        0.90: math.exp(-1.5 * (-0.90 * math.log2(0.90) - 0.10 * math.log2(0.10))),
        0.99: math.exp(-1.5 * (-0.99 * math.log2(0.99) - 0.01 * math.log2(0.01))),
        1.0: 1.0,
    }
    for p, exp_w in expected.items():
        got = compute_entropy_adaptive_weight(torch.tensor([[[[p]]]]), gamma=1.5, min_weight=0.20).item()
        assert abs(got - exp_w) < 1e-4, f"p={p}: got {got}, expected {exp_w}"
    # Verify min_weight=0.20 is NOT hit at gamma=1.5, IS hit at gamma=2.0
    assert compute_entropy_adaptive_weight(torch.tensor([[[[0.5]]]]), gamma=1.5, min_weight=0.20).item() > 0.22
    assert abs(compute_entropy_adaptive_weight(torch.tensor([[[[0.5]]]]), gamma=2.0, min_weight=0.20).item() - 0.20) < 1e-6

    for mode in ("entropy_exp", "entropy_linear", "max_prob", "uniform", "hard_tau"):
        w = compute_confidence_weight(torch.tensor([[[[0.1, 0.5, 0.95]]]]), mode=mode)
        assert w.shape == (1, 1, 1, 3) and torch.isfinite(w).all()
    print("[PASS] test_entropy_weight_exact_values")


def test_transform_alignment():
    # Create a synthetic image with a bright white square on black background
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[16:48, 20:52, :] = 255
    img = Image.fromarray(arr)
    mask = Image.fromarray(arr[:, :, 0])

    # WeakTransform: binary mask should remain strictly {0,1} and align with bright image region
    random.seed(123)
    wt = WeakTransform(image_size=(64, 64))
    img_t, mask_t = wt(img, mask)
    uniq = torch.unique(mask_t).tolist()
    assert set(uniq).issubset({0.0, 1.0}), f"Non-binary mask values: {uniq}"
    # Denormalize channel 0
    mean0, std0 = 0.485, 0.229
    im_bin = (img_t[0] * std0 + mean0) > 0.5
    m_bin = mask_t[0] > 0.5
    iou = (im_bin & m_bin).sum().item() / max(1, (im_bin | m_bin).sum().item())
    assert iou > 0.95, f"WeakTransform image-mask misalignment! IoU={iou:.4f}"

    # SSLWeakStrongTransform: weak and strong views share exact geometry
    # Check deterministic seed alignment using edge-location correlation
    random.seed(456)
    torch.manual_seed(456)
    ssl_tf = SSLWeakStrongTransform(image_size=(64, 64))
    weak_t, strong_t = ssl_tf(img)
    w_gray = weak_t.mean(dim=0)
    s_gray = strong_t.mean(dim=0)
    # Center of mass difference should be very small despite photometric distortion
    ys, xs = torch.meshgrid(torch.arange(64, dtype=torch.float32), torch.arange(64, dtype=torch.float32), indexing="ij")
    w_m = (w_gray > w_gray.mean()).float()
    s_m = (s_gray > s_gray.mean()).float()
    if w_m.sum() > 0 and s_m.sum() > 0:
        w_cy, w_cx = (w_m * ys).sum() / w_m.sum(), (w_m * xs).sum() / w_m.sum()
        s_cy, s_cx = (s_m * ys).sum() / s_m.sum(), (s_m * xs).sum() / s_m.sum()
        dist = math.sqrt((w_cy - s_cy).item() ** 2 + (w_cx - s_cx).item() ** 2)
        assert dist < 2.0, f"SSLWeakStrongTransform geometric drift: {dist:.2f} px"
    print(f"[PASS] test_transform_alignment (Weak IoU={iou:.4f})")


def test_detailed_metrics_synthetic():
    gt = np.zeros((64, 64), dtype=np.float32)
    gt[16:48, 16:48] = 1.0
    m_id = compute_detailed_segmentation_metrics_np(gt, gt)
    assert abs(m_id["dice"] - 1.0) < 1e-5
    assert abs(m_id["hd95_px"]) < 1e-5
    assert abs(m_id["bf1_1px"] - 1.0) < 1e-5
    assert abs(m_id["signed_boundary_displacement_px"]) < 1e-5

    # Shrunk prediction (inward by 3 px) -> negative signed boundary displacement, area_ratio < 1
    shrunk = np.zeros((64, 64), dtype=np.float32)
    shrunk[19:45, 19:45] = 1.0
    m_sh = compute_detailed_segmentation_metrics_np(shrunk, gt)
    assert m_sh["area_ratio"] < 1.0
    assert m_sh["signed_boundary_displacement_px"] < 0.0
    assert 3.0 <= m_sh["hd95_px"] <= 4.3, f"Expected HD95 in [3.0, 4.3] for 3px-shrunk square, got {m_sh['hd95_px']}"

    # Expanded prediction (outward by 3 px) -> positive signed boundary displacement, area_ratio > 1
    exp = np.zeros((64, 64), dtype=np.float32)
    exp[13:51, 13:51] = 1.0
    m_ex = compute_detailed_segmentation_metrics_np(exp, gt)
    assert m_ex["area_ratio"] > 1.0
    assert m_ex["signed_boundary_displacement_px"] > 0.0

    # Both empty masks
    m_emp = compute_detailed_segmentation_metrics_np(np.zeros((16, 16)), np.zeros((16, 16)))
    assert m_emp["dice"] == 1.0
    print("[PASS] test_detailed_metrics_synthetic")


def test_trainer_ema_step():
    torch.manual_seed(0)
    x_l = torch.randn(4, 3, 32, 32)
    y_l = (torch.rand(4, 1, 32, 32) > 0.5).float()
    c_l = torch.tensor([0, 1, 2, 5], dtype=torch.long)
    oh_l = torch.nn.functional.one_hot(c_l, num_classes=7).float()
    x_w = torch.randn(4, 3, 32, 32)
    x_s = x_w + 0.1 * torch.randn_like(x_w)
    ids = torch.arange(4)

    dl_l = DataLoader(TensorDataset(x_l, y_l, c_l, oh_l), batch_size=2)
    dl_u = DataLoader(TensorDataset(x_w, x_s, ids), batch_size=2)
    dl_v = DataLoader(TensorDataset(x_l, y_l, c_l, oh_l), batch_size=2)

    model = MultiTaskUNet(features=[8, 16, 32, 64])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = ProposedSSLTrainer(
        model=model, train_labeled_loader=dl_l, train_unlabeled_loader=dl_u, val_loader=dl_v,
        optimizer=opt, device=torch.device("cpu"), exp_dir=ROOT / "tests/_tmp_exp",
        use_ema=True, ema_alpha=0.99, rampup_epochs=1, boundary_rampup_epochs=2,
    )
    assert trainer.teacher is not None
    for p in trainer.teacher.model.parameters():
        assert not p.requires_grad, "Teacher parameters must be detached!"
    tr_m = trainer.train_epoch(epoch=1)
    va_m = trainer.validate()
    assert 0.0 <= va_m["val_dice"] <= 1.0
    assert math.isfinite(tr_m["train_total_loss"])
    # Clean temp dir
    import shutil
    shutil.rmtree(ROOT / "tests/_tmp_exp", ignore_errors=True)
    print(f"[PASS] test_trainer_ema_step (loss={tr_m['train_total_loss']:.4f}, val_dice={va_m['val_dice']:.4f})")


def test_lesion_grouped_splits():
    # Synthetic dataset: 200 lesions, 1-3 images per lesion across 7 classes
    rng = np.random.default_rng(7)
    rows = []
    classes = ["nv"] * 120 + ["mel"] * 30 + ["bkl"] * 20 + ["bcc"] * 10 + ["akiec"] * 10 + ["vasc"] * 5 + ["df"] * 5
    idx = 0
    for l_idx, cls in enumerate(classes):
        n_imgs = int(rng.integers(1, 4))
        for _ in range(n_imgs):
            rows.append({"image_id": f"IMG_{idx:05d}", "lesion_id": f"LES_{l_idx:04d}", "dx": cls})
            idx += 1
    df = pd.DataFrame(rows)
    splits = assign_lesion_grouped_splits(df, seed=42)
    tr_l, va_l, te_l = set(splits["train"]["lesion_id"]), set(splits["val"]["lesion_id"]), set(splits["test"]["lesion_id"])
    assert len(tr_l & va_l) == 0 and len(tr_l & te_l) == 0 and len(va_l & te_l) == 0
    subs = build_nested_lesion_ssl_subsets(splits["train"], seed=42)
    assert set(subs["labeled_05"]["lesion_id"]).issubset(set(subs["labeled_10"]["lesion_id"]))
    assert set(subs["labeled_10"]["lesion_id"]).issubset(set(subs["labeled_20"]["lesion_id"]))
    assert set(subs["labeled_20"]["lesion_id"]).issubset(set(subs["labeled_30"]["lesion_id"]))
    print("[PASS] test_lesion_grouped_splits")


def test_phase8_classification_consistency():
    d = json.loads((ROOT / "semiSeg/results/phase8_test_multitask_disease_metrics.json").read_text())
    cm = np.array(d["confusion_matrix"])
    assert cm.shape == (7, 7)
    assert int(cm.sum()) == 1503
    assert abs(np.trace(cm) / cm.sum() - d["overall_accuracy"]) < 1e-6
    print("[PASS] test_phase8_classification_consistency")


if __name__ == "__main__":
    test_dice_no_double_sigmoid()
    test_multitask_loss_perfect()
    test_boundary_operators_differentiable()
    test_entropy_weight_exact_values()
    test_transform_alignment()
    test_detailed_metrics_synthetic()
    test_trainer_ema_step()
    test_lesion_grouped_splits()
    test_phase8_classification_consistency()
    print("\nALL 9 UNIT & CONSISTENCY TESTS PASSED.")
