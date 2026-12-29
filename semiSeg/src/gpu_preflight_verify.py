"""
Final GPU/AMP Preflight Verification Gate for MT-BA-SSL.

Verifies end-to-end:
1. Actual parameter wiring from run_phase2_suite.build_stage_configs -> ProposedSSLTrainer
   -> MultiTaskLoss -> BoundaryDiceLoss -> SobelBoundaryExtractor (not silently dropped).
2. Identical binary masks yield EXACT 0.0 boundary loss under `safe_zero + squared`.
3. Empty-vs-full masks:
   - Extracted boundary maps are both 0 (so boundary loss alone is 0.0),
   - Combined objective `0.5*BCE + 0.5*Dice + w_bnd*L_bnd` STRONGLY penalizes empty-vs-full!
4. Identical fractional probability maps yield EXACT 0.0 boundary loss under `safe_zero + squared`.
5. Border-touching masks: `replicate` eliminates artificial full-frame border edges vs `zero`.
6. Flat-region gradients: exact zero / finite (zero NaN/Inf) under FP32 and AMP autocast
   (CUDA float16 + GradScaler when GPU is present; CPU bfloat16/float16 autocast check otherwise).

Exits non-zero if any critical assertion fails.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from semiSeg.src.proposed_losses import BoundaryDiceLoss, MultiTaskLoss, SobelBoundaryExtractor
from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.proposed_ssl import ProposedSSLTrainer
from semiSeg.src.run_phase2_suite import build_stage_configs


def check_case(device: torch.device, use_amp: bool, amp_dtype: torch.dtype, norm_mode: str, pad_mode: str, dice_mode: str):
    H = W = 192
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    disk = ((yy - 96) ** 2 + (xx - 96) ** 2 <= 40 ** 2).float()[None, None]
    frac = F.avg_pool2d(disk, kernel_size=5, stride=1, padding=2)
    empty = torch.zeros(1, 1, H, W, device=device)
    full = torch.ones(1, 1, H, W, device=device)
    border_touch = ((yy < 80) & (xx < 90)).float()[None, None]

    # Logits corresponding to near-0 (empty) and near-1 (full)
    empty_logits = torch.full((1, 1, H, W), -10.0, device=device, requires_grad=True)
    full_logits = torch.full((1, 1, H, W), 10.0, device=device, requires_grad=True)
    flat_logits = torch.zeros((1, 1, H, W), device=device, requires_grad=True)

    mt_loss = MultiTaskLoss(
        bce_weight=0.5, dice_weight=0.5, boundary_weight=0.3, cls_weight=0.2,
        boundary_operator="sobel",
        boundary_norm_mode=norm_mode,
        boundary_padding_mode=pad_mode,
        boundary_dice_mode=dice_mode,
    ).to(device)
    ext_zero = SobelBoundaryExtractor(norm_mode=norm_mode, padding_mode="zero").to(device)
    ext_rep = SobelBoundaryExtractor(norm_mode=norm_mode, padding_mode=pad_mode).to(device)

    ac_device = "cuda" if device.type == "cuda" else "cpu"
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and use_amp and amp_dtype == torch.float16) else None

    with torch.amp.autocast(ac_device, enabled=use_amp, dtype=amp_dtype):
        # 1. Identical binary masks
        l_id_bin = mt_loss.boundary_fn(disk, disk)
        # 2. Identical fractional probability maps
        l_id_frac = mt_loss.boundary_fn(frac, frac)
        # 3. Empty vs Full: boundary alone AND combined objective
        l_ef_bnd = mt_loss.boundary_fn(torch.sigmoid(empty_logits), full)
        l_ef_total, l_ef_dict = mt_loss(seg_logits=empty_logits, target_masks=full)
        l_fe_total, l_fe_dict = mt_loss(seg_logits=full_logits, target_masks=empty)
        # 4. Border-touching mask artifact comparison
        e_bt_zero = ext_zero(border_touch)
        e_bt_rep = ext_rep(border_touch)
        frame_mask = torch.zeros_like(e_bt_zero, dtype=torch.bool)
        frame_mask[:, :, 0, :] = True; frame_mask[:, :, -1, :] = True
        frame_mask[:, :, :, 0] = True; frame_mask[:, :, :, -1] = True
        zero_frame_sum = float(e_bt_zero[frame_mask].sum().item())
        rep_frame_sum = float(e_bt_rep[frame_mask].sum().item())
        # 5. Flat-region gradient stability
        l_flat = mt_loss.boundary_fn(torch.sigmoid(flat_logits), disk)

    # Backward checks
    if scaler is not None:
        scaler.scale(l_ef_total).backward()
        scaler.scale(l_flat).backward()
    else:
        l_ef_total.backward()
        l_flat.backward()

    ef_grad_finite = bool(torch.isfinite(empty_logits.grad).all().item())
    flat_grad_finite = bool(torch.isfinite(flat_logits.grad).all().item())
    flat_grad_max = float(flat_logits.grad.abs().max().item())

    # Strict assertions
    assert float(l_id_bin.item()) == 0.0, f"Expected 0.0 identical binary loss, got {l_id_bin.item()}"
    assert float(l_id_frac.item()) == 0.0, f"Expected 0.0 identical fractional loss, got {l_id_frac.item()}"
    assert float(l_ef_bnd.item()) == 0.0, f"Expected 0.0 empty-vs-full boundary loss (both flat), got {l_ef_bnd.item()}"
    assert float(l_ef_total.item()) > 4.0, f"Combined seg objective FAILED to penalize empty-vs-full! got {l_ef_total.item()}"
    assert float(l_fe_total.item()) > 4.0, f"Combined seg objective FAILED to penalize full-vs-empty! got {l_fe_total.item()}"
    assert rep_frame_sum < zero_frame_sum, f"Expected replicate pad ({rep_frame_sum}) < zero pad ({zero_frame_sum}) on border-touching mask"
    assert ef_grad_finite and flat_grad_finite, "Non-finite gradient detected!"
    assert torch.isfinite(l_ef_total) and torch.isfinite(l_flat), "Non-finite loss detected!"

    return {
        "device": str(device),
        "use_amp": use_amp,
        "amp_dtype": str(amp_dtype),
        "norm_mode": norm_mode,
        "padding_mode": pad_mode,
        "dice_mode": dice_mode,
        "identical_binary_bnd_loss": float(l_id_bin.item()),
        "identical_fractional_bnd_loss": float(l_id_frac.item()),
        "empty_vs_full_bnd_only": float(l_ef_bnd.item()),
        "empty_vs_full_combined_bce": round(l_ef_dict["loss_bce"], 4),
        "empty_vs_full_combined_dice": round(l_ef_dict["loss_dice"], 4),
        "empty_vs_full_combined_total": round(float(l_ef_total.item()), 4),
        "full_vs_empty_combined_total": round(float(l_fe_total.item()), 4),
        "border_touch_zero_pad_frame_sum": round(zero_frame_sum, 4),
        "border_touch_rep_pad_frame_sum": round(rep_frame_sum, 4),
        "empty_vs_full_grad_finite": ef_grad_finite,
        "flat_region_grad_finite": flat_grad_finite,
        "flat_region_grad_max": round(flat_grad_max, 6),
        "status": "PASS",
    }


def check_end_to_end_wiring(norm_mode: str, pad_mode: str, dice_mode: str):
    """Confirms run_phase2_suite.build_stage_configs -> ProposedSSLTrainer -> MultiTaskLoss -> SobelExtractor."""
    cfgs = build_stage_configs("priority_core", sobel_norm=norm_mode, sobel_pad=pad_mode, sobel_dice=dice_mode)
    mt_cfg = [c for c in cfgs if c["run_id"] == "ssl_mtbassl_v2_10pct_s42"][0]
    assert mt_cfg["boundary_norm_mode"] == norm_mode
    assert mt_cfg["boundary_padding_mode"] == pad_mode
    assert mt_cfg["boundary_dice_mode"] == dice_mode
    assert any(c["run_id"] == "ssl_fixmatch_v2_10pct_s42" for c in cfgs), "FixMatch missing from priority_core!"

    model = MultiTaskUNet(features=[16, 32, 64, 128])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = ProposedSSLTrainer(
        model=model, train_labeled_loader=[], train_unlabeled_loader=[], val_loader=[],
        optimizer=opt, device=torch.device("cpu"),
        boundary_operator="sobel",
        boundary_norm_mode=mt_cfg["boundary_norm_mode"],
        boundary_padding_mode=mt_cfg["boundary_padding_mode"],
        boundary_dice_mode=mt_cfg["boundary_dice_mode"],
    )
    for label, bfn in [("criterion_sup.boundary_fn", trainer.criterion_sup.boundary_fn), ("trainer.boundary_fn", trainer.boundary_fn)]:
        assert bfn.extractor.norm_mode == norm_mode, f"{label} norm_mode mismatch!"
        assert bfn.extractor.padding_mode == pad_mode, f"{label} padding_mode mismatch!"
        assert bfn.dice_mode == dice_mode, f"{label} dice_mode mismatch!"

    all_cfgs = build_stage_configs("all", sobel_norm=norm_mode, sobel_pad=pad_mode, sobel_dice=dice_mode)
    unique_ids = {c["run_id"] for c in all_cfgs}
    return {
        "wiring_status": "PASS",
        "priority_core_runs": [c["run_id"] for c in cfgs],
        "total_unique_all_runs": len(unique_ids),
        "verified_settings": {"norm_mode": norm_mode, "padding_mode": pad_mode, "dice_mode": dice_mode},
    }


def main():
    parser = argparse.ArgumentParser(description="Final GPU/AMP Preflight Verification")
    parser.add_argument("--sobel-norm", default="safe_zero")
    parser.add_argument("--sobel-pad", default="replicate")
    parser.add_argument("--sobel-dice", default="squared")
    parser.add_argument("--out-json", type=Path, default=Path("results/audit/gpu_preflight_verification.json"))
    args = parser.parse_args()

    wiring = check_end_to_end_wiring(args.sobel_norm, args.sobel_pad, args.sobel_dice)
    results = []

    # Always test FP32 on CPU
    results.append(check_case(torch.device("cpu"), False, torch.float32, args.sobel_norm, args.sobel_pad, args.sobel_dice))
    # CPU bfloat16 autocast sanity check (always supported on CPU PyTorch)
    results.append(check_case(torch.device("cpu"), True, torch.bfloat16, args.sobel_norm, args.sobel_pad, args.sobel_dice))

    # True CUDA FP16 AMP check if GPU is available
    cuda_checked = False
    if torch.cuda.is_available():
        results.append(check_case(torch.device("cuda"), False, torch.float32, args.sobel_norm, args.sobel_pad, args.sobel_dice))
        results.append(check_case(torch.device("cuda"), True, torch.float16, args.sobel_norm, args.sobel_pad, args.sobel_dice))
        cuda_checked = True

    report = {
        "overall_status": "PASS",
        "cuda_available_and_tested": cuda_checked,
        "wiring": wiring,
        "checks": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
