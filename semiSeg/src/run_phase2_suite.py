"""
MT-BA-SSL Phase 2 Unified Experimental Execution Suite (Resumable, AMP-Ready, Multi-Seed).

Covers all Phase 2 required experiments on verified zero-leakage lesion-grouped HAM10000 splits:
  - pilot:          2-epoch timing benchmark across UNet, MeanTeacher, UA-MT, UPC, MT-BA-SSL v2
  - sup_backbones:  UNet, AttentionUNet, DeepLabV3+, FPN (10% & 100% matched budget)
  - ssl_main:       PseudoLabel, MeanTeacher, FixMatch-Seg (fixed), UA-MT, UPC, MT-BA-SSL v2 (10%)
  - label_eff:      Supervised UNet & MT-BA-SSL v2 at 5%, 10%, 20%, 30%, 50%, 100%
  - ablations:      Controlled 10% ablation matrix (deduplicated equivalent configs)
  - mechanisms:     Weighting (hard_tau, uniform, max_prob, entropy_linear, entropy_exp)
                    & boundary operators (sobel, morphological, laplacian)
  - cls_imbalance:  Standalone cls-only, CE, class-weighted CE, Focal loss, semi-sup cls head
  - multiseed:      Seeds 42, 123, 2024 on primary comparisons (UNet-10%, MeanTeacher, UPC, MT-BA-SSL v2)

All runs use:
  - Matched capacity [16, 32, 64, 128] (UNet: 1.97M, MultiTaskUNet: 2.00M)
  - Per-epoch atomic checkpointing & automatic resume from last_model.pth
  - Validation-only checkpoint selection (best val_dice)
  - Full archiving of per-image segmentation metrics & 7-class logits/probabilities
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

from semiSeg.src.models import AttentionUNet, DeepLabV3Plus, FPN, UNet
from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.losses import BCEDiceLoss
from semiSeg.src.proposed_losses import MultiTaskLoss
from semiSeg.src.metrics import compute_detailed_segmentation_metrics_np, compute_segmentation_metrics
from semiSeg.src.modern_ssl import MultiClassFocalLoss, UAMTTrainer, UPCTrainer, compute_class_weights
from semiSeg.src.proposed_ssl import ProposedSSLTrainer
from semiSeg.src.ssl import EMA, SSLTrainer
from semiSeg.src.transforms import EvalTransform, SSLWeakStrongTransform, WeakTransform

CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
BASE_FEATURES = [16, 32, 64, 128]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


METHOD_PROVENANCE = {
    "uamt": "2D adaptation of Yu et al. (MICCAI 2019): Dropout2d + MC T=8 entropy mask on 2D U-Net (not 3D V-Net reproduction)",
    "upc": "2D adaptation of Lu et al. (BSPC 2023): Bernoulli KL rectification + soft MSE on 2D U-Net (not 3D LA/Pancreas reproduction)",
    "fixmatch": "Corrected single-sigmoid 2D segmentation adaptation of Sohn et al. (NeurIPS 2020)",
    "mean_teacher": "2D segmentation adaptation of Tarvainen & Valpola (NeurIPS 2017) with EMA teacher",
    "pseudo_label": "2D segmentation adaptation of Lee (ICMLW 2013)",
    "mt_ba_ssl_v2": "Audit-corrected MT-BA-SSL v2 (matched [16,32,64,128], single-sigmoid Dice, true EMA teacher)",
}


def atomic_torch_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(text: str, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def get_git_commit() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def get_split_digest(splits_dir: Path) -> str:
    import hashlib
    p = splits_dir / "leakage_verification_report.json"
    if not p.exists():
        return "missing"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


class Phase2Dataset(Dataset):
    """Portable CSV-backed dermoscopy dataset with strict mask withholding for unlabeled mode."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: Path,
        masks_dir: Optional[Path],
        mode: str = "labeled",  # 'labeled', 'unlabeled_ssl', 'eval'
        img_size: int = 192,
    ):
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir) if masks_dir is not None else None
        self.mode = mode
        self.img_size = img_size
        sz = (img_size, img_size)
        self.train_tf = WeakTransform(sz)
        self.val_tf = EvalTransform(sz)
        self.ssl_tf = SSLWeakStrongTransform(sz)

    def _find_img(self, image_id: str) -> Path:
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            p = self.images_dir / f"{image_id}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"Missing image for {image_id} in {self.images_dir}")

    def _find_mask(self, image_id: str) -> Path:
        assert self.masks_dir is not None
        for suffix in ("_segmentation.png", "_Segmentation.png", "_lesion.bmp", ".png"):
            p = self.masks_dir / f"{image_id}{suffix}"
            if p.exists():
                return p
        raise FileNotFoundError(f"Missing mask for {image_id} in {self.masks_dir}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_id = str(row["image_id"] if "image_id" in row else row["image"])
        lesion_id = str(row["lesion_id"]) if "lesion_id" in row else image_id
        img = Image.open(self._find_img(image_id)).convert("RGB")

        if self.mode == "unlabeled_ssl":
            weak_img, strong_img = self.ssl_tf(img)
            return weak_img, strong_img, image_id

        mask = Image.open(self._find_mask(image_id)).convert("L")
        if self.mode == "labeled":
            img_t, mask_t = self.train_tf(img, mask)
        else:
            img_t, mask_t = self.val_tf(img, mask)
        mask_t = (mask_t > 0.5).float()

        cls_name = str(row.get("class", row.get("dx", "NV"))).upper()
        cls_id = CLASS_TO_ID.get(cls_name, -1)
        return img_t, mask_t, cls_id, image_id, lesion_id


def build_model(arch: str, features: List[int] = BASE_FEATURES) -> nn.Module:
    if arch == "unet":
        return UNet(in_channels=3, out_channels=1, features=features)
    if arch == "att_unet":
        return AttentionUNet(in_channels=3, out_channels=1, features=features)
    if arch == "deeplabv3p":
        return DeepLabV3Plus(in_channels=3, out_channels=1, features=features)
    if arch == "fpn":
        return FPN(in_channels=3, out_channels=1, features=features)
    if arch == "mt_unet":
        return MultiTaskUNet(in_channels=3, out_channels=1, num_classes=7, features=features, dropout_rate=0.3)
    if arch == "uamt_unet":
        # Add MC-Dropout layer at bottleneck for stochastic forward passes (Yu et al., 2019 adaptation)
        net = MultiTaskUNet(in_channels=3, out_channels=1, num_classes=7, features=features, dropout_rate=0.25)
        net.bottleneck = nn.Sequential(net.bottleneck, nn.Dropout2d(p=0.20))
        return net
    raise ValueError(f"Unknown arch: {arch}")


@torch.no_grad()
def evaluate_and_archive(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    split_name: str,
    save_probs: bool = False,
) -> Dict[str, float]:
    """Full per-image segmentation + 7-class classification evaluation with full archiving."""
    model.eval()
    rows = []
    cls_rows = []
    probs_store = {}
    t_inf = []

    for batch in loader:
        x, y, cls_ids, img_ids, lesion_ids = batch
        x = x.to(device)
        y_np = y.numpy()[:, 0] > 0.5

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf.append((time.perf_counter() - t0) / max(x.size(0), 1))

        if isinstance(out, tuple):
            seg_logits, cls_logits = out
            cls_probs = F.softmax(cls_logits, dim=1).cpu().numpy()
            cls_logits_np = cls_logits.cpu().numpy()
        else:
            seg_logits = out
            cls_probs = cls_logits_np = None

        seg_probs = torch.sigmoid(seg_logits).cpu().numpy()[:, 0]
        for i in range(x.size(0)):
            iid = str(img_ids[i])
            lid = str(lesion_ids[i])
            cid = int(cls_ids[i])
            dm = compute_detailed_segmentation_metrics_np(seg_probs[i], y_np[i])
            dm.update({"image_id": iid, "lesion_id": lid, "true_class_id": cid})
            rows.append(dm)
            if save_probs:
                probs_store[iid] = (seg_probs[i] * 255.0).clip(0, 255).astype(np.uint8)
            if cls_probs is not None and cid >= 0:
                pred_id = int(np.argmax(cls_probs[i]))
                cr = {"image_id": iid, "lesion_id": lid, "true_class_id": cid, "pred_class_id": pred_id}
                for j, cn in enumerate(CLASS_NAMES):
                    cr[f"logit_{cn}"] = float(cls_logits_np[i, j])
                    cr[f"prob_{cn}"] = float(cls_probs[i, j])
                cls_rows.append(cr)

    df_seg = pd.DataFrame(rows)
    df_seg.to_csv(out_dir / f"{split_name}_per_image_metrics.csv", index=False)
    if save_probs and probs_store:
        np.savez_compressed(out_dir / f"{split_name}_probs_uint8.npz", **probs_store)

    summary = {
        f"{split_name}_n": int(len(df_seg)),
        f"{split_name}_dice": float(df_seg["dice"].mean()),
        f"{split_name}_iou": float(df_seg["iou"].mean()),
        f"{split_name}_bf1_1px": float(df_seg["bf1_1px"].mean()),
        f"{split_name}_bf1_2px": float(df_seg["bf1_2px"].mean()),
        f"{split_name}_bf1_3px": float(df_seg["bf1_3px"].mean()),
        f"{split_name}_bf1_5px": float(df_seg["bf1_5px"].mean()),
        f"{split_name}_hd95_px": float(df_seg["hd95_px"].replace([np.inf, -np.inf], np.nan).mean()),
        f"{split_name}_assd_px": float(df_seg["assd_px"].replace([np.inf, -np.inf], np.nan).mean()),
        f"{split_name}_area_ratio": float(df_seg["area_ratio"].mean()),
        f"{split_name}_rae": float(df_seg["relative_area_error"].mean()),
        f"{split_name}_signed_bdisp_px": float(df_seg["signed_boundary_displacement_px"].replace([np.inf, -np.inf], np.nan).mean()),
        f"{split_name}_ms_per_img": float(np.mean(t_inf) * 1000.0),
    }

    if cls_rows:
        df_cls = pd.DataFrame(cls_rows)
        df_cls.to_csv(out_dir / f"{split_name}_cls_logits.csv", index=False)
        y_t = df_cls["true_class_id"].values
        y_p = df_cls["pred_class_id"].values
        summary[f"{split_name}_cls_acc"] = float((y_t == y_p).mean())
        from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
        summary[f"{split_name}_cls_bal_acc"] = float(balanced_accuracy_score(y_t, y_p))
        summary[f"{split_name}_cls_macro_f1"] = float(f1_score(y_t, y_p, average="macro", zero_division=0))
        summary[f"{split_name}_cls_weighted_f1"] = float(f1_score(y_t, y_p, average="weighted", zero_division=0))
        try:
            probs_mat = df_cls[[f"prob_{c}" for c in CLASS_NAMES]].values
            if len(np.unique(y_t)) == 7:
                summary[f"{split_name}_cls_macro_auc"] = float(roc_auc_score(y_t, probs_mat, multi_class="ovr", average="macro"))
        except Exception:
            pass
    return summary


def train_supervised_run(
    cfg: Dict,
    lab_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    out_dir: Path,
    device: torch.device,
) -> Dict:
    model = build_model(cfg["arch"], cfg.get("features", BASE_FEATURES)).to(device)
    is_mt = cfg["arch"] == "mt_unet"
    cls_only = cfg.get("cls_only", False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-6)
    use_amp = (device.type == "cuda") and cfg.get("amp", True)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    cls_w = None
    if cfg.get("cls_loss", "ce") in ("weighted_ce", "focal_weighted"):
        cls_w = torch.tensor(cfg["class_weights"], dtype=torch.float32, device=device)

    if is_mt:
        crit_seg = BCEDiceLoss().to(device)
        crit_mt = MultiTaskLoss(
            bce_weight=0.5, dice_weight=0.5,
            boundary_weight=cfg.get("boundary_weight", 0.0),
            cls_weight=cfg.get("cls_weight", 0.2),
            boundary_operator=cfg.get("boundary_operator", "sobel"),
            boundary_norm_mode=cfg.get("boundary_norm_mode", "safe_zero"),
            boundary_padding_mode=cfg.get("boundary_padding_mode", "replicate"),
            boundary_dice_mode=cfg.get("boundary_dice_mode", "squared"),
            cls_class_weights=cls_w,
        ).to(device)
        if cfg.get("boundary_operator", "sobel") == "sobel":
            assert crit_mt.boundary_fn.extractor.norm_mode == cfg.get("boundary_norm_mode", "safe_zero")
            assert crit_mt.boundary_fn.extractor.padding_mode == cfg.get("boundary_padding_mode", "replicate")
            assert crit_mt.boundary_fn.dice_mode == cfg.get("boundary_dice_mode", "squared")
        crit_focal = MultiClassFocalLoss(gamma=2.0, alpha=cls_w, label_smoothing=0.05).to(device)
    else:
        crit_seg = BCEDiceLoss().to(device)

    start_ep, best_score, best_ep = 1, -1.0, 0
    history = {"train_loss": [], "val_dice": [], "val_iou": [], "val_bf1": [], "lr": []}
    last_ckpt = out_dir / "last_model.pth"
    if cfg.get("resume", True) and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = ck["epoch"] + 1
        best_score, best_ep = ck["best_score"], ck["best_ep"]
        history = ck["history"]

    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(start_ep, cfg["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for batch in lab_loader:
            x, y, c = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if is_mt:
                    s_log, c_log = model(x)
                    if cls_only:
                        if cfg.get("cls_loss") in ("focal", "focal_weighted"):
                            loss = crit_focal(c_log, c)
                        else:
                            loss = F.cross_entropy(c_log, c, weight=cls_w, label_smoothing=0.05)
                    else:
                        if cfg.get("cls_loss") in ("focal", "focal_weighted"):
                            l_seg = crit_seg(s_log, y)
                            l_cls = crit_focal(c_log, c)
                            loss = l_seg + cfg.get("cls_weight", 0.2) * l_cls
                        else:
                            loss, _ = crit_mt(seg_logits=s_log, target_masks=y, cls_logits=c_log, target_labels=c)
                else:
                    loss = crit_seg(model(x), y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            loss_sum += float(loss.item())
            n_b += 1
        sched.step()

        # Validation
        model.eval()
        d_s = i_s = b_s = cls_ok = cls_n = 0.0
        tot_n = 0
        with torch.no_grad():
            for batch in val_loader:
                x, y, c = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                out = model(x)
                s_log = out[0] if isinstance(out, tuple) else out
                m = compute_segmentation_metrics(torch.sigmoid(s_log), y)
                bsz = x.size(0)
                d_s += m["dice"] * bsz
                i_s += m["iou"] * bsz
                b_s += m["boundary_f1"] * bsz
                tot_n += bsz
                if isinstance(out, tuple):
                    cls_ok += float((out[1].argmax(1) == c).sum().item())
                    cls_n += bsz

        vd, vi, vb = d_s / max(tot_n, 1), i_s / max(tot_n, 1), b_s / max(tot_n, 1)
        score = (cls_ok / max(cls_n, 1)) if cls_only else vd
        history["train_loss"].append(loss_sum / max(n_b, 1))
        history["val_dice"].append(vd)
        history["val_iou"].append(vi)
        history["val_boundary_f1" if "val_boundary_f1" in history else "val_bf1"].append(vb)
        history["lr"].append(float(opt.param_groups[0]["lr"]))

        if score > best_score:
            best_score, best_ep = score, ep
            atomic_torch_save({"epoch": ep, "model": model.state_dict(), "val_dice": vd, "val_bf1": vb}, out_dir / "best_model.pth")
        atomic_torch_save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                           "best_score": best_score, "best_ep": best_ep, "history": history}, last_ckpt)
        atomic_write_text(json.dumps(history, indent=2), out_dir / "training_history.json")

    elapsed = time.perf_counter() - t_start
    peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0

    best_ck = torch.load(out_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model"])
    summary = {
        "run_id": cfg["run_id"], "method": cfg["method"], "arch": cfg["arch"],
        "method_provenance": METHOD_PROVENANCE.get(cfg["method"], "Supervised baseline (matched [16,32,64,128])"),
        "params": count_params(model), "seed": cfg["seed"], "label_pct": cfg["label_pct"],
        "epochs": cfg["epochs"], "best_epoch": int(best_ep), "train_time_sec": round(elapsed, 2),
        "sec_per_epoch": round(elapsed / max(cfg["epochs"] - start_ep + 1, 1), 3),
        "peak_gpu_mb": round(peak_mb, 1),
        "boundary_norm_mode": cfg.get("boundary_norm_mode", "safe_zero"),
        "boundary_padding_mode": cfg.get("boundary_padding_mode", "replicate"),
        "boundary_dice_mode": cfg.get("boundary_dice_mode", "squared"),
        "is_smoke_test": bool(cfg.get("is_smoke_test", False)),
        "is_pilot": bool(cfg.get("is_pilot", False)),
        "git_commit": cfg.get("git_commit", "unknown"),
        "dataset_split_id": cfg.get("dataset_split_id", "unknown"),
        "splits_sha256": cfg.get("splits_sha256", "unknown"),
    }
    summary.update(evaluate_and_archive(model, val_loader, device, out_dir, "val", save_probs=cfg.get("save_probs", False)))
    summary.update(evaluate_and_archive(model, test_loader, device, out_dir, "test", save_probs=cfg.get("save_probs", False)))
    atomic_write_text(json.dumps(summary, indent=2), out_dir / "summary.json")
    return summary


def train_ssl_run(
    cfg: Dict,
    lab_loader: DataLoader,
    unlab_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    out_dir: Path,
    device: torch.device,
) -> Dict:
    model = build_model(cfg["arch"], cfg.get("features", BASE_FEATURES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-6)
    method = cfg["method"]
    use_amp = (device.type == "cuda") and cfg.get("amp", True)

    if method in ("pseudo_label", "mean_teacher", "fixmatch"):
        ssl_method_name = {"pseudo_label": "pseudolabel", "mean_teacher": "meanteacher", "fixmatch": "fixmatch"}[method]
        trainer = SSLTrainer(
            student_model=model, train_labeled_loader=lab_loader, train_unlabeled_loader=unlab_loader,
            val_loader=val_loader, optimizer=opt, scheduler=sched, device=device,
            exp_dir=out_dir, ssl_method=ssl_method_name, confidence_threshold=cfg.get("threshold", 0.90),
            ema_alpha=cfg.get("ema_alpha", 0.99), rampup_epochs=cfg.get("rampup_epochs", 10),
        )
        uses_teacher_eval = method in ("mean_teacher",)
    elif method == "uamt":
        trainer = UAMTTrainer(
            model=model, train_labeled_loader=lab_loader, train_unlabeled_loader=unlab_loader,
            val_loader=val_loader, optimizer=opt, scheduler=sched, device=device, exp_dir=out_dir,
            ssl_weight=cfg.get("ssl_weight", 1.0), rampup_epochs=cfg.get("rampup_epochs", 10),
            ema_alpha=cfg.get("ema_alpha", 0.99), mc_passes=cfg.get("mc_passes", 8), use_amp=use_amp,
        )
        uses_teacher_eval = True
    elif method == "upc":
        trainer = UPCTrainer(
            model=model, train_labeled_loader=lab_loader, train_unlabeled_loader=unlab_loader,
            val_loader=val_loader, optimizer=opt, scheduler=sched, device=device, exp_dir=out_dir,
            ssl_weight=cfg.get("ssl_weight", 1.0), rampup_epochs=cfg.get("rampup_epochs", 10),
            ema_alpha=cfg.get("ema_alpha", 0.99), use_amp=use_amp,
        )
        uses_teacher_eval = True
    else:
        # MT-BA-SSL v2 & controlled ablations / mechanisms
        trainer = ProposedSSLTrainer(
            model=model, train_labeled_loader=lab_loader, train_unlabeled_loader=unlab_loader,
            val_loader=val_loader, optimizer=opt, scheduler=sched, device=device, exp_dir=out_dir,
            ssl_weight=cfg.get("ssl_weight", 1.0),
            rampup_epochs=cfg.get("rampup_epochs", 10),
            boundary_rampup_epochs=cfg.get("boundary_rampup_epochs", cfg.get("rampup_epochs", 10)),
            warmup_epochs=cfg.get("warmup_epochs", 5),
            boundary_weight=cfg.get("boundary_weight", 0.3),
            cls_weight=cfg.get("cls_weight", 0.2),
            cls_semi_supervised=cfg.get("cls_semi_supervised", True),
            entropy_gamma=cfg.get("entropy_gamma", 1.5),
            entropy_min_weight=cfg.get("entropy_min_weight", 0.20),
            weighting_mode=cfg.get("weighting_mode", "entropy_exp"),
            boundary_operator=cfg.get("boundary_operator", "sobel"),
            boundary_norm_mode=cfg.get("boundary_norm_mode", "safe_zero"),
            boundary_padding_mode=cfg.get("boundary_padding_mode", "replicate"),
            boundary_dice_mode=cfg.get("boundary_dice_mode", "squared"),
            use_ema=cfg.get("use_ema", True),
            ema_alpha=cfg.get("ema_alpha", 0.99),
            threshold=cfg.get("threshold", 0.90),
            use_amp=use_amp,
            boundary_target_mode=cfg.get("boundary_target_mode", "soft"),
        )
        if cfg.get("boundary_operator", "sobel") == "sobel":
            for bfn in (trainer.criterion_sup.boundary_fn, trainer.boundary_fn):
                assert bfn.extractor.norm_mode == cfg.get("boundary_norm_mode", "safe_zero")
                assert bfn.extractor.padding_mode == cfg.get("boundary_padding_mode", "replicate")
                assert bfn.dice_mode == cfg.get("boundary_dice_mode", "squared")
        uses_teacher_eval = cfg.get("use_ema", True)

    student_ref = trainer.student if isinstance(trainer, SSLTrainer) else trainer.model
    teacher_ref = getattr(trainer, "teacher", None)

    start_ep, best_dice, best_ep = 1, -1.0, 0
    history = {"train_loss_sup": [], "train_loss_unsup": [], "val_dice": [], "val_iou": [], "val_bf1": [], "lr": [],
               "pseudo_metric": [], "val_cls_acc": []}
    last_ckpt = out_dir / "last_model.pth"
    if cfg.get("resume", True) and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        student_ref.load_state_dict(ck["model"])
        if teacher_ref is not None and ck.get("teacher") is not None:
            teacher_ref.model.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = ck["epoch"] + 1
        best_dice, best_ep = ck["best_dice"], ck["best_ep"]
        history = ck["history"]

    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(start_ep, cfg["epochs"] + 1):
        if isinstance(trainer, SSLTrainer):
            tr_m = trainer.train_epoch(ep)
            va_m = trainer.validate_epoch()
            vd, vi, vb = va_m["dice"], va_m["iou"], va_m["boundary_f1"]
            history["train_loss_sup"].append(float(tr_m.get("loss_sup", 0.0)))
            history["train_loss_unsup"].append(float(tr_m.get("loss_unsup", 0.0)))
            history["pseudo_metric"].append(float(tr_m.get("mask_ratio", 0.0)))
            history["val_cls_acc"].append(float("nan"))
            history["lr"].append(float(opt.param_groups[0]["lr"]))
        else:
            tr_m = trainer.train_epoch(ep, cfg["epochs"]) if isinstance(trainer, (UAMTTrainer, UPCTrainer)) else trainer.train_epoch(ep)
            va_m = trainer.validate(use_teacher=uses_teacher_eval) if isinstance(trainer, (UAMTTrainer, UPCTrainer)) else trainer.validate()
            vd, vi, vb = va_m["val_dice"], va_m["val_iou"], va_m["val_boundary_f1"]
            history["train_loss_sup"].append(float(tr_m.get("train_loss_sup", 0.0)))
            history["train_loss_unsup"].append(float(tr_m.get("train_loss_unsup", 0.0)))
            history["pseudo_metric"].append(float(tr_m.get("entropy_weight_mean", tr_m.get("kept_ratio", tr_m.get("mean_rect_w", 0.0)))))
            history["val_cls_acc"].append(float(va_m.get("val_cls_acc", float("nan"))))
            history["lr"].append(float(tr_m.get("lr", opt.param_groups[0]["lr"])))

        history["val_dice"].append(float(vd))
        history["val_iou"].append(float(vi))
        history["val_bf1"].append(float(vb))

        eval_net = teacher_ref.model if (uses_teacher_eval and teacher_ref is not None) else student_ref
        if vd > best_dice:
            best_dice, best_ep = vd, ep
            atomic_torch_save({"epoch": ep, "model": eval_net.state_dict(), "val_dice": vd, "val_bf1": vb}, out_dir / "best_model.pth")
        t_state = teacher_ref.model.state_dict() if teacher_ref is not None else None
        atomic_torch_save({"epoch": ep, "model": student_ref.state_dict(), "teacher": t_state, "opt": opt.state_dict(),
                           "sched": sched.state_dict(), "best_dice": best_dice, "best_ep": best_ep, "history": history}, last_ckpt)
        atomic_write_text(json.dumps(history, indent=2), out_dir / "training_history.json")

    elapsed = time.perf_counter() - t_start
    peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0

    best_ck = torch.load(out_dir / "best_model.pth", map_location=device, weights_only=False)
    eval_model = build_model(cfg["arch"], cfg.get("features", BASE_FEATURES)).to(device)
    eval_model.load_state_dict(best_ck["model"])

    summary = {
        "run_id": cfg["run_id"], "method": method, "arch": cfg["arch"],
        "method_provenance": METHOD_PROVENANCE.get(method, "SSL baseline (matched [16,32,64,128])"),
        "params": count_params(eval_model), "seed": cfg["seed"], "label_pct": cfg["label_pct"],
        "epochs": cfg["epochs"], "best_epoch": int(best_ep), "train_time_sec": round(elapsed, 2),
        "sec_per_epoch": round(elapsed / max(cfg["epochs"] - start_ep + 1, 1), 3),
        "peak_gpu_mb": round(peak_mb, 1),
        "boundary_norm_mode": cfg.get("boundary_norm_mode", "safe_zero"),
        "boundary_padding_mode": cfg.get("boundary_padding_mode", "replicate"),
        "boundary_dice_mode": cfg.get("boundary_dice_mode", "squared"),
        "is_smoke_test": bool(cfg.get("is_smoke_test", False)),
        "is_pilot": bool(cfg.get("is_pilot", False)),
        "git_commit": cfg.get("git_commit", "unknown"),
        "dataset_split_id": cfg.get("dataset_split_id", "unknown"),
        "splits_sha256": cfg.get("splits_sha256", "unknown"),
    }
    summary.update(evaluate_and_archive(eval_model, val_loader, device, out_dir, "val", save_probs=cfg.get("save_probs", False)))
    summary.update(evaluate_and_archive(eval_model, test_loader, device, out_dir, "test", save_probs=cfg.get("save_probs", False)))
    atomic_write_text(json.dumps(summary, indent=2), out_dir / "summary.json")
    return summary


def build_stage_configs(
    stage: str,
    epochs: int = 75,
    lr: float = 1e-3,
    sobel_norm: str = "safe_zero",
    sobel_pad: str = "replicate",
    sobel_dice: str = "squared",
) -> List[Dict]:
    cfgs: List[Dict] = []
    common_bnd = {"boundary_norm_mode": sobel_norm, "boundary_padding_mode": sobel_pad, "boundary_dice_mode": sobel_dice}

    def add_sup(rid, arch, pct=10, seed=42, **kw):
        cfgs.append({"run_id": rid, "kind": "sup", "method": f"sup_{arch}", "arch": arch, "label_pct": pct, "seed": seed, "epochs": epochs, "lr": lr, **common_bnd, **kw})

    def add_ssl(rid, method, arch="unet", pct=10, seed=42, **kw):
        cfgs.append({"run_id": rid, "kind": "ssl", "method": method, "arch": arch, "label_pct": pct, "seed": seed, "epochs": epochs, "lr": lr, **common_bnd, **kw})

    if stage == "pilot":
        for fn in [
            lambda: add_sup("pilot_sup_unet_10", "unet", 10, 42, is_pilot=True),
            lambda: add_ssl("pilot_fixmatch_10", "fixmatch", "unet", 10, 42, is_pilot=True),
            lambda: add_ssl("pilot_mt_10", "mean_teacher", "unet", 10, 42, is_pilot=True),
            lambda: add_ssl("pilot_uamt_10", "uamt", "uamt_unet", 10, 42, mc_passes=4, is_pilot=True),
            lambda: add_ssl("pilot_upc_10", "upc", "unet", 10, 42, is_pilot=True),
            lambda: add_ssl("pilot_mtbassl_v2_10", "mt_ba_ssl_v2", "mt_unet", 10, 42, is_pilot=True),
        ]:
            fn()
        for c in cfgs:
            c["epochs"] = min(2, epochs)

    if stage == "priority_core":
        # Requested order: capacity-matched supervised U-Net, FixMatch, MT-BA-SSL (+ 100% ref.)
        add_sup("sup_unet_10pct_s42", "unet", 10, 42, save_probs=True)
        add_ssl("ssl_fixmatch_v2_10pct_s42", "fixmatch", "unet", 10, 42, save_probs=True)
        add_ssl("ssl_mtbassl_v2_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, save_probs=True)
        add_sup("sup_unet_100pct_s42", "unet", 100, 42, save_probs=True)

    if stage in ("sup_backbones", "all"):
        for arch in ("unet", "att_unet", "deeplabv3p", "fpn"):
            add_sup(f"sup_{arch}_10pct_s42", arch, 10, 42, save_probs=(arch in ("unet", "att_unet")))
        add_sup("sup_unet_100pct_s42", "unet", 100, 42, save_probs=True)

    if stage in ("ssl_main", "all"):
        add_ssl("ssl_pseudolabel_10pct_s42", "pseudo_label", "unet", 10, 42, save_probs=True)
        add_ssl("ssl_meanteacher_10pct_s42", "mean_teacher", "unet", 10, 42, save_probs=True)
        add_ssl("ssl_fixmatch_v2_10pct_s42", "fixmatch", "unet", 10, 42, save_probs=True)
        add_ssl("ssl_uamt_10pct_s42", "uamt", "uamt_unet", 10, 42, save_probs=True)
        add_ssl("ssl_upc_10pct_s42", "upc", "unet", 10, 42, save_probs=True)
        add_ssl("ssl_mtbassl_v2_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, save_probs=True)

    if stage in ("label_eff", "all"):
        for pct in (5, 20, 30, 50):
            add_sup(f"sup_unet_{pct:02d}pct_s42", "unet", pct, 42)
            add_ssl(f"ssl_mtbassl_v2_{pct:02d}pct_s42", "mt_ba_ssl_v2", "mt_unet", pct, 42)

    if stage in ("ablations", "all"):
        add_sup("abl_sup_mt_10pct_s42", "mt_unet", 10, 42, boundary_weight=0.0, cls_weight=0.2)
        add_ssl("abl_ssl_plain_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, weighting_mode="uniform", boundary_weight=0.0, cls_weight=0.0, cls_semi_supervised=False)
        add_ssl("abl_ssl_ent_only_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, weighting_mode="entropy_exp", boundary_weight=0.0, cls_weight=0.0, cls_semi_supervised=False)
        add_ssl("abl_ssl_bnd_only_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, weighting_mode="uniform", boundary_weight=0.3, cls_weight=0.0, cls_semi_supervised=False)
        add_ssl("abl_ssl_ent_bnd_nocls_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, weighting_mode="entropy_exp", boundary_weight=0.3, cls_weight=0.0, cls_semi_supervised=False)
        add_ssl("abl_mtbassl_nobnd_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, weighting_mode="entropy_exp", boundary_weight=0.0, cls_weight=0.2)
        add_ssl("abl_mtbassl_hardtau_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, weighting_mode="hard_tau", threshold=0.90, boundary_weight=0.3, cls_weight=0.2, save_probs=True)

    if stage in ("mechanisms", "all"):
        for wmode in ("max_prob", "entropy_linear"):
            add_ssl(f"mech_weight_{wmode}_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, weighting_mode=wmode)
        for op in ("morphological", "laplacian"):
            add_ssl(f"mech_bnd_{op}_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, boundary_operator=op)
        # Controlled validation check: legacy Sobel (legacy_eps + zero + linear) vs canonical (safe_zero + replicate + squared)
        add_ssl("mech_sobel_legacy_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42,
                boundary_norm_mode="legacy_eps", boundary_padding_mode="zero", boundary_dice_mode="linear")

    if stage in ("cls_imbalance", "all"):
        add_sup("cls_only_ce_10pct_s42", "mt_unet", 10, 42, cls_only=True, cls_loss="ce")
        add_sup("cls_mt_weighted_ce_10pct_s42", "mt_unet", 10, 42, cls_loss="weighted_ce")
        add_sup("cls_mt_focal_10pct_s42", "mt_unet", 10, 42, cls_loss="focal")
        add_ssl("cls_mtbassl_sup_cls_only_10pct_s42", "mt_ba_ssl_v2", "mt_unet", 10, 42, cls_semi_supervised=False)

    if stage in ("multiseed", "all"):
        for seed in (123, 2024):
            add_sup(f"sup_unet_10pct_s{seed}", "unet", 10, seed)
            add_ssl(f"ssl_meanteacher_10pct_s{seed}", "mean_teacher", "unet", 10, seed)
            add_ssl(f"ssl_upc_10pct_s{seed}", "upc", "unet", 10, seed)
            add_ssl(f"ssl_mtbassl_v2_10pct_s{seed}", "mt_ba_ssl_v2", "mt_unet", 10, seed)

    return cfgs


def main():
    parser = argparse.ArgumentParser(description="MT-BA-SSL Phase 2 Unified Runner")
    parser.add_argument("--stage", type=str, default="pilot",
                        choices=["pilot", "priority_core", "sup_backbones", "ssl_main", "label_eff", "ablations", "mechanisms", "cls_imbalance", "multiseed", "all"])
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--images-dir", type=Path, default=Path("images"))
    parser.add_argument("--masks-dir", type=Path, default=Path("masks"))
    parser.add_argument("--out-root", type=Path, default=Path("results/phase2_runs"))
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--sobel-norm", type=str, default="safe_zero", choices=["legacy_eps", "safe_zero", "floor_sub"])
    parser.add_argument("--sobel-pad", type=str, default="replicate", choices=["zero", "reflect", "replicate", "valid"])
    parser.add_argument("--sobel-dice", type=str, default="squared", choices=["linear", "squared"])
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run tiny 1-epoch test on the 7 demo pairs in images/ & masks/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_commit = get_git_commit()
    splits_sha = get_split_digest(args.splits_dir)
    split_id = "demo7_smoke_NOT_BENCHMARK" if args.smoke_test else f"ham10000_clean_10013_sgkf20_s42_{splits_sha}"
    print(f"[Phase2] Device={device} | Stage={args.stage} | Epochs={args.epochs} | Smoke={args.smoke_test} | Commit={git_commit} | Split={split_id}")
    print(f"[Phase2] Sobel config: norm={args.sobel_norm} | pad={args.sobel_pad} | dice={args.sobel_dice}")
    args.out_root.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        demo_ids = sorted(p.stem for p in Path(args.images_dir).glob("*.jpg"))[:7]
        meta = pd.read_csv("data/metadata/ham10000_clean_10013.csv")
        demo_df = meta[meta["image_id"].isin(demo_ids)].reset_index(drop=True)
        assert len(demo_df) >= 4, "Need at least 4 demo images for smoke test"
        lab_df = demo_df.iloc[:4].reset_index(drop=True)
        unlab_df = demo_df.iloc[:4].reset_index(drop=True)
        val_df = demo_df.iloc[4:6].reset_index(drop=True)
        test_df = demo_df.iloc[5:].reset_index(drop=True)
        common_s = {"boundary_norm_mode": args.sobel_norm, "boundary_padding_mode": args.sobel_pad, "boundary_dice_mode": args.sobel_dice}
        cfgs = [
            {"run_id": "smoke_sup_unet", "kind": "sup", "method": "sup_unet", "arch": "unet", "label_pct": 10, "seed": 42, "epochs": 1, "lr": 1e-3, "is_smoke_test": True, **common_s},
            {"run_id": "smoke_sup_mt", "kind": "sup", "method": "sup_mt_unet", "arch": "mt_unet", "label_pct": 10, "seed": 42, "epochs": 1, "lr": 1e-3, "boundary_weight": 0.3, "cls_weight": 0.2, "is_smoke_test": True, **common_s},
            {"run_id": "smoke_meanteacher", "kind": "ssl", "method": "mean_teacher", "arch": "unet", "label_pct": 10, "seed": 42, "epochs": 1, "lr": 1e-3, "is_smoke_test": True, **common_s},
            {"run_id": "smoke_fixmatch", "kind": "ssl", "method": "fixmatch", "arch": "unet", "label_pct": 10, "seed": 42, "epochs": 1, "lr": 1e-3, "is_smoke_test": True, **common_s},
            {"run_id": "smoke_uamt", "kind": "ssl", "method": "uamt", "arch": "uamt_unet", "label_pct": 10, "seed": 42, "epochs": 1, "lr": 1e-3, "mc_passes": 2, "is_smoke_test": True, **common_s},
            {"run_id": "smoke_upc", "kind": "ssl", "method": "upc", "arch": "unet", "label_pct": 10, "seed": 42, "epochs": 1, "lr": 1e-3, "is_smoke_test": True, **common_s},
            {"run_id": "smoke_mtbassl_v2", "kind": "ssl", "method": "mt_ba_ssl_v2", "arch": "mt_unet", "label_pct": 10, "seed": 42, "epochs": 1, "lr": 1e-3, "save_probs": True, "is_smoke_test": True, **common_s},
        ]
        bs = 2
        nw = 0
    else:
        val_df = pd.read_csv(args.splits_dir / "validation_split.csv")
        test_df = pd.read_csv(args.splits_dir / "test_split.csv")
        train_full_df = pd.read_csv(args.splits_dir / "train_split.csv")
        cfgs = build_stage_configs(args.stage, epochs=args.epochs, lr=args.lr,
                                   sobel_norm=args.sobel_norm, sobel_pad=args.sobel_pad, sobel_dice=args.sobel_dice)
        bs = args.batch_size
        nw = args.num_workers

    all_summaries = []
    for cfg in cfgs:
        cfg["resume"] = not args.no_resume
        cfg["git_commit"] = git_commit
        cfg["dataset_split_id"] = split_id
        cfg["splits_sha256"] = splits_sha
        cfg.setdefault("is_smoke_test", False)
        cfg.setdefault("is_pilot", args.stage == "pilot")
        out_dir = args.out_root / cfg["run_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        if cfg["resume"] and summary_path.exists():
            print(f"[SKIP completed] {cfg['run_id']}")
            all_summaries.append(json.loads(summary_path.read_text()))
            continue

        seed_everything(cfg["seed"])
        if not args.smoke_test:
            pct = cfg["label_pct"]
            if pct == 100:
                lab_df = train_full_df
                unlab_df = train_full_df
            else:
                lab_df = pd.read_csv(args.splits_dir / f"labeled_split_{pct:02d}.csv")
                unlab_df = pd.read_csv(args.splits_dir / f"unlabeled_{100 - pct:02d}.csv")

        counts = np.array([(lab_df["class"].str.upper() == c).sum() for c in CLASS_NAMES])
        cfg["class_weights"] = compute_class_weights(counts, mode="effective_num").tolist()
        atomic_write_text(json.dumps(cfg, indent=2), out_dir / "run_config.json")

        lab_loader = DataLoader(Phase2Dataset(lab_df, args.images_dir, args.masks_dir, "labeled", args.img_size),
                                batch_size=min(bs, len(lab_df)), shuffle=True, num_workers=nw, drop_last=len(lab_df) > bs)
        unlab_loader = DataLoader(Phase2Dataset(unlab_df, args.images_dir, None, "unlabeled_ssl", args.img_size),
                                  batch_size=min(bs, len(unlab_df)), shuffle=True, num_workers=nw, drop_last=len(unlab_df) > bs)
        val_loader = DataLoader(Phase2Dataset(val_df, args.images_dir, args.masks_dir, "eval", args.img_size),
                                batch_size=min(bs, len(val_df)), shuffle=False, num_workers=nw)
        test_loader = DataLoader(Phase2Dataset(test_df, args.images_dir, args.masks_dir, "eval", args.img_size),
                                 batch_size=min(bs, len(test_df)), shuffle=False, num_workers=nw)

        print(f"[RUN] {cfg['run_id']} ({cfg['method']}, {cfg['arch']}, pct={cfg['label_pct']}, seed={cfg['seed']})")
        if cfg["kind"] == "sup":
            s = train_supervised_run(cfg, lab_loader, val_loader, test_loader, out_dir, device)
        else:
            s = train_ssl_run(cfg, lab_loader, unlab_loader, val_loader, test_loader, out_dir, device)
        all_summaries.append(s)
        print(f"  -> val_dice={s['val_dice']:.4f} | val_bf1={s['val_bf1_2px']:.4f} | test_dice={s['test_dice']:.4f} | test_bf1={s['test_bf1_2px']:.4f} | {s['sec_per_epoch']:.2f}s/ep")

    master_df = pd.DataFrame(all_summaries)
    atomic_write_text(master_df.to_csv(index=False), args.out_root / f"stage_{args.stage}_summary.csv")
    print(f"[DONE] Saved {len(all_summaries)} run summaries to {args.out_root / f'stage_{args.stage}_summary.csv'}")


if __name__ == "__main__":
    main()
