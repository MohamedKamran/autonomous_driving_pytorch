"""
train.py — Full training loop for the Autonomous Driving System.

Features (per slides):
  • AdamW + cosine decay  lr=1e-3 → 1e-6
  • GradNorm dynamic loss balancing  [+4.1% joint metric]
  • Early stopping (patience=8)
  • Per-epoch mAP / IoU / depth metric evaluation
  • CSV training log  (W&B-compatible columns)
  • Checkpoint saving (best val loss)

Usage:
    python train.py                        # full run
    python train.py --epochs 3 --max_train 200 --max_val 50   # quick smoke test
"""

import os, sys, time, argparse, csv, random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ── local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
import config
from model   import AutonomousDrivingNet
from losses  import MultiTaskLoss
from metrics import DetectionMetrics, SegmentationMetrics, DepthMetrics
from dataset import get_dataloaders


# ─── Reproducibility ─────────────────────────────────────────────────────────
def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── FCOS decode (inference only) ────────────────────────────────────────────

def decode_predictions(det_preds, score_thresh=0.3, strides=(8, 16, 32)):
    """
    Convert raw FCOS head outputs into boxes + scores for metric computation.
    Returns list of dicts per image in the batch.
    """
    B = det_preds[0][0].shape[0]
    all_boxes   = [[] for _ in range(B)]
    all_scores  = [[] for _ in range(B)]
    all_labels  = [[] for _ in range(B)]

    for scale_idx, (cls_p, reg_p, ctr_p) in enumerate(det_preds):
        stride = strides[scale_idx]
        _, C, H, W = cls_p.shape

        # Grid
        ys = torch.arange(H, device=cls_p.device, dtype=torch.float32) * stride
        xs = torch.arange(W, device=cls_p.device, dtype=torch.float32) * stride
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gx = gx.reshape(-1)
        gy = gy.reshape(-1)

        cls_scores = torch.sigmoid(cls_p) * torch.sigmoid(ctr_p)  # (B,C,H,W)
        cls_scores = cls_scores.reshape(B, C, -1).permute(0, 2, 1)  # (B,HW,C)
        reg        = reg_p.reshape(B, 4, -1).permute(0, 2, 1)       # (B,HW,4)

        for b in range(B):
            max_scores, max_cls = cls_scores[b].max(-1)  # (HW,)
            keep = max_scores > score_thresh
            if not keep.any():
                continue

            kx = gx[keep]; ky = gy[keep]
            kr = reg[b][keep]
            x1 = kx - kr[:, 0]; y1 = ky - kr[:, 1]
            x2 = kx + kr[:, 2]; y2 = ky + kr[:, 3]
            boxes  = torch.stack([x1, y1, x2, y2], -1).cpu().numpy()
            scores = max_scores[keep].cpu().numpy()
            labels = max_cls[keep].cpu().numpy()

            all_boxes[b].append(boxes)
            all_scores[b].append(scores)
            all_labels[b].append(labels)

    results = []
    for b in range(B):
        if all_boxes[b]:
            results.append({
                "boxes":  np.concatenate(all_boxes[b], 0),
                "scores": np.concatenate(all_scores[b], 0),
                "labels": np.concatenate(all_labels[b], 0).astype(int),
            })
        else:
            results.append({
                "boxes":  np.zeros((0, 4)),
                "scores": np.zeros((0,)),
                "labels": np.zeros((0,), dtype=int),
            })
    return results


def targets_to_numpy(targets):
    return [
        {
            "boxes":  t["boxes"].cpu().numpy(),
            "labels": t["labels"].cpu().numpy().astype(int),
        }
        for t in targets
    ]


# ─── GradNorm dynamic weight updater ─────────────────────────────────────────

class GradNorm:
    """
    Simplified GradNorm (Zhao et al., 2018).
    Adjusts loss weights so each task's gradient norm grows
    proportionally to its relative training rate.
    """
    def __init__(self, model: torch.nn.Module,
                 task_names: list[str],
                 alpha: float = 0.16,
                 lr: float = 1e-3):
        self.model      = model
        self.task_names = task_names
        self.alpha      = alpha
        # Learnable loss weights (log-parameterised for positivity)
        self.log_weights = {
            t: torch.zeros(1, requires_grad=True, device=config.DEVICE)
            for t in task_names
        }
        self.opt = AdamW(list(self.log_weights.values()), lr=lr)
        self.L0: dict[str, float] = {}   # initial losses per task

    def weights(self) -> dict[str, float]:
        return {t: self.log_weights[t].exp().item() for t in self.task_names}

    def step(self, task_losses: dict[str, torch.Tensor]):
        """Call once per batch to update GradNorm weights."""
        if not self.L0:
            self.L0 = {t: task_losses[t].item() for t in self.task_names}
            return

        # Compute gradient norms per task
        shared_params = list(self.model.backbone.parameters())
        norms = {}
        for t in self.task_names:
            w   = self.log_weights[t].exp()
            grads = torch.autograd.grad(
                w * task_losses[t], shared_params,
                retain_graph=True, allow_unused=True
            )
            grads = [g for g in grads if g is not None]
            if grads:
                norms[t] = torch.stack([g.norm() for g in grads]).mean()
            else:
                norms[t] = torch.tensor(0.0, device=config.DEVICE)

        mean_norm = torch.stack(list(norms.values())).mean().detach()

        # GradNorm loss
        gn_loss = torch.tensor(0.0, device=config.DEVICE)
        for t in self.task_names:
            loss_ratio = task_losses[t].item() / (self.L0[t] + 1e-8)
            target_norm = mean_norm * (loss_ratio ** self.alpha)
            gn_loss = gn_loss + F.l1_loss(norms[t], target_norm.detach())

        self.opt.zero_grad()
        gn_loss.backward(retain_graph=True)
        self.opt.step()

        # Renormalise so weights sum to num_tasks
        total = sum(self.log_weights[t].exp().item() for t in self.task_names)
        scale = len(self.task_names) / (total + 1e-8)
        with torch.no_grad():
            for t in self.task_names:
                self.log_weights[t] -= np.log(scale)


# ─── Training one epoch ───────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, gradnorm,
                    device, epoch):
    model.train()
    total_loss = det_l = seg_l = dep_l = 0.0

    pbar = tqdm(loader, desc=f"Epoch {epoch:02d} [Train]", leave=False)
    for images, targets in pbar:
        images = images.to(device)

        optimizer.zero_grad()
        det_preds, seg_logits, depth_pred = model(images)

        # ── Dynamic weights from GradNorm ──
        gn_w = gradnorm.weights()
        criterion.lambda_det   = gn_w["det"]
        criterion.lambda_seg   = gn_w["seg"]
        criterion.lambda_depth = gn_w["depth"]

        losses = criterion(det_preds, seg_logits, depth_pred, targets)

        task_losses = {
            "det":   losses["det_loss"],
            "seg":   losses["seg_loss"],
            "depth": losses["depth_loss"],
        }
        losses["total"].backward(retain_graph=True)
        gradnorm.step(task_losses)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        bs = images.size(0)
        total_loss += losses["total"].item() * bs
        det_l      += losses["det_loss"].item() * bs
        seg_l      += losses["seg_loss"].item() * bs
        dep_l      += losses["depth_loss"].item() * bs

        pbar.set_postfix({
            "loss": f"{losses['total'].item():.3f}",
            "det":  f"{losses['det_loss'].item():.3f}",
            "seg":  f"{losses['seg_loss'].item():.3f}",
            "dep":  f"{losses['depth_loss'].item():.3f}",
        })

    N = len(loader.dataset)
    return {
        "train/loss":       total_loss / N,
        "train/det_loss":   det_l / N,
        "train/seg_loss":   seg_l / N,
        "train/depth_loss": dep_l / N,
    }


# ─── Validation one epoch ─────────────────────────────────────────────────────

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = det_l = seg_l = dep_l = 0.0

    det_metrics = DetectionMetrics(config.NUM_CLASSES, iou_thresh=0.5)
    seg_metrics = SegmentationMetrics(num_classes=2)
    dep_metrics = DepthMetrics()

    pbar = tqdm(loader, desc="            [Val]  ", leave=False)
    for images, targets in pbar:
        images = images.to(device)
        det_preds, seg_logits, depth_pred = model(images)
        losses = criterion(det_preds, seg_logits, depth_pred, targets)

        bs = images.size(0)
        total_loss += losses["total"].item() * bs
        det_l      += losses["det_loss"].item() * bs
        seg_l      += losses["seg_loss"].item() * bs
        dep_l      += losses["depth_loss"].item() * bs

        # Detection metrics
        preds_np = decode_predictions(det_preds)
        gts_np   = targets_to_numpy(targets)
        det_metrics.update(preds_np, gts_np)

        # Segmentation metrics
        seg_targets = torch.stack([t["seg_mask"] for t in targets]).to(device)
        seg_up = F.interpolate(seg_logits, size=seg_targets.shape[-2:],
                                mode="bilinear", align_corners=False)
        seg_metrics.update(seg_up, seg_targets)

        # Depth metrics
        depth_targets = torch.stack([t["depth_map"] for t in targets]).to(device)
        depth_up = F.interpolate(depth_pred, size=depth_targets.shape[-2:],
                                  mode="bilinear", align_corners=False)
        dep_metrics.update(depth_up, depth_targets)

    N = len(loader.dataset)
    row: dict[str, float] = {
        "val/loss":       total_loss / N,
        "val/det_loss":   det_l / N,
        "val/seg_loss":   seg_l / N,
        "val/depth_loss": dep_l / N,
    }
    row.update({f"val/det/{k}": v for k, v in det_metrics.compute().items()})
    row.update({f"val/seg/{k}": v for k, v in seg_metrics.compute().items()})
    row.update({f"val/dep/{k}": v for k, v in dep_metrics.compute().items()})
    return row


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Autonomous Driving Network")
    p.add_argument("--epochs",    type=int, default=config.EPOCHS)
    p.add_argument("--max_train", type=int, default=None,
                   help="Cap training samples (for quick tests)")
    p.add_argument("--max_val",   type=int, default=None)
    p.add_argument("--no_gradnorm", action="store_true",
                   help="Disable GradNorm (use fixed λ weights)")
    p.add_argument("--resume",    type=str, default=None,
                   help="Path to checkpoint to resume from")
    return p.parse_args()


def main():
    args    = parse_args()
    set_seed(config.SEED)

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR,        exist_ok=True)

    device  = torch.device(config.DEVICE)
    print(f"[Train] Device: {device}")

    # ── Dataloaders ───────────────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders(args.max_train, args.max_val)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = AutonomousDrivingNet().to(device)
    print(f"[Train] Parameters: {model.num_parameters():,}")

    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch   = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"[Train] Resumed from epoch {start_epoch - 1}")

    # ── Optimiser + Scheduler ─────────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=config.LR_INIT,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=config.LR_MIN
    )

    criterion = MultiTaskLoss()
    gradnorm  = GradNorm(model, ["det", "seg", "depth"])

    # ── CSV logger ────────────────────────────────────────────────────────────
    log_path = os.path.join(config.LOG_DIR, "train_log.csv")
    log_file = open(log_path, "w", newline="")
    writer   = None   # initialised after first row

    # ── Early stopping ────────────────────────────────────────────────────────
    no_improve  = 0
    patience    = config.EARLY_STOP_PAT

    print(f"\n[Train] Starting training for {args.epochs} epochs …\n")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, gradnorm, device, epoch
        )
        val_metrics = validate(model, val_loader, criterion, device)

        scheduler.step()

        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "lr":    scheduler.get_last_lr()[0],
            "time_s": round(elapsed, 1),
            **train_metrics,
            **val_metrics,
        }

        # ── Log to CSV ─────────────────────────────────────────────────────
        if writer is None:
            writer = csv.DictWriter(log_file, fieldnames=list(row.keys()))
            writer.writeheader()
        writer.writerow(row)
        log_file.flush()

        # ── Console summary ────────────────────────────────────────────────
        gn_w = gradnorm.weights()
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"lr={row['lr']:.2e} | "
            f"train_loss={train_metrics['train/loss']:.4f} | "
            f"val_loss={val_metrics['val/loss']:.4f} | "
            f"mAP@.5={val_metrics.get('val/det/mAP', 0):.4f} | "
            f"mIoU={val_metrics.get('val/seg/mIoU', 0):.4f} | "
            f"AbsRel={val_metrics.get('val/dep/AbsRel', 0):.4f} | "
            f"GradNorm_w=[{gn_w['det']:.2f},{gn_w['seg']:.2f},{gn_w['depth']:.2f}] | "
            f"time={elapsed:.1f}s"
        )

        # ── Checkpoint (best val loss) ─────────────────────────────────────
        val_loss = val_metrics["val/loss"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve    = 0
            ckpt_path     = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
            torch.save({
                "epoch":          epoch,
                "model_state":    model.state_dict(),
                "optimizer_state":optimizer.state_dict(),
                "best_val_loss":  best_val_loss,
                "config":         vars(config),
            }, ckpt_path)
            print(f"  ✓ New best saved → {ckpt_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n[Train] Early stopping triggered at epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
                break

        # ── Last-epoch checkpoint ──────────────────────────────────────────
        torch.save({
            "epoch":          epoch,
            "model_state":    model.state_dict(),
            "optimizer_state":optimizer.state_dict(),
            "best_val_loss":  best_val_loss,
        }, os.path.join(config.CHECKPOINT_DIR, "last_model.pt"))

    log_file.close()
    print(f"\n[Train] Done! Log saved to {log_path}")
    print(f"[Train] Best val loss: {best_val_loss:.5f}")


if __name__ == "__main__":
    main()
