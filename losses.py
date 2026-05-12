"""
losses.py — Multi-task loss functions for the Autonomous Driving System.

Per the slides:
  • Focal Loss (γ=2.0)  for detection class imbalance  [+8.4% cyclist mAP]
  • GradNorm dynamic balancing between task losses     [+4.1% joint metric]
  • Scale-invariant depth loss (AbsRel proxy)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import config


# ─── Focal Loss ──────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Sigmoid focal loss for multi-label classification.
    FL(p_t) = -α_t (1 - p_t)^γ log(p_t)
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (N, C) raw scores
        targets : (N, C) binary 0/1
        """
        p      = torch.sigmoid(logits)
        p_t    = p * targets + (1 - p) * (1 - targets)
        bce    = F.binary_cross_entropy_with_logits(
                     logits, targets.float(), reduction="none")
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        fl     = alpha_t * (1 - p_t) ** self.gamma * bce
        return fl.mean()


# ─── GIoU Loss ───────────────────────────────────────────────────────────────

def giou_loss(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    """
    Generalised IoU loss between two sets of boxes (xyxy format).
    pred_boxes, gt_boxes: (N, 4)
    """
    if pred_boxes.numel() == 0:
        return pred_boxes.sum() * 0.0

    x1 = torch.max(pred_boxes[:, 0], gt_boxes[:, 0])
    y1 = torch.max(pred_boxes[:, 1], gt_boxes[:, 1])
    x2 = torch.min(pred_boxes[:, 2], gt_boxes[:, 2])
    y2 = torch.min(pred_boxes[:, 3], gt_boxes[:, 3])

    inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(0) * \
             (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(0)
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(0) * \
             (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(0)
    union  = area_p + area_g - inter + 1e-8

    # Enclosing box
    cx1 = torch.min(pred_boxes[:, 0], gt_boxes[:, 0])
    cy1 = torch.min(pred_boxes[:, 1], gt_boxes[:, 1])
    cx2 = torch.max(pred_boxes[:, 2], gt_boxes[:, 2])
    cy2 = torch.max(pred_boxes[:, 3], gt_boxes[:, 3])
    enclosing = (cx2 - cx1).clamp(0) * (cy2 - cy1).clamp(0) + 1e-8

    iou  = inter / union
    giou = iou - (enclosing - union) / enclosing
    return (1 - giou).mean()


# ─── Scale-Invariant Depth Loss ───────────────────────────────────────────────

def scale_invariant_depth_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lam: float = 0.5,
) -> torch.Tensor:
    """
    Scale-invariant log loss (Eigen et al., 2014) — AbsRel proxy.
    pred, target : (B, 1, H, W), values in [0,1]
    """
    pred   = pred.clamp(1e-6, 1.0)
    target = target.clamp(1e-6, 1.0)

    d      = torch.log(pred) - torch.log(target)
    n      = d.numel()
    loss   = (d**2).mean() - lam * (d.sum()**2) / (n**2)
    return loss


# ─── Centerness Loss ─────────────────────────────────────────────────────────

def centerness_loss(pred_ctr: torch.Tensor, gt_ctr: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(pred_ctr, gt_ctr)


# ─── FCOS Target Assignment ───────────────────────────────────────────────────

def fcos_assign_targets(
    cls_preds: list[torch.Tensor],
    reg_preds: list[torch.Tensor],
    ctr_preds: list[torch.Tensor],
    targets:   list[dict],
    strides:   list[int] = (8, 16, 32),
):
    """
    Simplified FCOS target assignment (point-in-box, regress LTRB).
    Returns total det loss (focal + giou + centerness).
    """
    focal_fn = FocalLoss(gamma=2.0)
    B = len(targets)
    total_loss = torch.tensor(0.0, device=cls_preds[0].device)

    for scale_idx, (cls_p, reg_p, ctr_p) in enumerate(
            zip(cls_preds, reg_preds, ctr_preds)):
        stride  = strides[scale_idx]
        _, C, H, W = cls_p.shape

        # Build grid of anchor points
        ys = torch.arange(H, device=cls_p.device, dtype=torch.float32) * stride
        xs = torch.arange(W, device=cls_p.device, dtype=torch.float32) * stride
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")   # (H, W)

        for b in range(B):
            boxes  = targets[b]["boxes"].to(cls_p.device)   # (N, 4) xyxy
            labels = targets[b]["labels"].to(cls_p.device)  # (N,)

            if boxes.shape[0] == 0:
                # No GT: all background
                cls_tgt = torch.zeros(C, H, W, device=cls_p.device)
                total_loss = total_loss + focal_fn(cls_p[b], cls_tgt)
                continue

            # Expand: (H, W, 1) vs (1, 1, N)
            px = gx.unsqueeze(-1)  # (H, W, 1)
            py = gy.unsqueeze(-1)

            l = px - boxes[:, 0].view(1, 1, -1)
            t = py - boxes[:, 1].view(1, 1, -1)
            r = boxes[:, 2].view(1, 1, -1) - px
            d = boxes[:, 3].view(1, 1, -1) - py

            inside = (l > 0) & (t > 0) & (r > 0) & (d > 0)   # (H, W, N)

            # Assign each point to the smallest GT box it's inside
            area  = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            area  = area.view(1, 1, -1).expand(H, W, -1)
            area[~inside] = float("inf")
            min_area, gt_idx = area.min(-1)     # (H, W)
            pos_mask = min_area < float("inf")  # (H, W)

            # Classification target
            cls_tgt = torch.zeros(H, W, C, device=cls_p.device)
            if pos_mask.any():
                assigned_labels = labels[gt_idx[pos_mask]]
                # One-hot
                oh = F.one_hot(assigned_labels, num_classes=C).float()
                cls_tgt[pos_mask] = oh
            cls_tgt = cls_tgt.permute(2, 0, 1)   # (C, H, W)
            total_loss = total_loss + focal_fn(cls_p[b], cls_tgt)

            # Regression + centerness on positive points
            if pos_mask.any():
                pos_boxes = boxes[gt_idx[pos_mask]]   # (P, 4)
                pred_reg_pos = reg_p[b, :, pos_mask].T  # (P, 4)
                # Convert LTRB to xyxy from anchor point
                py_pos = gy[pos_mask]
                px_pos = gx[pos_mask]
                pred_x1 = px_pos - pred_reg_pos[:, 0]
                pred_y1 = py_pos - pred_reg_pos[:, 1]
                pred_x2 = px_pos + pred_reg_pos[:, 2]
                pred_y2 = py_pos + pred_reg_pos[:, 3]
                pred_xyxy = torch.stack([pred_x1, pred_y1, pred_x2, pred_y2], -1)
                total_loss = total_loss + giou_loss(pred_xyxy, pos_boxes)

                # Centerness: sqrt(min(l,r)/max(l,r) * min(t,d)/max(t,d))
                lp = px_pos - pos_boxes[:, 0]; rp = pos_boxes[:, 2] - px_pos
                tp = py_pos - pos_boxes[:, 1]; dp = pos_boxes[:, 3] - py_pos
                ctr_tgt = torch.sqrt(
                    (lp.clamp(0) * rp.clamp(0)) /
                    (torch.max(lp, rp).clamp(1e-8) * torch.max(lp, rp).clamp(1e-8)) *
                    (tp.clamp(0) * dp.clamp(0)) /
                    (torch.max(tp, dp).clamp(1e-8) * torch.max(tp, dp).clamp(1e-8))
                ).clamp(0, 1)
                pred_ctr_pos = ctr_p[b, 0, pos_mask]
                total_loss = total_loss + F.binary_cross_entropy_with_logits(
                    pred_ctr_pos, ctr_tgt)

    return total_loss / (B * len(strides) + 1e-8)


# ─── Combined Multi-Task Loss ─────────────────────────────────────────────────

class MultiTaskLoss(nn.Module):
    """
    Combines detection, segmentation, and depth losses.
    Uses GradNorm-inspired fixed λ weighting (dynamic version is in gradnorm.py).

    det_loss   = Focal + GIoU + Centerness
    seg_loss   = CrossEntropy (binary lane)
    depth_loss = Scale-invariant log
    """

    def __init__(
        self,
        lambda_det:   float = config.LAMBDA_DET,
        lambda_seg:   float = config.LAMBDA_SEG,
        lambda_depth: float = config.LAMBDA_DEPTH,
    ):
        super().__init__()
        self.lambda_det   = lambda_det
        self.lambda_seg   = lambda_seg
        self.lambda_depth = lambda_depth
        self.seg_ce       = nn.CrossEntropyLoss()

    def forward(
        self,
        det_preds:   list,
        seg_logits:  torch.Tensor,
        depth_pred:  torch.Tensor,
        targets:     list[dict],
    ) -> dict[str, torch.Tensor]:

        # ── Detection loss ───────────────────────────────────────────────────
        cls_preds = [p[0] for p in det_preds]
        reg_preds = [p[1] for p in det_preds]
        ctr_preds = [p[2] for p in det_preds]
        det_loss  = fcos_assign_targets(cls_preds, reg_preds, ctr_preds, targets)

        # ── Segmentation loss ────────────────────────────────────────────────
        seg_targets = torch.stack([t["seg_mask"] for t in targets]).to(seg_logits.device)
        seg_up      = F.interpolate(seg_logits, size=seg_targets.shape[-2:],
                                     mode="bilinear", align_corners=False)
        seg_loss    = self.seg_ce(seg_up, seg_targets)

        # ── Depth loss ───────────────────────────────────────────────────────
        depth_targets = torch.stack([t["depth_map"] for t in targets]).to(depth_pred.device)
        depth_up      = F.interpolate(depth_pred, size=depth_targets.shape[-2:],
                                       mode="bilinear", align_corners=False)
        depth_loss    = scale_invariant_depth_loss(depth_up, depth_targets)

        # ── Weighted total ───────────────────────────────────────────────────
        total = (self.lambda_det   * det_loss +
                 self.lambda_seg   * seg_loss +
                 self.lambda_depth * depth_loss)

        return {
            "total":      total,
            "det_loss":   det_loss.detach(),
            "seg_loss":   seg_loss.detach(),
            "depth_loss": depth_loss.detach(),
        }
