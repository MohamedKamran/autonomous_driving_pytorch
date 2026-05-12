"""
metrics.py — Evaluation metrics for the Autonomous Driving System.

  • mAP@0.5 / mAP@0.75   (COCO-style, per-class + overall)
  • Segmentation IoU      (binary, mean over classes)
  • Depth: AbsRel, SqRel, RMSE, δ<1.25 / 1.25² / 1.25³
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


# ─── Detection: mAP helpers ──────────────────────────────────────────────────

def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (M,4) and (N,4) xyxy boxes → (M,N)."""
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union  = area_a[:, None] + area_b[None, :] - inter + 1e-8
    return inter / union


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute AP using 11-point interpolation (VOC) or area under P-R curve."""
    recalls    = np.concatenate([[0.0], recalls, [1.0]])
    precisions = np.concatenate([[1.0], precisions, [0.0]])
    # Make precision monotonically decreasing
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    ap = np.sum((recalls[1:] - recalls[:-1]) * precisions[1:])
    return float(ap)


class DetectionMetrics:
    """Accumulates predictions and GTs; computes mAP@iou_thresh."""

    def __init__(self, num_classes: int, iou_thresh: float = 0.5):
        self.num_classes = num_classes
        self.iou_thresh  = iou_thresh
        self.preds: list[dict] = []   # {boxes, scores, labels}
        self.gts:   list[dict] = []   # {boxes, labels}

    def reset(self):
        self.preds.clear()
        self.gts.clear()

    def update(self, preds: list[dict], gts: list[dict]):
        """
        preds[i]: {"boxes": np.ndarray (M,4), "scores": (M,), "labels": (M,)}
        gts[i]  : {"boxes": np.ndarray (N,4), "labels": (N,)}
        """
        self.preds.extend(preds)
        self.gts.extend(gts)

    def compute(self) -> dict[str, float]:
        """Returns mAP and per-class AP."""
        aps = {}
        for cls in range(self.num_classes):
            tp_list, fp_list, scores_list = [], [], []
            n_gt = 0
            for pred, gt in zip(self.preds, self.gts):
                gt_mask  = gt["labels"] == cls
                pred_mask = pred["labels"] == cls
                gt_boxes   = gt["boxes"][gt_mask]
                pred_boxes = pred["boxes"][pred_mask]
                pred_scores= pred["scores"][pred_mask]
                n_gt      += gt_boxes.shape[0]

                if pred_boxes.shape[0] == 0:
                    continue

                # Sort by score descending
                order = np.argsort(-pred_scores)
                pred_boxes   = pred_boxes[order]
                pred_scores  = pred_scores[order]

                matched = np.zeros(gt_boxes.shape[0], dtype=bool)
                for pb in pred_boxes:
                    if gt_boxes.shape[0] == 0:
                        fp_list.append(1); tp_list.append(0)
                        continue
                    iou = box_iou(pb[None], gt_boxes)[0]
                    best = iou.argmax()
                    if iou[best] >= self.iou_thresh and not matched[best]:
                        tp_list.append(1); fp_list.append(0)
                        matched[best] = True
                    else:
                        tp_list.append(0); fp_list.append(1)
                scores_list.extend(pred_scores.tolist())

            if n_gt == 0:
                aps[cls] = 0.0
                continue
            if not tp_list:
                aps[cls] = 0.0
                continue

            tp = np.array(tp_list, dtype=float)
            fp = np.array(fp_list, dtype=float)
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recall    = tp_cum / (n_gt + 1e-8)
            precision = tp_cum / (tp_cum + fp_cum + 1e-8)
            aps[cls]  = compute_ap(recall, precision)

        mAP = float(np.mean(list(aps.values())))
        return {"mAP": mAP, **{f"AP_cls{c}": v for c, v in aps.items()}}


# ─── Segmentation: mean IoU ───────────────────────────────────────────────────

class SegmentationMetrics:
    """Binary or multi-class IoU tracker."""

    def __init__(self, num_classes: int = 2):
        self.num_classes = num_classes
        self.intersection = np.zeros(num_classes)
        self.union        = np.zeros(num_classes)

    def reset(self):
        self.intersection[:] = 0
        self.union[:]        = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """
        pred   : (B, C, H, W) logits  OR (B, H, W) int labels
        target : (B, H, W) int labels
        """
        if pred.dim() == 4:
            pred = pred.argmax(1)
        pred   = pred.cpu().numpy().astype(int).ravel()
        target = target.cpu().numpy().astype(int).ravel()
        for cls in range(self.num_classes):
            pm = pred   == cls
            gm = target == cls
            self.intersection[cls] += (pm & gm).sum()
            self.union[cls]        += (pm | gm).sum()

    def compute(self) -> dict[str, float]:
        iou = self.intersection / (self.union + 1e-8)
        return {"mIoU": float(iou.mean()), **{f"IoU_cls{c}": float(v)
                                               for c, v in enumerate(iou)}}


# ─── Depth: AbsRel, SqRel, RMSE, δ ───────────────────────────────────────────

class DepthMetrics:
    """Standard monocular depth evaluation metrics."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._abs_rel = []
        self._sq_rel  = []
        self._rmse    = []
        self._delta1  = []
        self._delta2  = []
        self._delta3  = []

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """
        pred, target : (B, 1, H, W) or (B, H, W), values in [0,1].
        We cap very small values to avoid log(0).
        """
        pred   = pred.squeeze(1).cpu().numpy().astype(np.float64).ravel()
        target = target.squeeze(1).cpu().numpy().astype(np.float64).ravel()

        # Filter valid (target > 0)
        valid  = target > 1e-6
        pred, target = pred[valid], target[valid]
        pred   = np.clip(pred, 1e-6, None)

        # Align scale (median ratio)
        scale  = np.median(target) / (np.median(pred) + 1e-8)
        pred   = pred * scale

        thresh = np.maximum(target / pred, pred / target)
        self._delta1.append((thresh < 1.25  ).mean())
        self._delta2.append((thresh < 1.25**2).mean())
        self._delta3.append((thresh < 1.25**3).mean())

        diff = pred - target
        self._abs_rel.append((np.abs(diff) / (target + 1e-8)).mean())
        self._sq_rel.append( ((diff ** 2)  / (target + 1e-8)).mean())
        self._rmse.append(   np.sqrt((diff ** 2).mean()))

    def compute(self) -> dict[str, float]:
        def m(lst): return float(np.mean(lst)) if lst else 0.0
        return {
            "AbsRel":  m(self._abs_rel),
            "SqRel":   m(self._sq_rel),
            "RMSE":    m(self._rmse),
            "delta_1": m(self._delta1),
            "delta_2": m(self._delta2),
            "delta_3": m(self._delta3),
        }
