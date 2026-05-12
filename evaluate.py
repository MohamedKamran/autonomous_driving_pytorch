"""
evaluate.py — Run inference + produce evaluation report & visualisations.

Usage:
    python evaluate.py                         # uses last_model.pt
    python evaluate.py --checkpoint best_model.pt --max_samples 200
    python evaluate.py --image path/to/img.jpg  # single-image demo
"""

import os, sys, argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import config
from model   import AutonomousDrivingNet
from metrics import DetectionMetrics, SegmentationMetrics, DepthMetrics
from dataset import KITTIMultiTaskDataset, collate_fn, build_val_transforms
from train   import decode_predictions, targets_to_numpy

from torch.utils.data import DataLoader


CLASS_COLORS = {0: "red", 1: "lime", 2: "cyan"}  # Car, Ped, Cyclist
CLASS_NAMES  = config.CLASS_NAMES


# ─── Visualise one sample ─────────────────────────────────────────────────────

def visualise_sample(
    image_tensor: torch.Tensor,       # (3, H, W)  normalised
    target:       dict,
    pred_det:     dict,
    pred_seg:     torch.Tensor,       # (2, H, W)
    pred_depth:   torch.Tensor,       # (1, H, W)
    save_path:    str,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
):
    """Four-panel visualisation: image+GT, image+pred, seg, depth."""
    # Denormalise
    img = image_tensor.clone()
    for c, (m, s) in enumerate(zip(mean, std)):
        img[c] = img[c] * s + m
    img_np = img.permute(1, 2, 0).clamp(0, 1).numpy()

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    # Panel 1 — GT boxes
    axes[0].imshow(img_np)
    axes[0].set_title("Ground-Truth Boxes", fontweight="bold")
    for box, lbl in zip(target["boxes"].numpy(), target["labels"].numpy()):
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                   linewidth=2, edgecolor=CLASS_COLORS.get(int(lbl), "white"),
                                   facecolor="none")
        axes[0].add_patch(rect)
        axes[0].text(x1, y1 - 3, CLASS_NAMES[min(int(lbl), len(CLASS_NAMES)-1)],
                     color=CLASS_COLORS.get(int(lbl), "white"), fontsize=7,
                     bbox=dict(facecolor="black", alpha=0.4, pad=1))
    axes[0].axis("off")

    # Panel 2 — Predicted boxes
    axes[1].imshow(img_np)
    axes[1].set_title("Predicted Detections", fontweight="bold")
    for box, score, lbl in zip(pred_det["boxes"], pred_det["scores"], pred_det["labels"]):
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                   linewidth=2, edgecolor=CLASS_COLORS.get(int(lbl), "white"),
                                   facecolor="none")
        axes[1].add_patch(rect)
        axes[1].text(x1, y1 - 3,
                     f"{CLASS_NAMES[min(int(lbl), len(CLASS_NAMES)-1)]} {score:.2f}",
                     color=CLASS_COLORS.get(int(lbl), "white"), fontsize=7,
                     bbox=dict(facecolor="black", alpha=0.4, pad=1))
    axes[1].axis("off")

    # Panel 3 — Segmentation mask overlay
    axes[2].imshow(img_np)
    seg_pred  = pred_seg.argmax(0).numpy()   # (H, W)
    seg_resized = np.array(Image.fromarray(seg_pred.astype(np.uint8))
                           .resize((img_np.shape[1], img_np.shape[0]),
                                   resample=Image.NEAREST))
    overlay = np.zeros((*seg_resized.shape, 4))
    overlay[seg_resized == 1] = [1, 1, 0, 0.45]   # yellow lane
    axes[2].imshow(overlay)
    axes[2].set_title("Lane Segmentation", fontweight="bold")
    axes[2].axis("off")

    # Panel 4 — Depth map
    depth_np = pred_depth.squeeze(0).numpy()
    depth_resized = np.array(Image.fromarray((depth_np * 255).astype(np.uint8))
                             .resize((img_np.shape[1], img_np.shape[0]),
                                     resample=Image.BILINEAR))
    im = axes[3].imshow(depth_resized, cmap="inferno")
    axes[3].set_title("Depth Estimation", fontweight="bold")
    axes[3].axis("off")
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    plt.suptitle("Autonomous Driving System — Multi-Task Output", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Vis] Saved → {save_path}")


# ─── Evaluation loop ─────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, vis_dir, num_vis=6):
    model.eval()
    det_metrics = DetectionMetrics(config.NUM_CLASSES, iou_thresh=0.5)
    seg_metrics = SegmentationMetrics(num_classes=2)
    dep_metrics = DepthMetrics()

    vis_count = 0
    os.makedirs(vis_dir, exist_ok=True)

    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device)
        det_preds_raw, seg_logits, depth_pred = model(images)

        # --- Detection metrics ---
        preds_np = decode_predictions(det_preds_raw)
        gts_np   = targets_to_numpy(targets)
        det_metrics.update(preds_np, gts_np)

        # --- Segmentation ---
        seg_targets = torch.stack([t["seg_mask"] for t in targets]).to(device)
        seg_up = F.interpolate(seg_logits, size=seg_targets.shape[-2:],
                                mode="bilinear", align_corners=False)
        seg_metrics.update(seg_up, seg_targets)

        # --- Depth ---
        depth_targets = torch.stack([t["depth_map"] for t in targets]).to(device)
        dep_metrics.update(depth_pred, depth_targets)

        # --- Visualisations ---
        if vis_count < num_vis:
            for i in range(min(images.size(0), num_vis - vis_count)):
                seg_i   = torch.softmax(seg_up[i].cpu(), 0)
                dep_i   = depth_pred[i].cpu()
                dep_i   = F.interpolate(dep_i.unsqueeze(0).unsqueeze(0),
                                         size=images.shape[-2:],
                                         mode="bilinear", align_corners=False).squeeze()
                dep_i   = dep_i.unsqueeze(0)
                visualise_sample(
                    images[i].cpu(), targets[i], preds_np[i],
                    seg_i, dep_i,
                    save_path=os.path.join(vis_dir, f"sample_{vis_count:04d}.png"),
                )
                vis_count += 1

    det_r  = det_metrics.compute()
    seg_r  = seg_metrics.compute()
    dep_r  = dep_metrics.compute()

    print("\n" + "="*60)
    print("  EVALUATION RESULTS")
    print("="*60)
    print(f"  Detection  mAP@0.5 : {det_r['mAP']:.4f}")
    for k, v in det_r.items():
        if k.startswith("AP_cls"):
            cls_id = int(k.replace("AP_cls",""))
            cname  = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else k
            print(f"    {cname:12s} AP  : {v:.4f}")
    print(f"  Seg        mIoU    : {seg_r['mIoU']:.4f}")
    print(f"  Depth      AbsRel  : {dep_r['AbsRel']:.4f}")
    print(f"             SqRel   : {dep_r['SqRel']:.4f}")
    print(f"             RMSE    : {dep_r['RMSE']:.4f}")
    print(f"             δ<1.25  : {dep_r['delta_1']:.4f}")
    print(f"             δ<1.25² : {dep_r['delta_2']:.4f}")
    print(f"             δ<1.25³ : {dep_r['delta_3']:.4f}")
    print("="*60)
    return {**det_r, **seg_r, **dep_r}


# ─── Single-image demo ────────────────────────────────────────────────────────

@torch.no_grad()
def demo_single_image(model, image_path: str, device, save_path="demo_out.png"):
    from PIL import Image as PILImage
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    img = PILImage.open(image_path).convert("RGB")
    tfm = A.Compose([
        A.Resize(*config.IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    aug     = tfm(image=np.array(img))
    img_t   = aug["image"].unsqueeze(0).to(device)

    det_preds_raw, seg_logits, depth_pred = model(img_t)
    preds_np = decode_predictions(det_preds_raw)

    # Fake target with no GT (just visualise predictions)
    fake_target = {
        "boxes":  torch.zeros((0, 4)),
        "labels": torch.zeros((0,), dtype=torch.int64),
        "seg_mask":  torch.zeros(config.IMAGE_SIZE, dtype=torch.int64),
        "depth_map": torch.zeros((1, *[s//8 for s in config.IMAGE_SIZE])),
    }

    seg_i  = torch.softmax(seg_logits[0].cpu(), 0)
    dep_i  = F.interpolate(depth_pred[0].unsqueeze(0),
                            size=config.IMAGE_SIZE, mode="bilinear",
                            align_corners=False).squeeze(0).cpu()
    visualise_sample(img_t[0].cpu(), fake_target, preds_np[0],
                     seg_i, dep_i, save_path)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  default="checkpoints/last_model.pt")
    p.add_argument("--max_samples", type=int, default=200)
    p.add_argument("--vis_dir",     default="logs/visualisations")
    p.add_argument("--num_vis",     type=int, default=6)
    p.add_argument("--image",       default=None, help="Single-image demo path")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(config.DEVICE)
    model  = AutonomousDrivingNet().to(device)

    ckpt_path = args.checkpoint
    if os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[Eval] Loaded checkpoint: {ckpt_path}")
    else:
        print(f"[Eval] No checkpoint found at {ckpt_path}, using random weights.")

    if args.image:
        demo_single_image(model, args.image, device)
        return

    ds = KITTIMultiTaskDataset("val", max_samples=args.max_samples)
    loader = DataLoader(ds, batch_size=4, shuffle=False,
                        num_workers=2, collate_fn=collate_fn)
    evaluate(model, loader, device, args.vis_dir, num_vis=args.num_vis)


if __name__ == "__main__":
    main()
