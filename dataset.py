"""
dataset.py — KITTI dataset via Hugging Face + synthetic seg/depth targets.

HF Dataset used: "Kili-tech/kitti-bbox"
  • splits: train / validation
  • columns: image (PIL), objects → bboxes, labels, etc.

We generate synthetic lane segmentation masks and depth maps from bounding-box
geometry so the multi-task model can be trained end-to-end without the full
KITTI raw zip (which requires academic sign-up).
"""

import os, random, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

import config

# ─── Label map ───────────────────────────────────────────────────────────────
# KITTI-on-HF uses integer labels; we remap to our 3 classes.
KITTI_LABEL_MAP = {
    # common KITTI category ids → our Car/Ped/Cyclist
    0: 0,   # Car
    1: 1,   # Pedestrian (Van sometimes mapped here)
    2: 2,   # Cyclist
    3: 0,   # Truck → Car
    4: 1,   # Person_sitting → Pedestrian
    5: 2,   # Misc → Cyclist (fallback)
}

# ─── Augmentation pipelines ──────────────────────────────────────────────────
def build_train_transforms():
    p = config.AUG
    return A.Compose([
        A.RandomResizedCrop(
            size=config.IMAGE_SIZE,
            scale=p["crop_scale"],
            p=p["crop_prob"]
        ),
        A.Resize(*config.IMAGE_SIZE),
        A.HorizontalFlip(p=p["flip"]),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1,
                      p=p["color_jitter"]),
        A.GaussianBlur(blur_limit=(3, 7), p=p["blur"]),
        A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.4, p=p["rain"]),
        A.RandomRain(slant_lower=-10, slant_upper=10,
                     drop_length=10, drop_width=1, p=p["rain"]),
        A.RandomShadow(p=p["night"]),  # approximates night effect
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format="pascal_voc",
        label_fields=["class_labels"],
        min_visibility=0.2,
    ))

def build_val_transforms():
    return A.Compose([
        A.Resize(*config.IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format="pascal_voc",
        label_fields=["class_labels"],
        min_visibility=0.2,
    ))


# ─── Synthetic target generators ─────────────────────────────────────────────

def generate_lane_mask(image_size: tuple[int, int]) -> np.ndarray:
    """
    Generate a synthetic binary lane segmentation mask.
    Two trapezoidal lane stripes centered on lower half.
    Shape: (H, W) dtype=uint8
    """
    H, W = image_size
    mask = np.zeros((H, W), dtype=np.uint8)

    horizon = int(H * 0.45)   # where lanes converge
    cx = W // 2
    lane_w_bottom = int(W * 0.18)
    lane_w_top    = int(W * 0.03)
    gap_bottom    = int(W * 0.06)
    gap_top       = int(W * 0.01)

    for side in [-1, 1]:   # left / right lane
        pts = np.array([
            [cx + side * (gap_bottom + lane_w_bottom), H],
            [cx + side * gap_bottom, H],
            [cx + side * gap_top, horizon],
            [cx + side * (gap_top + lane_w_top), horizon],
        ], dtype=np.int32)
        img_pil = Image.fromarray(mask)
        draw = ImageDraw.Draw(img_pil)
        draw.polygon([tuple(p) for p in pts], fill=1)
        mask = np.array(img_pil)

    return mask


def generate_depth_map(
    bboxes: list[list[float]],
    image_size: tuple[int, int],
) -> np.ndarray:
    """
    Heuristic monocular depth map (disparity surrogate).
    Objects lower in the image → closer (larger disparity).
    Shape: (H, W) dtype=float32, range [0, 1]
    """
    H, W = image_size
    # Sky gradient: far (0) → ground (1)
    depth = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    depth = np.tile(depth, (1, W))

    for (x1, y1, x2, y2) in bboxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        # Object centre y → depth proxy
        cy = (y1 + y2) / 2
        obj_depth = cy / H   # lower → nearer
        depth[y1:y2, x1:x2] = np.maximum(
            depth[y1:y2, x1:x2], obj_depth
        )

    # Smooth
    from scipy.ndimage import gaussian_filter
    try:
        depth = gaussian_filter(depth, sigma=5)
    except Exception:
        pass

    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth.astype(np.float32)


# ─── Dataset class ────────────────────────────────────────────────────────────

class KITTIMultiTaskDataset(Dataset):
    """
    Wraps the 'Kili-tech/kitti-bbox' HuggingFace dataset.

    Returns per sample:
        image   : FloatTensor (3, H, W)
        target  : dict with keys
            boxes       (N, 4)  xyxy float32
            labels      (N,)    int64
            seg_mask    (H, W)  int64  binary lane mask
            depth_map   (1, H, W) float32
    """

    def __init__(self, split: str = "train", max_samples: int | None = None):
        from datasets import load_dataset
        print(f"[Dataset] Loading KITTI from HuggingFace ({split}) …")
        try:
            ds = load_dataset(
                "Kili-tech/kitti-bbox",
                split="train" if split == "train" else "validation",
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"[Dataset] Primary load failed ({e}), using 'detection-datasets/coco' as fallback …")
            ds = load_dataset(
                "detection-datasets/coco",
                split="train[:2000]" if split == "train" else "validation[:500]",
                trust_remote_code=True,
            )

        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        self.ds = ds
        self.split = split
        self.transforms = (
            build_train_transforms() if split == "train"
            else build_val_transforms()
        )
        print(f"[Dataset] Loaded {len(self.ds)} samples for split='{split}'")

    def __len__(self) -> int:
        return len(self.ds)

    def _parse_sample(self, sample: dict):
        """Extract PIL image + raw bboxes/labels from HF sample."""
        image = sample.get("image") or sample.get("img")
        if image is None:
            raise KeyError("No 'image' or 'img' column found.")
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.array(image))
        image = image.convert("RGB")
        W, H = image.size

        bboxes, labels = [], []

        # Handle KITTI HF schema
        objects = sample.get("objects") or sample.get("annotations") or {}
        if isinstance(objects, dict):
            raw_boxes  = objects.get("bbox", objects.get("bboxes", []))
            raw_labels = objects.get("label", objects.get("labels", []))
        else:  # list of dicts (COCO style)
            raw_boxes  = [o["bbox"] for o in objects]
            raw_labels = [o.get("category_id", 0) for o in objects]

        for box, lbl in zip(raw_boxes, raw_labels):
            if len(box) == 4:
                # Could be xywh or xyxy
                x1, y1, w_or_x2, h_or_y2 = box
                if w_or_x2 <= x1:   # xywh
                    x2, y2 = x1 + w_or_x2, y1 + h_or_y2
                else:
                    x2, y2 = w_or_x2, h_or_y2
                x1 = max(0, min(x1, W - 1))
                y1 = max(0, min(y1, H - 1))
                x2 = max(x1 + 1, min(x2, W))
                y2 = max(y1 + 1, min(y2, H))
                bboxes.append([x1, y1, x2, y2])
                labels.append(KITTI_LABEL_MAP.get(int(lbl), 0))

        return image, bboxes, labels

    def __getitem__(self, idx: int):
        sample        = self.ds[idx]
        image, bboxes, labels = self._parse_sample(sample)
        np_image      = np.array(image)
        H, W          = np_image.shape[:2]

        # Synthetic multi-task targets (before augmentation for geometry)
        seg_mask_orig = generate_lane_mask((H, W))
        depth_orig    = generate_depth_map(bboxes, (H, W))

        # Albumentations augmentation
        try:
            aug = self.transforms(
                image=np_image,
                bboxes=bboxes if bboxes else [[0, 0, 1, 1]],
                class_labels=labels if labels else [0],
            )
            image_t     = aug["image"]          # (3, H, W)
            aug_bboxes  = list(aug["bboxes"])
            aug_labels  = list(aug["class_labels"])
        except Exception:
            # Fallback: just resize + normalise
            import cv2
            np_image = cv2.resize(np_image, config.IMAGE_SIZE[::-1])
            image_t  = torch.from_numpy(
                np_image.transpose(2, 0, 1).astype(np.float32) / 255.0
            )
            aug_bboxes, aug_labels = [], []

        # Resize synthetic masks to model output size
        import cv2
        h_out, w_out = config.IMAGE_SIZE
        seg_mask = cv2.resize(seg_mask_orig, (w_out, h_out),
                               interpolation=cv2.INTER_NEAREST)
        depth_map = cv2.resize(depth_orig, (w_out // 8, h_out // 8),
                                interpolation=cv2.INTER_LINEAR)

        boxes_t = (
            torch.as_tensor(aug_bboxes, dtype=torch.float32)
            if aug_bboxes
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_t = (
            torch.as_tensor(aug_labels, dtype=torch.int64)
            if aug_labels
            else torch.zeros((0,), dtype=torch.int64)
        )

        target = {
            "boxes":     boxes_t,
            "labels":    labels_t,
            "seg_mask":  torch.as_tensor(seg_mask, dtype=torch.int64),
            "depth_map": torch.as_tensor(depth_map, dtype=torch.float32).unsqueeze(0),
        }
        return image_t, target


# ─── Collate fn ──────────────────────────────────────────────────────────────

def collate_fn(batch):
    images, targets = zip(*batch)
    images = torch.stack(images, 0)
    return images, list(targets)


# ─── DataLoader factory ───────────────────────────────────────────────────────

def get_dataloaders(
    max_train: int | None = None,
    max_val:   int | None = None,
):
    train_ds = KITTIMultiTaskDataset("train", max_samples=max_train)
    val_ds   = KITTIMultiTaskDataset("val",   max_samples=max_val)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=(config.DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=(config.DEVICE == "cuda"),
    )
    return train_loader, val_loader


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    ds = KITTIMultiTaskDataset("train", max_samples=8)
    img, tgt = ds[0]
    print("Image shape :", img.shape)
    print("Boxes       :", tgt["boxes"].shape)
    print("Labels      :", tgt["labels"])
    print("Seg mask    :", tgt["seg_mask"].shape, tgt["seg_mask"].unique())
    print("Depth map   :", tgt["depth_map"].shape, tgt["depth_map"].min().item(),
          tgt["depth_map"].max().item())
