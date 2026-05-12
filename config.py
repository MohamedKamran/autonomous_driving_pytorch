"""
Configuration for the Autonomous Driving System.
Dataset: KITTI via Hugging Face (nickmuchi/yolos-fine-tuned-for-kitti-detection)
         + synthetic depth/segmentation targets generated from KITTI structure.
"""

import torch

# ─── Paths ───────────────────────────────────────────────────────────────────
DATA_DIR        = "data/"
CHECKPOINT_DIR  = "checkpoints/"
LOG_DIR         = "logs/"

# ─── Dataset ─────────────────────────────────────────────────────────────────
HF_DATASET_NAME = "detection-datasets/coco"   # fallback COCO for bbox structure
KITTI_HF        = "Kili-tech/kitti-bbox"       # primary – KITTI bboxes on HF
NUM_CLASSES     = 3   # Car, Pedestrian, Cyclist
CLASS_NAMES     = ["Car", "Pedestrian", "Cyclist"]
IMAGE_SIZE      = (640, 640)
NUM_WORKERS     = 2

# ─── Training ────────────────────────────────────────────────────────────────
BATCH_SIZE      = 4
EPOCHS          = 50
LR_INIT         = 1e-3
LR_MIN          = 1e-6
WEIGHT_DECAY    = 1e-4
SEED            = 42
EARLY_STOP_PAT  = 8   # patience epochs

# ─── Multi-task loss weights ──────────────────────────────────────────────────
LAMBDA_DET      = 1.0
LAMBDA_SEG      = 0.5
LAMBDA_DEPTH    = 0.3

# ─── Model ───────────────────────────────────────────────────────────────────
BACKBONE        = "cspdarknet"  # conceptual; we build a ResNet-based version
PRETRAINED      = True
FPN_CHANNELS    = 256
NUM_ANCHORS     = 3
DEPTH_SCALE     = 100.0   # normalise disparity

# ─── Augmentation probs ───────────────────────────────────────────────────────
AUG = dict(
    flip        = 0.50,
    color_jitter= 0.80,
    rain        = 0.25,
    blur        = 0.30,
    night       = 0.20,
    mosaic      = 0.15,
    crop_scale  = (0.80, 1.0),
    crop_prob   = 0.40,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
