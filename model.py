"""
model.py — Multi-task Autonomous Driving Network

Architecture:
  Backbone : CSP-inspired ResNet (ResNet-50 blocks with CSP residual merges)
  Neck     : Feature Pyramid Network (FPN) — multi-scale feature fusion
  Heads    :
    • Detection   — anchor-free FCOS-style head → boxes + class logits
    • Segmentation — lightweight decoder → binary lane mask at /8 stride
    • Depth       — lightweight decoder → monocular disparity at /8 stride

Matches the slide: "YOLOv8-L with CSPDarknet backbone + FPN neck + Det/Seg/Depth task heads"
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import config


# ─── Helpers ─────────────────────────────────────────────────────────────────

def conv_bn_relu(in_ch, out_ch, k=3, s=1, p=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )


class SEBlock(nn.Module):
    """Squeeze-Excitation for channel attention."""
    def __init__(self, ch, r=16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, max(ch // r, 4)),
            nn.SiLU(),
            nn.Linear(max(ch // r, 4), ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.se(x).view(x.size(0), -1, 1, 1)
        return x * w


class CSPBlock(nn.Module):
    """Cross-Stage Partial block around a stack of bottleneck layers."""
    def __init__(self, in_ch, out_ch, n=2, e=0.5):
        super().__init__()
        hidden = int(out_ch * e)
        self.split_a = conv_bn_relu(in_ch, hidden, 1, 1, 0)
        self.split_b = conv_bn_relu(in_ch, hidden, 1, 1, 0)
        self.blocks  = nn.Sequential(*[
            nn.Sequential(
                conv_bn_relu(hidden, hidden),
                conv_bn_relu(hidden, hidden),
            ) for _ in range(n)
        ])
        self.merge   = conv_bn_relu(2 * hidden, out_ch, 1, 1, 0)
        self.se      = SEBlock(out_ch)

    def forward(self, x):
        a = self.split_a(x)
        b = self.blocks(self.split_b(x))
        return self.se(self.merge(torch.cat([a, b], dim=1)))


# ─── Backbone ────────────────────────────────────────────────────────────────

class CSPDarknet(nn.Module):
    """
    Lightweight CSPDarknet-inspired backbone producing 3 feature maps:
      P3 (stride 8), P4 (stride 16), P5 (stride 32)
    """
    CHANNELS = [64, 128, 256, 512, 1024]

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # Use ResNet-50 as the pre-trained stem; replace with CSP blocks on top
        resnet = tvm.resnet50(
            weights=tvm.ResNet50_Weights.DEFAULT if pretrained else None
        )
        # Stem
        self.stem  = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1   # stride 4,  ch=256
        self.layer2 = resnet.layer2   # stride 8,  ch=512  → P3
        self.layer3 = resnet.layer3   # stride 16, ch=1024 → P4
        self.layer4 = resnet.layer4   # stride 32, ch=2048 → P5

        # CSP refinement on top of ResNet features
        self.csp3 = CSPBlock(512,  512,  n=2)
        self.csp4 = CSPBlock(1024, 1024, n=2)
        self.csp5 = CSPBlock(2048, 1024, n=1)

    @property
    def out_channels(self):
        return (512, 1024, 1024)   # P3, P4, P5

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        p3 = self.csp3(self.layer2(x))
        p4 = self.csp4(self.layer3(p3))
        p5 = self.csp5(self.layer4(p4))
        return p3, p4, p5


# ─── FPN Neck ────────────────────────────────────────────────────────────────

class FPN(nn.Module):
    """Feature Pyramid Network — top-down pathway with lateral connections."""

    def __init__(self, in_channels: tuple[int, int, int],
                 out_channels: int = config.FPN_CHANNELS):
        super().__init__()
        self.lat5 = conv_bn_relu(in_channels[2], out_channels, 1, 1, 0)
        self.lat4 = conv_bn_relu(in_channels[1], out_channels, 1, 1, 0)
        self.lat3 = conv_bn_relu(in_channels[0], out_channels, 1, 1, 0)

        self.out5 = conv_bn_relu(out_channels, out_channels)
        self.out4 = conv_bn_relu(out_channels, out_channels)
        self.out3 = conv_bn_relu(out_channels, out_channels)

    def forward(self, p3, p4, p5):
        f5 = self.lat5(p5)
        f4 = self.lat4(p4) + F.interpolate(f5, size=p4.shape[-2:], mode="nearest")
        f3 = self.lat3(p3) + F.interpolate(f4, size=p3.shape[-2:], mode="nearest")
        return self.out3(f3), self.out4(f4), self.out5(f5)


# ─── Detection Head (FCOS-style, anchor-free) ────────────────────────────────

class DetectionHead(nn.Module):
    """
    Per-scale FCOS detection head.
    Outputs: (cls_logits (B, num_cls, H, W), bbox_pred (B, 4, H, W), centerness (B,1,H,W))
    """

    def __init__(self, in_ch: int, num_classes: int, num_convs: int = 4):
        super().__init__()
        cls_tower = []
        reg_tower = []
        for _ in range(num_convs):
            cls_tower += [conv_bn_relu(in_ch, in_ch)]
            reg_tower += [conv_bn_relu(in_ch, in_ch)]
        self.cls_tower  = nn.Sequential(*cls_tower)
        self.reg_tower  = nn.Sequential(*reg_tower)
        self.cls_logits = nn.Conv2d(in_ch, num_classes, 3, padding=1)
        self.bbox_pred  = nn.Conv2d(in_ch, 4, 3, padding=1)
        self.centerness = nn.Conv2d(in_ch, 1, 3, padding=1)
        self._init_weights()

    def _init_weights(self):
        import math
        prior = 0.01
        bias  = -math.log((1 - prior) / prior)
        nn.init.constant_(self.cls_logits.bias, bias)

    def forward(self, feat):
        cls  = self.cls_logits(self.cls_tower(feat))
        reg  = self.bbox_pred(self.reg_tower(feat)).exp()   # positive offsets
        ctr  = self.centerness(self.reg_tower(feat))
        return cls, reg, ctr


class MultiScaleDetector(nn.Module):
    """Apply DetectionHead over all FPN scales."""

    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.head = DetectionHead(in_ch, num_classes)

    def forward(self, feats: list[torch.Tensor]):
        results = []
        for f in feats:
            results.append(self.head(f))
        return results   # list of (cls, reg, ctr) per scale


# ─── Segmentation Head ───────────────────────────────────────────────────────

class SegmentationHead(nn.Module):
    """
    Lightweight FPN decoder → binary lane mask.
    Uses only the finest FPN feature (P3, stride 8).
    Up-sampled to full image resolution during loss computation.
    """

    def __init__(self, in_ch: int, num_seg_classes: int = 2):
        super().__init__()
        self.decode = nn.Sequential(
            conv_bn_relu(in_ch, 128),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv_bn_relu(128, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv_bn_relu(64, 32),
            nn.Conv2d(32, num_seg_classes, 1),
        )

    def forward(self, p3):
        return self.decode(p3)   # (B, num_seg_classes, H/2, W/2)


# ─── Depth Estimation Head ───────────────────────────────────────────────────

class DepthHead(nn.Module):
    """
    Monocular depth (disparity) head from P3 feature.
    Outputs normalised disparity map in [0, 1].
    """

    def __init__(self, in_ch: int):
        super().__init__()
        self.decode = nn.Sequential(
            conv_bn_relu(in_ch, 128),
            conv_bn_relu(128, 64),
            nn.Conv2d(64, 1, 3, padding=1),
            nn.Sigmoid(),   # disparity in [0,1]
        )

    def forward(self, p3):
        return self.decode(p3)   # (B, 1, H/8, W/8)


# ─── Unified Multi-Task Model ─────────────────────────────────────────────────

class AutonomousDrivingNet(nn.Module):
    """
    Single forward-pass multi-task network:
      Input  : (B, 3, 640, 640)
      Outputs:
        det_preds  — list of (cls, reg, ctr) per FPN scale
        seg_logits — (B, 2, 160, 160)  [upsampled in loss to 640×640]
        depth_pred — (B, 1, 80, 80)
    """

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        pretrained:  bool = config.PRETRAINED,
    ):
        super().__init__()
        self.backbone = CSPDarknet(pretrained=pretrained)
        self.fpn      = FPN(self.backbone.out_channels, config.FPN_CHANNELS)
        self.detector = MultiScaleDetector(config.FPN_CHANNELS, num_classes)
        self.seg_head = SegmentationHead(config.FPN_CHANNELS)
        self.dep_head = DepthHead(config.FPN_CHANNELS)

    def forward(self, x: torch.Tensor):
        # Backbone
        p3, p4, p5 = self.backbone(x)
        # FPN
        f3, f4, f5 = self.fpn(p3, p4, p5)
        # Task heads
        det_preds  = self.detector([f3, f4, f5])
        seg_logits = self.seg_head(f3)
        depth_pred = self.dep_head(f3)
        return det_preds, seg_logits, depth_pred

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    model = AutonomousDrivingNet(pretrained=False).to(config.DEVICE)
    print(f"Parameters: {model.num_parameters():,}")
    x = torch.randn(2, 3, 640, 640).to(config.DEVICE)
    with torch.no_grad():
        det, seg, dep = model(x)
    print("Det preds (per scale):", [(c.shape, r.shape, ct.shape) for c, r, ct in det])
    print("Seg logits :", seg.shape)
    print("Depth pred :", dep.shape)
