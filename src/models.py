"""Model factory. Every model returns 1-channel logits at input resolution.

Config examples (see configs/):
  {arch: Unet, encoder: resnet34, weights: imagenet}                    # smp
  {arch: Unet, encoder: tu-convnext_tiny.dinov3_lvd1689m}               # DINOv3 ConvNeXt + U-Net decoder
  {arch: Segformer, encoder: mit_b2, weights: imagenet}
  {arch: DPT, encoder: tu-vit_base_patch16_dinov3.lvd1689m}             # DINOv3 ViT + DPT head
  {arch: SmallUNet}                                                     # previous author's scratch U-Net
"""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    """The previous author's scratch U-Net (before_our_work/tools/unet_worker.py:85), with 1 output channel."""

    def __init__(self, num_classes=1, base=32):
        super().__init__()
        b = base
        self.enc1, self.enc2, self.enc3, self.enc4 = ConvBlock(3, b), ConvBlock(b, 2 * b), ConvBlock(2 * b, 4 * b), ConvBlock(4 * b, 8 * b)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(8 * b, 16 * b)
        self.up4, self.dec4 = nn.ConvTranspose2d(16 * b, 8 * b, 2, stride=2), ConvBlock(16 * b, 8 * b)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2), ConvBlock(8 * b, 4 * b)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2), ConvBlock(4 * b, 2 * b)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2), ConvBlock(2 * b, b)
        self.head = nn.Conv2d(b, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1)); d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


class ToInputSize(nn.Module):
    """Upsample logits to the input size (Segformer/DPT may return lower-resolution maps)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y = self.net(x)
        return y if y.shape[-2:] == x.shape[-2:] else F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(cfg):
    arch = cfg["arch"]
    if arch == "SmallUNet":
        if cfg.get("drop_path"):
            raise ValueError("model.drop_path is not supported for SmallUNet")
        return SmallUNet(base=cfg.get("base", 32))
    enc = cfg["encoder"]
    # "imagenet" = pretrained; for timm "tu-" encoders smp then loads the tag in the name (e.g. .dinov3_lvd1689m)
    kw = dict(encoder_name=enc, encoder_weights=cfg.get("weights", "imagenet"), in_channels=3, classes=1)
    kw.update(cfg.get("kwargs", {}))
    # model.drop_path: stochastic depth in the timm encoder (default 0 = off, kwarg not passed). smp 0.6 forwards extra
    # kwargs to timm.create_model only for "tu-" encoders (TimmUniversalEncoder; DPT's TimmViTEncoder) and drops them
    # silently for its own encoders (mit_b*, efficientnet-*), so refuse those.
    dp = float(cfg.get("drop_path", 0) or 0)
    if dp:
        if not enc.startswith("tu-"):
            raise ValueError(f"model.drop_path needs a timm 'tu-' encoder; smp would ignore it for {enc!r}")
        kw["drop_path_rate"] = dp
    return ToInputSize(getattr(smp, arch)(**kw))


def param_count(m):
    return sum(p.numel() for p in m.parameters()) / 1e6
