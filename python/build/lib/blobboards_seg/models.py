"""Model zoo for the board predetector.

Every model takes a grayscale frame (N, 1, H, W) float32 in [0, 1] and returns
one logit channel (N, 1, H, W) at full input resolution. The gray input is
repeated to three channels and ImageNet-normalised INSIDE the model, so the
ImageNet-pretrained encoders are used unchanged and the exported ONNX graph
takes the raw [0, 1] frame (what the Julia pipeline holds). H and W must be
multiples of 32.

| name          | params | notes |
|---------------|--------|-------|
| unet_mbv3     | ~3.6 M | U-Net, MobileNetV3-Large encoder (timm). DEFAULT: full-res decoder keeps small, distant boards |
| unet_effb0    | ~6.3 M | U-Net, EfficientNet-B0 encoder (timm) — stronger, slower |
| unet_r18      | ~14 M  | U-Net, ResNet-18 — the plain, robust reference |
| lraspp_mbv3   | ~3.2 M | torchvision LR-ASPP MobileNetV3-Large — cheapest baseline, coarse (1/8) head |
| segformer_b0  | ~3.7 M | SegFormer MiT-B0 (smp) — global context; 1/4-res head |
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class GrayInput(nn.Module):
    """(N,1,H,W) in [0,1] -> (N,3,H,W) ImageNet-normalised, then `net`; returns
    (N,1,H,W) logits at input resolution."""

    def __init__(self, net: nn.Module, out_key: str | None = None):
        super().__init__()
        self.net = net
        self.out_key = out_key
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x3 = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        y = self.net(x3)
        if self.out_key is not None:
            y = y[self.out_key]
        if y.shape[-2:] != x.shape[-2:]:
            y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return y


def _smp():
    try:
        import segmentation_models_pytorch as smp
    except ImportError as e:  # pragma: no cover
        raise ImportError("this model needs segmentation-models-pytorch (pixi run -e train ...)") from e
    return smp


def _unet(encoder: str, pretrained: bool):
    smp = _smp()
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)


def _lraspp(pretrained: bool):
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    from torchvision.models import MobileNet_V3_Large_Weights

    return lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None, num_classes=1
    )


def _segformer(pretrained: bool):
    smp = _smp()
    return smp.Segformer(encoder_name="mit_b0", encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)


MODELS = {
    "unet_mbv3": lambda pre: GrayInput(_unet("tu-mobilenetv3_large_100", pre)),
    "unet_effb0": lambda pre: GrayInput(_unet("tu-efficientnet_b0", pre)),
    "unet_r18": lambda pre: GrayInput(_unet("resnet18", pre)),
    "lraspp_mbv3": lambda pre: GrayInput(_lraspp(pre), out_key="out"),
    "segformer_b0": lambda pre: GrayInput(_segformer(pre)),
}


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """A predetector network by name (see `MODELS`)."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](pretrained)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
