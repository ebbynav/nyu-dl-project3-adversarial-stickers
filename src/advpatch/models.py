"""Model zoo: seven pretrained ImageNet classifiers behind one [0, 1]-pixel interface.

Four CNNs and three vision transformers, all with 224x224 inputs and public timm weights. Each model is
wrapped in ``NormalizedModel``, which takes float pixels in [0, 1] and applies that model's own mean/std.
Patches are therefore rendered once, in pixel space, and the exact same patched image reaches every model.
"""

from __future__ import annotations

import timm
import torch
from torch import nn

# short name -> timm model id (weights from the Hugging Face hub)
MODEL_ZOO: dict[str, str] = {
    "resnet50": "resnet50.tv_in1k",  # torchvision ResNet-50 (He et al., 2016)
    "densenet121": "densenet121.tv_in1k",  # torchvision DenseNet-121 (Huang et al., 2017)
    "convnext_t": "convnext_tiny.fb_in1k",  # ConvNeXt-T (Liu et al., 2022)
    "effnet_b0": "efficientnet_b0.ra_in1k",  # EfficientNet-B0 (Tan & Le, 2019), timm RandAugment weights
    "vit_b16": "vit_base_patch16_224.augreg_in21k_ft_in1k",  # ViT-B/16 (Dosovitskiy et al., 2021; AugReg)
    "deit_s": "deit_small_patch16_224.fb_in1k",  # DeiT-S (Touvron et al., 2021)
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",  # Swin-T (Liu et al., 2021)
}
FAMILY: dict[str, str] = {
    "resnet50": "cnn",
    "densenet121": "cnn",
    "convnext_t": "cnn",
    "effnet_b0": "cnn",
    "vit_b16": "vit",
    "deit_s": "vit",
    "swin_t": "vit",
}
DISPLAY: dict[str, str] = {
    "resnet50": "ResNet-50",
    "densenet121": "DenseNet-121",
    "convnext_t": "ConvNeXt-T",
    "effnet_b0": "EffNet-B0",
    "vit_b16": "ViT-B/16",
    "deit_s": "DeiT-S",
    "swin_t": "Swin-T",
}
CNNS = [name for name, fam in FAMILY.items() if fam == "cnn"]
VITS = [name for name, fam in FAMILY.items() if fam == "vit"]


class NormalizedModel(nn.Module):
    """A frozen classifier that takes float pixels in [0, 1] (Bx3x224x224) and returns logits (Bx1000)."""

    def __init__(self, net: nn.Module, mean: tuple[float, ...], std: tuple[float, ...]):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.net((pixels - self.mean) / self.std)


def get_device(name: str = "auto") -> torch.device:
    """``auto`` picks CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(name: str, device: torch.device | str = "cpu") -> NormalizedModel:
    """Load a zoo model in eval mode with frozen weights."""
    if name not in MODEL_ZOO:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODEL_ZOO)}")
    net = timm.create_model(MODEL_ZOO[name], pretrained=True)
    cfg = net.pretrained_cfg
    model = NormalizedModel(net, tuple(cfg["mean"]), tuple(cfg["std"]))
    return model.eval().requires_grad_(False).to(device)


def parse_models(spec: str) -> list[str]:
    """``all``, ``cnn``, ``vit`` or a comma-separated list of zoo names."""
    if spec == "all":
        return list(MODEL_ZOO)
    if spec == "cnn":
        return list(CNNS)
    if spec == "vit":
        return list(VITS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in MODEL_ZOO]
    if unknown:
        raise KeyError(f"unknown models {unknown}; choose from {sorted(MODEL_ZOO)}")
    return names
