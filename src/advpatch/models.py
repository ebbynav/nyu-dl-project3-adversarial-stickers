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
    # Recipe study: the same ResNet-50 architecture trained with modern recipes (not part of "all").
    "resnet50_tv2": "resnet50.tv2_in1k",  # torchvision's 2021 recipe (TrivialAugment, mixup/cutmix, EMA, 600 ep)
    "resnet50_a1": "resnet50.a1_in1k",  # timm "ResNet strikes back" A1 (Wightman et al., 2021; BCE, 600 ep)
    # Second recipe pair: DeiT-S's exact architecture (ViT-S/16) and data (ImageNet-1k), AugReg recipe.
    "vit_s_augreg": "vit_small_patch16_224.augreg_in1k",  # Steiner et al. (2022), "How to train your ViT?"
    # Recipe zoo: more weights for architectures already in the study, used only as targets (see ZOO_MODELS).
    "resnet50_ra": "resnet50.ra_in1k",
    "resnet50_am": "resnet50.am_in1k",
    "resnet50_gluon": "resnet50.gluon_in1k",
    "resnet50_a2": "resnet50.a2_in1k",
    "resnet50_a3": "resnet50.a3_in1k",
    "resnet50_d": "resnet50.d_in1k",
    "resnet50_ssl": "resnet50.fb_ssl_yfcc100m_ft_in1k",
    "resnet50_swsl": "resnet50.fb_swsl_ig1b_ft_in1k",
    "vit_s_augreg21k": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "convnext_t_22k": "convnext_tiny.fb_in22k_ft_in1k",
}
# The seven-model zoo of the main experiments; "all" means these.
MAIN_MODELS = ["resnet50", "densenet121", "convnext_t", "effnet_b0", "vit_b16", "deit_s", "swin_t"]
RECIPE_MODELS = ["resnet50", "resnet50_tv2", "resnet50_a1"]
# Models with stickers of their own beyond the main seven: the two modern ResNet-50s and DeiT-S's AugReg twin.
RECIPE_VARIANTS = ["resnet50_tv2", "resnet50_a1", "vit_s_augreg"]
ZOO_MODELS = ["resnet50_ra", "resnet50_am", "resnet50_gluon", "resnet50_a2", "resnet50_a3", "resnet50_d",
              "resnet50_ssl", "resnet50_swsl", "vit_s_augreg21k", "convnext_t_22k"]
FAMILY: dict[str, str] = {
    "resnet50": "cnn",
    "densenet121": "cnn",
    "convnext_t": "cnn",
    "effnet_b0": "cnn",
    "vit_b16": "vit",
    "deit_s": "vit",
    "swin_t": "vit",
    "resnet50_tv2": "cnn",
    "resnet50_a1": "cnn",
    "vit_s_augreg": "vit",
    **{m: "cnn" for m in ZOO_MODELS if m.startswith(("resnet50", "convnext"))},
    "vit_s_augreg21k": "vit",
}
# Architecture of every model (the recipe study holds this fixed while the training recipe changes).
ARCH: dict[str, str] = {
    **{m: "resnet50" for m in MODEL_ZOO if m.startswith("resnet50")},
    "densenet121": "densenet121", "effnet_b0": "effnet_b0", "convnext_t": "convnext_t", "convnext_t_22k": "convnext_t",
    "vit_b16": "vit_b16", "deit_s": "vit_s", "vit_s_augreg": "vit_s", "vit_s_augreg21k": "vit_s", "swin_t": "swin_t",
}
DISPLAY: dict[str, str] = {
    "resnet50": "ResNet-50",
    "densenet121": "DenseNet-121",
    "convnext_t": "ConvNeXt-T",
    "effnet_b0": "EffNet-B0",
    "vit_b16": "ViT-B/16",
    "deit_s": "DeiT-S",
    "swin_t": "Swin-T",
    "resnet50_tv2": "ResNet-50 (tv2)",
    "resnet50_a1": "ResNet-50 (A1)",
    "vit_s_augreg": "ViT-S (AugReg)",
    "resnet50_ra": "ResNet-50 (RA)",
    "resnet50_am": "ResNet-50 (AugMix)",
    "resnet50_gluon": "ResNet-50 (Gluon)",
    "resnet50_a2": "ResNet-50 (A2)",
    "resnet50_a3": "ResNet-50 (A3)",
    "resnet50_d": "ResNet-50 (D)",
    "resnet50_ssl": "ResNet-50 (SSL, YFCC100M)",
    "resnet50_swsl": "ResNet-50 (SWSL, IG-1B)",
    "vit_s_augreg21k": "ViT-S (AugReg, IN-21k)",
    "convnext_t_22k": "ConvNeXt-T (IN-22k)",
}
# Training recipe of each set of weights, for the report's model table. Text in quotes or plain is what the timm
# model card on the Hugging Face hub states (checked Dec 20, 2026); the card's cited paper holds the full recipe.
# Cards for the torchvision, DeiT and ConvNeXt weights give no recipe details beyond the paper.
RECIPE_NOTES: dict[str, str] = {
    "resnet50": "torchvision original recipe (He et al., 2016); 224 px",
    "densenet121": "torchvision original recipe (Huang et al., 2017)",
    "convnext_t": "paper recipe (Liu et al., 2022)",
    "effnet_b0": "timm RandAugment recipe",
    "vit_b16": "AugReg (Steiner et al., 2022); ImageNet-21k pretraining, ImageNet-1k fine-tune",
    "deit_s": "DeiT recipe (Touvron et al., 2021)",
    "swin_t": "paper recipe (Liu et al., 2021)",
    "resnet50_tv2": "torchvision 2021 recipe (PyTorch blog); train 176 px, test 224 px",
    "resnet50_a1": "ResNet strikes back A1 (Wightman et al., 2021): BCE loss, LAMB, cosine LR; train 224 px",
    "vit_s_augreg": "AugReg (Steiner et al., 2022): 'additional augmentation and regularization'; ImageNet-1k only",
    "resnet50_ra": "RandAugment; RMSProp, EMA weights, step LR (timm)",
    "resnet50_am": "AugMix with JSD loss; SGD, cosine LR (timm)",
    "resnet50_gluon": "Gluon 'Bag of Tricks' recipe (He et al., 2019)",
    "resnet50_a2": "ResNet strikes back A2: BCE loss, LAMB, cosine LR",
    "resnet50_a3": "ResNet strikes back A3: BCE loss, LAMB, cosine LR; train 160 px",
    "resnet50_d": "based on ResNet strikes back: BCE loss, AdamW, cosine LR",
    "resnet50_ssl": "semi-supervised pretraining on YFCC100M, ImageNet-1k fine-tune (Yalniz et al., 2019)",
    "resnet50_swsl": "semi-weakly supervised pretraining on Instagram-1B, ImageNet-1k fine-tune (Yalniz et al., 2019)",
    "vit_s_augreg21k": "AugReg (Steiner et al., 2022); ImageNet-21k pretraining, ImageNet-1k fine-tune",
    "convnext_t_22k": "paper recipe (Liu et al., 2022); ImageNet-22k pretraining, ImageNet-1k fine-tune",
}
CNNS =[name for name in MAIN_MODELS if FAMILY[name] == "cnn"]
VITS = [name for name in MAIN_MODELS if FAMILY[name] == "vit"]


class NormalizedModel(nn.Module):
    """A frozen classifier that takes float pixels in [0, 1] (Bx3x224x224) and returns logits (Bx1000)."""

    def __init__(self, net: nn.Module, mean: tuple[float, ...], std: tuple[float, ...]):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.net((pixels - self.mean) / self.std)


class PatchifyConv(nn.Module):
    """A Conv2d whose kernel equals its stride (and has no padding), computed as reshape + matmul.

    For non-overlapping patches the two are the same linear map, so outputs agree up to float rounding.
    We use it on Apple MPS only: there the input gradient of ViT's 16x16/stride-16 patch embedding takes a
    pathologically slow path inside the full model (ViT-B/16: 19 s per training step at batch 32 versus
    1.0 s with this module; DeiT-S: 10 s versus 0.32 s; identical predictions). Weights are shared, not copied.
    """

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        if conv.kernel_size != conv.stride or conv.padding not in ((0, 0), "valid") or conv.groups != 1:
            raise ValueError("PatchifyConv needs kernel == stride, no padding and groups == 1")
        if conv.dilation != (1, 1):
            raise ValueError("PatchifyConv needs dilation 1")
        self.weight = conv.weight
        self.bias = conv.bias
        self.kh, self.kw = conv.kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        gh, gw = h // self.kh, w // self.kw
        x = x[:, :, : gh * self.kh, : gw * self.kw]  # Conv2d drops leftover rows/columns the same way
        patches = x.reshape(b, c, gh, self.kh, gw, self.kw).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, -1)
        out = patches @ self.weight.reshape(self.weight.shape[0], -1).t()
        if self.bias is not None:
            out = out + self.bias
        return out.transpose(1, 2).reshape(b, -1, gh, gw)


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
    proj = getattr(getattr(net, "patch_embed", None), "proj", None)
    if torch.device(device).type == "mps" and isinstance(proj, nn.Conv2d) and proj.kernel_size == proj.stride:
        net.patch_embed.proj = PatchifyConv(proj)  # see PatchifyConv: works around a slow MPS kernel
    model = NormalizedModel(net, tuple(cfg["mean"]), tuple(cfg["std"]))
    return model.eval().requires_grad_(False).to(device)


def parse_models(spec: str) -> list[str]:
    """``all`` (the seven main models), ``all9`` (plus the two modern ResNet-50s), ``all10`` (plus ViT-S AugReg),
    ``zoo`` (the target-only recipe zoo), ``everything``, ``cnn``, ``vit``, ``recipe`` or a comma-separated list."""
    if spec == "all":
        return list(MAIN_MODELS)
    if spec == "all9":
        return MAIN_MODELS + RECIPE_VARIANTS[:2]
    if spec == "all10":
        return MAIN_MODELS + RECIPE_VARIANTS
    if spec == "zoo":
        return list(ZOO_MODELS)
    if spec == "everything":
        return list(MODEL_ZOO)
    if spec == "recipe":
        return list(RECIPE_MODELS)
    if spec == "cnn":
        return list(CNNS)
    if spec == "vit":
        return list(VITS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in MODEL_ZOO]
    if unknown:
        raise KeyError(f"unknown models {unknown}; choose from {sorted(MODEL_ZOO)}")
    return names
