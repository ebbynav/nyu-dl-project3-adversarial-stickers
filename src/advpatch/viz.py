"""Grad-CAM and class-token attention rollout for the project's ImageNet models."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn import functional as F


@contextmanager
def capture_outputs(layers):
    outputs = []
    handles = [layer.register_forward_hook(lambda _module, _inputs, output: outputs.append(output))
               for layer in layers]
    try:
        yield outputs
    finally:
        for handle in handles:
            handle.remove()


def grad_cam(model, pixels, layer, target):
    """Positive Grad-CAM for a fixed target logit, including when the target is not top-1."""
    with torch.enable_grad(), capture_outputs([layer]) as outputs:
        logits = model(pixels.detach().requires_grad_(True))
        activation, = outputs
        gradient, = torch.autograd.grad(logits[:, target].sum(), activation)
        weights = gradient.mean(dim=(-2, -1), keepdim=True)
        maps = (activation * weights).sum(dim=1).relu()
    return logits.detach(), resize_maps(maps.detach(), pixels)


@torch.no_grad()
def attention_rollout(model, pixels):
    """Fuse heads by mean, add residuals, and roll class-token attention through all blocks."""
    net = model.net
    with capture_outputs([block.attn.attn_drop for block in net.blocks]) as attentions:
        logits = model(pixels)
    if len(attentions) != len(net.blocks):
        raise RuntimeError("Missing attention weights. Disable fused attention before loading the ViT.")
    tokens = attentions[0].shape[-1]
    residual = torch.eye(tokens, device=pixels.device, dtype=attentions[0].dtype)
    rollout = residual
    for attention in attentions:
        step = attention.mean(dim=1) + residual
        rollout = (step / step.sum(dim=-1, keepdim=True)) @ rollout
    height, width = net.patch_embed.grid_size
    maps = rollout[:, 0, net.num_prefix_tokens:].reshape(-1, height, width)
    return logits, resize_maps(maps, pixels)


def resize_maps(maps, pixels):
    return F.interpolate(maps[:, None], size=pixels.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def sticker_mass(maps, masks):
    """Return the fraction of positive map mass inside the soft sticker mask."""
    total = maps.sum(dim=(-2, -1))
    inside = (maps * masks).sum(dim=(-2, -1))
    return torch.where(total > 0, inside / total, float("nan"))
