"""Adversarial patches: parameterization, random placement (EOT) and differentiable rendering.

A patch is a square image with pixel values in [0, 1]. ``apply_patch`` pastes it onto a batch of images at
a given scale, rotation and position with ``affine_grid``/``grid_sample``, so gradients flow back to the
patch pixels. Training averages the loss over random placements: the Expectation over Transformation (EOT)
of Athalye et al. (2018), as used for the adversarial patch of Brown et al. (2017).

The ``res`` argument of ``Patch`` is our low-frequency extension: a res x res image, bilinearly upsampled
to the patch size, can only hold spatial frequencies up to about res/2 cycles per patch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

IMAGE_SIZE = 224


def side_for_scale(scale: float, image_size: int = IMAGE_SIZE) -> int:
    """Side length in pixels of a square patch that covers ``scale`` of the image area."""
    return round(math.sqrt(scale) * image_size)


class Patch(nn.Module):
    """A trainable side x side patch, optionally parameterized at a lower resolution.

    ``res`` = ``side`` (or None/0) is the ordinary full-resolution patch. ``res`` < ``side`` stores a
    res x res image and upsamples it bilinearly, which restricts the patch to low spatial frequencies.
    Bilinear interpolation is a convex combination, so the rendered patch stays in [0, 1] whenever the
    parameters do; ``project_`` clamps them after each optimizer step.
    """

    def __init__(self, side: int, res: int | None = None, generator: torch.Generator | None = None):
        super().__init__()
        res = side if not res else res
        if res > side:
            raise ValueError(f"res ({res}) must not exceed side ({side})")
        self.side = side
        self.res = res
        self.theta = nn.Parameter(torch.rand(3, res, res, generator=generator))

    def forward(self) -> torch.Tensor:
        if self.res == self.side:
            return self.theta
        up = F.interpolate(
            self.theta.unsqueeze(0), size=(self.side, self.side), mode="bilinear", align_corners=False
        )
        return up.squeeze(0)

    @torch.no_grad()
    def project_(self) -> None:
        self.theta.clamp_(0.0, 1.0)


@dataclass
class Placement:
    """Per-image placement of a patch. Every field is a tensor of shape (B,)."""

    scale: torch.Tensor  # fraction of the image area the patch covers
    angle: torch.Tensor  # rotation, radians
    cx: torch.Tensor  # patch centre, pixels from the left edge
    cy: torch.Tensor  # patch centre, pixels from the top edge
    contrast: torch.Tensor  # multiplicative contrast jitter around 0.5 (1 = none)
    brightness: torch.Tensor  # additive brightness jitter (0 = none)

    def to(self, device: torch.device | str) -> Placement:
        return Placement(*(getattr(self, f.name).to(device) for f in fields(self)))

    def __getitem__(self, index) -> Placement:
        return Placement(*(getattr(self, f.name)[index] for f in fields(self)))

    def __len__(self) -> int:
        return self.scale.shape[0]


def sample_placements(
    n: int,
    scale: float,
    generator: torch.Generator | None = None,
    image_size: int = IMAGE_SIZE,
    scale_jitter: float = 0.0,
    max_angle_deg: float = 22.5,
    color_jitter: float = 0.0,
) -> Placement:
    """Sample ``n`` random placements on the CPU.

    * area: ``scale`` x U(1 - scale_jitter, 1 + scale_jitter);
    * rotation: U(-max_angle_deg, max_angle_deg);
    * position: uniform over centres for which the whole patch stays inside the image at ANY rotation
      (the centre keeps half the patch diagonal away from every edge);
    * colour: contrast U(1 - c, 1 + c) and brightness U(-c, c) with c = ``color_jitter``.

    The random draws happen in a fixed order, so a seeded ``generator`` reproduces the same placements:
    evaluation uses this to show every patch, on every model, at identical placements.
    """
    max_scale = scale * (1 + scale_jitter)
    if max_scale > 0.5:
        raise ValueError(f"scale {scale} with jitter {scale_jitter} cannot fit inside the image when rotated")

    def uniform(low: float | torch.Tensor, high: float | torch.Tensor) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, generator=generator)

    area = scale * uniform(1 - scale_jitter, 1 + scale_jitter)
    half_diag = area.sqrt() * image_size / math.sqrt(2)
    cx = uniform(half_diag, image_size - half_diag)
    cy = uniform(half_diag, image_size - half_diag)
    angle = math.radians(max_angle_deg) * uniform(-1.0, 1.0)
    contrast = uniform(1 - color_jitter, 1 + color_jitter)
    brightness = uniform(-color_jitter, color_jitter)
    return Placement(area, angle, cx, cy, contrast, brightness)


def apply_patch(images: torch.Tensor, patch: torch.Tensor, placement: Placement) -> torch.Tensor:
    """Paste ``patch`` (3xPxP, [0, 1]) onto ``images`` (Bx3xHxW, [0, 1], H = W) at ``placement``.

    For each output pixel u (normalized image coordinates in [-1, 1]), the patch is sampled at
    v = (W / L) R(-angle) (u - c), where L is the patch side in pixels and c its normalized centre;
    |v| <= 1 is inside the patch. Sampling a ones image the same way gives a soft mask (fractional only
    on the border pixels), and the result is the alpha composite images * (1 - mask) + patch * mask.
    """
    batch, _, height, width = images.shape
    if height != width:
        raise ValueError("apply_patch expects square images")
    p = placement.to(images.device)
    side_px = p.scale.sqrt() * width
    k = width / side_px
    cos, sin = torch.cos(p.angle), torch.sin(p.angle)
    centre = torch.stack([2 * p.cx / width - 1, 2 * p.cy / height - 1], dim=1)  # (B, 2)
    linear = torch.stack(
        [torch.stack([k * cos, k * sin], dim=1), torch.stack([-k * sin, k * cos], dim=1)], dim=1
    )  # (B, 2, 2): k * R(-angle)
    offset = -(linear @ centre.unsqueeze(-1))  # (B, 2, 1)
    theta = torch.cat([linear, offset], dim=2).to(images.dtype)  # (B, 2, 3)
    grid = F.affine_grid(theta, [batch, 3, height, width], align_corners=False)

    source = patch.to(images.dtype)
    if source.dim() == 3:  # one patch for the whole batch (Bx3xPxP also works: one patch per image)
        source = source.unsqueeze(0).expand(batch, -1, -1, -1)
    ones = torch.ones_like(source[:, :1])
    rendered = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(ones, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # Colour jitter in premultiplied-alpha form: rendered is patch * mask, so 0.5 becomes 0.5 * mask.
    contrast = p.contrast.view(-1, 1, 1, 1).to(images.dtype)
    brightness = p.brightness.view(-1, 1, 1, 1).to(images.dtype)
    rendered = contrast * (rendered - 0.5 * mask) + (0.5 + brightness) * mask
    rendered = torch.minimum(rendered.clamp(min=0.0), mask)
    return images * (1 - mask) + rendered


def total_variation(patch: torch.Tensor) -> torch.Tensor:
    """Mean absolute difference between neighbouring pixels of a 3xPxP patch."""
    dx = (patch[:, :, 1:] - patch[:, :, :-1]).abs().mean()
    dy = (patch[:, 1:, :] - patch[:, :-1, :]).abs().mean()
    return dx + dy


def radial_power_spectrum(patch: torch.Tensor) -> np.ndarray:
    """Radially averaged power spectrum of a 3xPxP patch (mean over channels, DC removed).

    Entry f is the mean power at spatial frequency f cycles per patch side, f = 0 .. P // 2.
    """
    x = patch.detach().float().cpu()
    x = x - x.mean(dim=(1, 2), keepdim=True)
    power = torch.fft.fftshift(torch.fft.fft2(x).abs() ** 2, dim=(-2, -1)).mean(0).numpy()
    size = power.shape[0]
    yy, xx = np.indices(power.shape)
    radius = np.hypot(yy - size // 2, xx - size // 2).round().astype(int)
    totals = np.bincount(radius.ravel(), weights=power.ravel())
    counts = np.bincount(radius.ravel())
    return (totals / np.maximum(counts, 1))[: size // 2 + 1]


def high_frequency_share(patch: torch.Tensor, cutoff: float = 0.25) -> float:
    """Share of a patch's spectral power (radially averaged, DC removed) at spatial frequencies above ``cutoff``
    of the highest one (P // 2 cycles per side). The one definition used by the report: the E4 frequency
    analysis (scripts/stats.py) and the E6 defense-survival analysis (scripts/make_figures.py)."""
    spectrum = radial_power_spectrum(patch)
    return float(spectrum[int(len(spectrum) * cutoff):].sum() / spectrum[1:].sum())


def save_patch(out_dir: Path, patch: torch.Tensor, meta: dict) -> None:
    """Write patch.pt ({"patch": 3xPxP float tensor, "meta": dict}) and patch.png into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensor = patch.detach().float().cpu().clamp(0, 1)
    torch.save({"patch": tensor, "meta": meta}, out_dir / "patch.pt")
    array = (tensor.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array).save(out_dir / "patch.png")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def load_patch(path: Path) -> tuple[torch.Tensor, dict]:
    """Read a patch.pt written by ``save_patch``; returns (3xPxP tensor, meta)."""
    blob = torch.load(path, map_location="cpu")
    return blob["patch"], blob["meta"]
