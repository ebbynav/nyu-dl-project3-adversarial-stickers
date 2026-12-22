"""Correctness tests for patch rendering, parameterization and the model wrapper (CPU, synthetic data)."""

import math

import pytest
import torch
from torch import nn

from advpatch.models import NormalizedModel, PatchifyConv
from advpatch.patch import (
    Patch,
    Placement,
    apply_patch,
    high_frequency_share,
    radial_power_spectrum,
    sample_placements,
    side_for_scale,
)

SIZE = 224


def centred(scale: float, angle_deg: float = 0.0, n: int = 1) -> Placement:
    """A placement at the image centre with no colour jitter."""
    full = lambda v: torch.full((n,), float(v))
    return Placement(full(scale), full(math.radians(angle_deg)), full(SIZE / 2), full(SIZE / 2), full(1.0), full(0.0))


def test_pixel_aligned_patch_is_copied_exactly():
    # A 32x32 patch at scale (32/224)^2, centred, unrotated, covers pixels 96..127 and is copied
    # without resampling: this pins down the geometry (centre, size, no flip or transpose).
    side = 32
    patch = torch.rand(3, side, side, generator=torch.Generator().manual_seed(0))
    images = torch.zeros(1, 3, SIZE, SIZE)
    out = apply_patch(images, patch, centred((side / SIZE) ** 2))
    lo, hi = SIZE // 2 - side // 2, SIZE // 2 + side // 2
    torch.testing.assert_close(out[0, :, lo:hi, lo:hi], patch, atol=1e-4, rtol=0)  # float32 grid rounding; a 1-px shift errs by ~0.5
    outside = out.clone()
    outside[0, :, lo:hi, lo:hi] = 0
    assert outside.abs().max() < 1e-4


def test_offset_patch_lands_at_its_centre():
    side = 32
    patch = torch.rand(3, side, side, generator=torch.Generator().manual_seed(1))
    placement = centred((side / SIZE) ** 2)
    placement.cx[:] = 50.0  # top-left corner at x = 34
    placement.cy[:] = 180.0  # top-left corner at y = 164
    out = apply_patch(torch.zeros(1, 3, SIZE, SIZE), patch, placement)
    torch.testing.assert_close(out[0, :, 164:196, 34:66], patch, atol=1e-4, rtol=0)  # float32 grid rounding; a 1-px shift errs by ~0.5


@pytest.mark.parametrize("scale", [0.05, 0.10, 0.25])
def test_rotated_patches_stay_inside_and_keep_their_area(scale):
    gen = torch.Generator().manual_seed(2)
    placements = sample_placements(64, scale, generator=gen, max_angle_deg=45.0)
    ones = torch.ones(3, 16, 16)
    out = apply_patch(torch.zeros(64, 3, SIZE, SIZE), ones, placements)
    area = out[:, 0].sum(dim=(1, 2))
    expected = scale * SIZE * SIZE
    # Bilinear borders blur the edge, but the integral of the mask is preserved when nothing is clipped.
    assert torch.allclose(area, torch.full_like(area, expected), rtol=0.03)


def test_outputs_stay_in_unit_range_with_colour_jitter():
    gen = torch.Generator().manual_seed(3)
    images = torch.rand(16, 3, SIZE, SIZE, generator=gen)
    patch = torch.rand(3, 40, 40, generator=gen)
    placements = sample_placements(16, 0.1, generator=gen, scale_jitter=0.2, color_jitter=0.5)
    out = apply_patch(images, patch, placements)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_gradients_reach_the_low_resolution_parameters():
    gen = torch.Generator().manual_seed(4)
    patch = Patch(side=48, res=8, generator=gen)
    images = torch.rand(4, 3, SIZE, SIZE, generator=gen)
    out = apply_patch(images, patch(), sample_placements(4, 0.1, generator=gen))
    out.square().sum().backward()
    grad = patch.theta.grad
    assert grad is not None and grad.shape == (3, 8, 8)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_low_resolution_patch_is_in_range_and_smooth():
    gen = torch.Generator().manual_seed(5)
    smooth = Patch(side=64, res=8, generator=gen)()
    sharp = Patch(side=64, generator=gen)()
    assert smooth.shape == (3, 64, 64) and smooth.min() >= 0 and smooth.max() <= 1
    high = lambda p: radial_power_spectrum(p)[12:].sum() / radial_power_spectrum(p)[1:].sum()
    assert high(smooth) < 0.05 < high(sharp)


def test_high_frequency_share_matches_the_spectrum_and_orders_patches():
    gen = torch.Generator().manual_seed(6)
    smooth = Patch(side=71, res=8, generator=gen)()
    sharp = Patch(side=71, generator=gen)()
    spectrum = radial_power_spectrum(sharp)  # 36 bins for a 71-pixel patch; a quarter of them is bin 9 onwards
    assert high_frequency_share(sharp) == pytest.approx(spectrum[9:].sum() / spectrum[1:].sum())
    assert 0 <= high_frequency_share(smooth) < high_frequency_share(sharp) <= 1
    assert high_frequency_share(sharp, cutoff=0.5) < high_frequency_share(sharp)


def test_project_clamps_parameters():
    patch = Patch(side=16)
    with torch.no_grad():
        patch.theta.mul_(3).sub_(1)
    patch.project_()
    assert patch.theta.min() >= 0 and patch.theta.max() <= 1


def test_seeded_placements_are_reproducible():
    a = sample_placements(10, 0.1, generator=torch.Generator().manual_seed(7), scale_jitter=0.2)
    b = sample_placements(10, 0.1, generator=torch.Generator().manual_seed(7), scale_jitter=0.2)
    c = sample_placements(10, 0.1, generator=torch.Generator().manual_seed(8), scale_jitter=0.2)
    assert torch.equal(a.cx, b.cx) and torch.equal(a.angle, b.angle) and torch.equal(a.scale, b.scale)
    assert not torch.equal(a.cx, c.cx)


def test_placements_that_cannot_fit_are_rejected():
    with pytest.raises(ValueError):
        sample_placements(1, 0.45, scale_jitter=0.2)


def test_side_for_scale():
    assert side_for_scale(0.10) == 71
    assert side_for_scale(0.25) == 112


def test_normalized_model_applies_its_own_mean_and_std():
    model = NormalizedModel(nn.Identity(), mean=(0.5, 0.4, 0.3), std=(0.2, 0.25, 0.5))
    x = torch.full((1, 3, 2, 2), 0.7)
    expected = torch.tensor([(0.7 - 0.5) / 0.2, (0.7 - 0.4) / 0.25, (0.7 - 0.3) / 0.5]).view(1, 3, 1, 1)
    torch.testing.assert_close(model(x), expected.expand(1, 3, 2, 2))


@pytest.mark.parametrize("kernel,size", [(16, 224), (4, 224), (16, 230)])
def test_patchify_conv_matches_conv2d_forward_and_input_gradient(kernel, size):
    gen = torch.Generator().manual_seed(9)
    conv = nn.Conv2d(3, 12, kernel_size=kernel, stride=kernel)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(conv.weight.shape, generator=gen))
    x = torch.rand(2, 3, size, size, generator=gen, requires_grad=True)
    y = torch.rand(2, 3, size, size, generator=gen).copy_(x.detach()).requires_grad_(True)
    out_conv, out_fast = conv(x), PatchifyConv(conv)(y)
    torch.testing.assert_close(out_fast, out_conv, atol=1e-4, rtol=1e-4)
    out_conv.sin().sum().backward()
    out_fast.sin().sum().backward()
    torch.testing.assert_close(y.grad, x.grad, atol=1e-4, rtol=1e-4)
