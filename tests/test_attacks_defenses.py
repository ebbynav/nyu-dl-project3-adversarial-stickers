"""Tests for the E1 noise attacks and the E6 input defenses (CPU, a tiny synthetic model)."""

import torch
from torch import nn

from advpatch.attacks import ATTACKS, first_per_class, fooling_rate, make_attack
from advpatch.data import TOASTER
from advpatch.defenses import DEFENSES, defend, local_gradient_smoothing


def tiny_model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(4, 10)).eval()


def test_first_per_class_skips_toaster_and_repeats():
    labels = torch.tensor([5, 5, TOASTER, 7, 5, 7, 1])
    images = torch.arange(len(labels)).view(-1, 1, 1, 1)
    imgs, labs, idx = first_per_class(images, labels)
    assert labs.tolist() == [5, 7, 1] and idx.tolist() == [0, 3, 6]
    assert imgs.flatten().tolist() == [0, 3, 6]


def test_fooling_rate_counts_only_clean_correct_images():
    labels = torch.tensor([0, 1, 2, 3])
    clean = torch.tensor([0, 1, 9, 3])  # image 2 is already wrong: excluded
    adv = torch.tensor([5, 1, 2, 7])
    r = fooling_rate(clean, adv, labels)
    assert r["n_correct"] == 3 and abs(r["rate"] - 2 / 3) < 1e-9


def test_attacks_stay_within_eps_and_in_range():
    model = tiny_model()
    x = torch.rand(4, 3, 16, 16)
    y = torch.randint(0, 10, (4,))
    for name in ATTACKS:
        torch.manual_seed(0)
        adv = make_attack(name, model, eps=4 / 255, alpha=1 / 255, steps=3)(x, y)
        assert adv.shape == x.shape
        assert (adv - x).abs().max() <= 4 / 255 + 1e-6
        assert adv.min() >= 0 and adv.max() <= 1


def test_defenses_keep_shape_and_range():
    x = torch.rand(2, 3, 32, 32)
    for name in DEFENSES:
        out = defend(name, x)
        assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1 + 1e-6
    assert torch.equal(defend("none", x), x)


def test_blur_and_jpeg_leave_flat_images_almost_unchanged():
    x = torch.full((1, 3, 32, 32), 0.5)
    assert (defend("blur2", x) - x).abs().max() < 1e-6
    assert (defend("jpeg50", x) - x).abs().max() < 3 / 255


def test_lgs_suppresses_a_noisy_square_but_not_a_smooth_background():
    torch.manual_seed(0)
    x = torch.linspace(0.2, 0.8, 64).view(1, 1, 1, 64).expand(1, 3, 64, 64).clone()
    x[:, :, 20:40, 20:40] = torch.rand(1, 3, 20, 20)  # a high-frequency "sticker"
    out = local_gradient_smoothing(x)
    inside = (x - out)[:, :, 20:40, 20:40].abs().mean()
    outside = (x - out)[:, :, :, 50:].abs().mean()
    assert inside > 0.1 and outside < 1e-3
