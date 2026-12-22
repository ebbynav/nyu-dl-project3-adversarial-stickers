"""Tests for the saliency measures (Grad-CAM, attention rollout) and the E5 photo-grid bookkeeping (CPU, tiny models)."""
import importlib.util
from itertools import product
from pathlib import Path

import pytest
import timm
import torch
from torch import nn

from advpatch.viz import attention_rollout, grad_cam, sticker_mass

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sticker_mass_is_the_share_of_saliency_inside_the_mask():
    masks = torch.zeros(3, 4, 4)
    masks[:, :2, :2] = 1.0
    maps = torch.zeros(3, 4, 4)
    maps[0, :2, :2] = 1.0  # all of it inside
    maps[1] = 1.0  # uniform: the share equals the mask's area
    mass = sticker_mass(maps, masks)
    assert mass[0] == pytest.approx(1.0)
    assert mass[1] == pytest.approx(0.25)
    assert torch.isnan(mass[2])  # an empty map has no share


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1))
        self.head = nn.Linear(8, 5)

    def forward(self, x):
        return self.head(self.features(x).relu().mean(dim=(-2, -1)))


def test_grad_cam_is_nonnegative_image_sized_and_any_target_works():
    torch.manual_seed(0)
    model = TinyCNN().eval()
    pixels = torch.rand(2, 3, 16, 16)
    for target in (0, 4):  # Grad-CAM must work for a class that is not top-1
        logits, maps = grad_cam(model, pixels, model.features, target)
        assert logits.shape == (2, 5)
        assert maps.shape == (2, 16, 16)
        assert torch.isfinite(maps).all() and (maps >= 0).all()


class Wrapped(nn.Module):
    """The project's models expose the timm network as `.net`."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


def tiny_vit(fused: bool) -> Wrapped:
    torch.manual_seed(0)
    net = timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=32, patch_size=8, depth=2,
                            num_heads=2, embed_dim=32, num_classes=5).eval()
    for block in net.blocks:
        block.attn.fused_attn = fused
    return Wrapped(net)


def test_attention_rollout_maps_cover_the_image_and_are_a_distribution_over_patches():
    pixels = torch.rand(2, 3, 32, 32)
    logits, maps = attention_rollout(tiny_vit(fused=False), pixels)
    assert logits.shape == (2, 5)
    assert maps.shape == (2, 32, 32)
    assert (maps >= 0).all()
    # the class token's rolled-out attention over the 16 patches sums to at most 1 (the rest stays on itself)
    patch_mass = maps.mean(dim=(-2, -1)) * 16
    assert (patch_mass <= 1 + 1e-5).all() and (patch_mass > 0).all()


def test_attention_rollout_refuses_fused_attention():
    with pytest.raises(RuntimeError, match="fused attention"):
        attention_rollout(tiny_vit(fused=True), torch.rand(1, 3, 32, 32))


def test_e5_maps_the_swapped_prints_back():
    photos = load_script("classify_photos")
    assert photos.PRINTED_STICKER["A"] == "B" and photos.PRINTED_STICKER["B"] == "A"
    assert all(photos.PRINTED_STICKER[s] == s for s in ("none", *"CDEFG"))


def test_e5_photo_grid_must_be_complete_and_well_named(tmp_path):
    photos = load_script("classify_photos")
    objects = ("laptop", "pen", "paintbrush", "running_shoe", "sunscreen", "water_bottle")
    for obj, sticker, distance, angle in product(objects, photos.STICKERS, photos.DISTANCES, photos.ANGLES):
        (tmp_path / f"{obj}_{sticker}_{distance}_{angle}.jpg").touch()
    assert len(photos.collect_photos(tmp_path)) == 6 * 8 * 2 * 2
    (tmp_path / "pen_D_far_45.jpg").unlink()
    with pytest.raises(ValueError, match="all 32 photo conditions"):
        photos.collect_photos(tmp_path)
    (tmp_path / "pen_D_far_45.jpg").touch()
    (tmp_path / "pen_D_middle_45.jpg").touch()
    with pytest.raises(ValueError, match="Unexpected JPEG name"):
        photos.collect_photos(tmp_path)
