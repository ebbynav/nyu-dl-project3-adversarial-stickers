"""Tests for the model groups, ensemble definitions and similarity measures (CPU, synthetic data)."""

import subprocess
from pathlib import Path

import torch

from advpatch.alignment import linear_cka, similarity
from advpatch.models import (
    ARCH,
    DISPLAY,
    FAMILY,
    MAIN_MODELS,
    MODEL_ZOO,
    RECIPE_NOTES,
    ZOO_MODELS,
    parse_models,
)
from advpatch.patch import apply_patch, sample_placements

REPO = Path(__file__).resolve().parents[1]


def test_model_groups_keep_their_meaning():
    assert parse_models("all") == MAIN_MODELS and len(MAIN_MODELS) == 7
    assert parse_models("all9") == MAIN_MODELS + ["resnet50_tv2", "resnet50_a1"]
    assert parse_models("all10")[-1] == "vit_s_augreg"
    assert parse_models("zoo") == ZOO_MODELS
    assert sorted(parse_models("everything")) == sorted(MODEL_ZOO)
    assert all(m in FAMILY and m in DISPLAY and m in ARCH and m in RECIPE_NOTES for m in MODEL_ZOO)
    assert ARCH["deit_s"] == ARCH["vit_s_augreg"]  # the second recipe pair shares one architecture


def members(name: str) -> str:
    out = subprocess.run(["bash", "-c", f"source scripts/ensembles.sh && members {name}"], cwd=REPO,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_ensemble_members():
    assert members("rec3") == "resnet50,resnet50_tv2,resnet50_a1"
    assert members("arch3") == "resnet50,densenet121,effnet_b0"
    assert members("cnn4") == "resnet50,densenet121,convnext_t,effnet_b0"  # unchanged
    assert members("deit_s") == "deit_s"  # a single model maps to itself
    assert all(m in MODEL_ZOO for name in ("rec3", "arch3") for m in members(name).split(","))


def test_one_patch_per_image_matches_a_shared_patch():
    gen = torch.Generator().manual_seed(0)
    images = torch.rand(4, 3, 224, 224, generator=gen)
    patch = torch.rand(3, 71, 71, generator=gen)
    placements = sample_placements(4, 0.1, generator=gen)
    shared = apply_patch(images, patch, placements)
    per_image = apply_patch(images, patch.unsqueeze(0).repeat(4, 1, 1, 1), placements)
    assert torch.equal(shared, per_image)


def test_similarity_matrices_are_symmetric_with_unit_diagonal():
    gen = torch.Generator().manual_seed(0)
    sums = {m: {"raw": torch.randn(2, 30, generator=gen, dtype=torch.float64),
                "pooled": torch.randn(2, 12, generator=gen, dtype=torch.float64)} for m in "abc"}
    feats = {m: torch.randn(50, 8, generator=gen, dtype=torch.float64) for m in "abc"}
    feats = {m: f - f.mean(0) for m, f in feats.items()}
    out = similarity(sums, feats)
    for key in ("grad_raw", "grad_pooled", "cka"):
        mat = torch.tensor(out[key])
        assert torch.allclose(mat, mat.T) and torch.allclose(mat.diag(), torch.ones(3, dtype=mat.dtype))
    assert set(out["grad_raw_split_half"]) == set("abc")


def test_linear_cka_is_invariant_to_rotation_and_scale():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(100, 6, generator=gen, dtype=torch.float64)
    x = x - x.mean(0)
    q, _ = torch.linalg.qr(torch.randn(6, 6, generator=gen, dtype=torch.float64))
    assert abs(linear_cka(x, 3.0 * x @ q) - 1.0) < 1e-9
    assert linear_cka(x, torch.randn(100, 6, generator=gen, dtype=torch.float64)) < 0.5
