"""Model similarity measures that might predict sticker transfer (scripts/stats.py relates them to the transfer data).

1. Universal gradient alignment (after Demontis et al., 2019). For model m, G_m = sum over images i and both fixed
   evaluation placements of the unit-normalized gradient d log p_m(toaster | image i with sticker S) / dS, at a
   mid-grey 3xPxP sticker S (P = 71, 10% of the image). G_m is the first update direction of universal-sticker
   training. Alignment of a pair = cos(G_a, G_b), for the raw gradient and for the gradient average-pooled to 8x8
   blocks per channel (low-frequency part). Per-image gradients at a grey sticker are almost orthogonal even within
   one model (checked on 120 images: cross-model cosines of +-0.01), so only the sums over all 5,994 image-placements
   are used, and each model gets a split-half reliability ceiling: cos(G_m on even images, G_m on odd images).
2. Linear CKA (Kornblith et al., 2019) between the models' pre-logit features of the clean test images.

  python -m advpatch.alignment --models everything --out runs/eval/alignment.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import TOASTER, load_split_tensors, to_float
from .evaluate import EVAL_SEED, fixed_placements
from .models import get_device, load_model, parse_models
from .patch import apply_patch, side_for_scale
from .utils import run_metadata, write_json

POOL = 8  # side of the low-frequency (block-averaged) gradient


def sticker_gradient_sums(model, images_u8, placements, side, device, batch_size, target=TOASTER) -> dict:
    """Sums of unit-normalized per-image sticker gradients at a grey sticker, raw and pooled, over even and odd
    image-placements separately (for the split-half ceiling)."""
    sums = {key: torch.zeros(2, 3 * side * side if key == "raw" else 3 * POOL * POOL, dtype=torch.float64)
            for key in ("raw", "pooled")}
    n = len(images_u8)
    for start in range(0, len(placements), batch_size):
        rows = torch.arange(start, min(start + batch_size, len(placements)))
        x = to_float(images_u8[rows % n], device)
        stickers = torch.full((len(rows), 3, side, side), 0.5, device=device, requires_grad=True)
        logits = model(apply_patch(x, stickers, placements[start : start + len(rows)])).float()
        logits.log_softmax(1)[:, target].sum().backward()
        g = stickers.grad.detach()
        for key, flat in (("raw", g.flatten(1)), ("pooled", F.adaptive_avg_pool2d(g, POOL).flatten(1))):
            unit = (flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-20)).cpu().double()  # MPS has no float64
            parity = (rows % n) % 2
            for half in (0, 1):
                sums[key][half] += unit[parity == half].sum(0)
    return sums


@torch.no_grad()
def prelogit_features(model, images_u8, device, batch_size) -> torch.Tensor:
    """Pre-logit features of clean images (N x D), centred, float64 on the CPU."""
    feats = []
    for start in range(0, len(images_u8), batch_size):
        x = to_float(images_u8[start : start + batch_size], device)
        x = (x - model.mean) / model.std
        f = model.net.forward_head(model.net.forward_features(x), pre_logits=True)
        feats.append(f.flatten(1).cpu().double())
    f = torch.cat(feats)
    return f - f.mean(0, keepdim=True)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA of two centred feature matrices with the same rows."""
    xy = (y.T @ x).norm() ** 2
    return float(xy / ((x.T @ x).norm() * (y.T @ y).norm()))


def similarity(sums: dict[str, dict], feats: dict[str, torch.Tensor]) -> dict:
    names = list(sums)
    out = {"models": names}
    for key in ("raw", "pooled"):
        total = {m: sums[m][key].sum(0) for m in names}
        mat = np.eye(len(names))
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                mat[a, b] = mat[b, a] = float(F.cosine_similarity(total[names[a]], total[names[b]], dim=0))
        out[f"grad_{key}"] = mat.round(5).tolist()
        out[f"grad_{key}_split_half"] = {
            m: round(float(F.cosine_similarity(sums[m][key][0], sums[m][key][1], dim=0)), 5) for m in names}
    cka = np.eye(len(names))
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            cka[a, b] = cka[b, a] = linear_cka(feats[names[a]], feats[names[b]])
    out["cka"] = cka.round(5).tolist()
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", default="everything")
    p.add_argument("--limit", type=int, default=0, help="use only the first N test images (0 = all)")
    p.add_argument("--k", type=int, default=2, help="fixed placements per image, as in evaluate.py")
    p.add_argument("--scale", type=float, default=0.10)
    p.add_argument("--max-angle", type=float, default=22.5)
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    device = get_device(args.device)
    images, _ = load_split_tensors("test")
    # The evaluation's placements (placement-major blocks), drawn for the full test set as evaluate.py does.
    placements = fixed_placements(len(images), args.k, args.scale, EVAL_SEED, args.max_angle)
    if args.limit:
        keep = torch.cat([torch.arange(args.limit) + j * len(images) for j in range(args.k)])
        images, placements = images[: args.limit], placements[keep]
    side = side_for_scale(args.scale)

    sums, feats = {}, {}
    for name in parse_models(args.models):
        t0 = time.time()
        model = load_model(name, device)
        sums[name] = sticker_gradient_sums(model, images, placements, side, device, args.batch_size)
        feats[name] = prelogit_features(model, images, device, args.batch_size * 2)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"{name:16s} {len(placements)} gradients, features {tuple(feats[name].shape)} "
              f"({time.time() - t0:.0f}s)", flush=True)

    result = {"config": {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                         "n_images": len(images), "side": side, "pool": POOL, "eval_seed": EVAL_SEED},
              **similarity(sums, feats), "run": run_metadata(device)}
    write_json(args.out, result)
    print(f"wrote {args.out}")
    return result


if __name__ == "__main__":
    main()
