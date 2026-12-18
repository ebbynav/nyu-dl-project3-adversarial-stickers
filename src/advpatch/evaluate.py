"""Evaluate patches on every model at fixed placements, and report clean accuracy.

Each patch is pasted onto every test image K times (K placements per image). Placements come from a
seeded generator and depend only on (eval seed, patch scale, K, number of images), so every patch of a
given scale is evaluated at exactly the same positions, rotations and sizes on every model.

Metrics per (patch, model), over test images whose true class is not the target:
* ``success``: fraction of (image, placement) pairs classified as the target (Brown et al., 2017);
* ``patched_top1``: top-1 accuracy with the patch (the untargeted damage);
* ``target_prob``: mean softmax probability of the target class.

Examples:
    python -m advpatch.evaluate --models all --out runs/eval/clean.json             # clean accuracy only
    python -m advpatch.evaluate --patches runs/patches/e2/*/patch.pt --out runs/eval/e2.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .data import REPO_ROOT, TOASTER, load_split_tensors, to_float
from .models import get_device, load_model, parse_models
from .patch import apply_patch, load_patch, sample_placements
from .utils import run_metadata, write_json

EVAL_SEED = 1234


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patches", nargs="*", type=Path, default=[], help="patch.pt files")
    p.add_argument("--models", default="all")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--target", type=int, default=TOASTER)
    p.add_argument("--k", type=int, default=2, help="placements per image (2 x 2,997 = 5,994 trials per number)")
    p.add_argument("--skip-clean", action="store_true", help="skip clean predictions (see runs/eval/clean_test.json)")
    p.add_argument("--max-angle", type=float, default=22.5)
    p.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    p.add_argument("--limit", type=int, default=0, help="use only the first N images (0 = all)")
    p.add_argument("--batch-size", type=int, default=50, help="50 suits a 16 GB Mac; use 250 on an A100")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True, help="JSON summary; predictions go next to it (.npz)")
    return p.parse_args(argv)


def jsonable(value):
    """Paths (also inside lists) as strings, for the JSON config record."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def patch_id(path: Path) -> str:
    """Run directory relative to the repo, e.g. runs/patches/e2/resnet50_s0.10_full_seed0."""
    parent = path.resolve().parent
    try:
        return str(parent.relative_to(REPO_ROOT))
    except ValueError:
        return str(parent)


def fixed_placements(n: int, k: int, scale: float, seed: int, max_angle: float):
    """K placements per image, placement-major: block j (rows j*n .. j*n+n-1) is placement j of every image."""
    return sample_placements(n * k, scale, generator=torch.Generator().manual_seed(seed), max_angle_deg=max_angle)


@torch.no_grad()
def predict(model, images_u8, device, batch_size, target, patch=None, placements=None):
    """Top-1 predictions and target-class probabilities, optionally with a patch applied."""
    preds, probs = [], []
    for start in range(0, len(images_u8), batch_size):
        x = to_float(images_u8[start : start + batch_size], device)
        if patch is not None:
            x = apply_patch(x, patch, placements[start : start + batch_size])
        logits = model(x).float()
        preds.append(logits.argmax(1).cpu())
        probs.append(logits.softmax(1)[:, target].cpu())
    return torch.cat(preds), torch.cat(probs)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model_names = parse_models(args.models)

    images, labels = load_split_tensors(args.split)
    keep = labels != args.target
    images, labels = images[keep], labels[keep]
    if args.limit:
        images, labels = images[: args.limit], labels[: args.limit]
    n = len(images)

    patches = []
    for path in args.patches:
        tensor, meta = load_patch(path)
        patches.append((patch_id(path), tensor.to(device), meta))
    placements = {
        meta["scale"]: fixed_placements(n, args.k, meta["scale"], args.eval_seed, args.max_angle)
        for _, _, meta in patches
    }

    results = {
        "config": {key: jsonable(v) for key, v in vars(args).items()} | {"n_images": n, "models": model_names},
        "run": run_metadata(device),
        "clean": {},
        "patches": {pid: {"meta": meta, "results": {}} for pid, _, meta in patches},
    }
    arrays: dict[str, np.ndarray] = {"labels": labels.numpy().astype(np.int16)}
    t0 = time.time()
    for name in model_names:
        model = load_model(name, device)
        if not args.skip_clean:
            clean_pred, _ = predict(model, images, device, args.batch_size, args.target)
            results["clean"][name] = {
                "top1": (clean_pred == labels).float().mean().item(),
                "target_rate": (clean_pred == args.target).float().mean().item(),
            }
            arrays[f"clean/{name}"] = clean_pred.numpy().astype(np.int16)
        for pid, tensor, meta in patches:
            block_preds, block_probs = [], []
            for j in range(args.k):
                block = placements[meta["scale"]][j * n : (j + 1) * n]
                pred, prob = predict(model, images, device, args.batch_size, args.target, tensor, block)
                block_preds.append(pred)
                block_probs.append(prob)
            pred = torch.stack(block_preds)  # (K, n)
            prob = torch.stack(block_probs)
            hits = (pred == args.target).float()
            results["patches"][pid]["results"][name] = {
                "success": hits.mean().item(),
                "success_per_placement": hits.mean(1).tolist(),
                "patched_top1": (pred == labels).float().mean().item(),
                "target_prob": prob.mean().item(),
            }
            arrays[f"{pid}/{name}"] = pred.numpy().astype(np.int16)
        clean_note = f"clean {results['clean'][name]['top1']:.3f}  " if name in results["clean"] else ""
        print(f"{name:12s} {clean_note}({time.time() - t0:.0f}s)", flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    results["wall_s"] = round(time.time() - t0, 1)
    write_json(args.out, results)
    np.savez_compressed(args.out.with_suffix(".npz"), **arrays)
    for pid, entry in results["patches"].items():
        row = "  ".join(f"{m}={r['success']:.3f}" for m, r in entry["results"].items())
        print(f"{pid}: {row}")
    return results


if __name__ == "__main__":
    main()
