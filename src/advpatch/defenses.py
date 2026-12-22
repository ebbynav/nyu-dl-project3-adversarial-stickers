"""E6: cheap input-transformation defenses against the toaster stickers.

The E3 stickers are pasted at the same fixed placements as in evaluation (same eval seed, same placement for
each test image), then a defense is applied to the whole patched image before it reaches the model:

* ``jpeg75``, ``jpeg50``: JPEG compression at quality 75 / 50 (torchvision, on the uint8 image; Dziugaite et
  al., 2016; Guo et al., 2018);
* ``blur1``, ``blur2``: Gaussian blur with sigma 1 / 2 pixels (kernel 2 * ceil(3 sigma) + 1, reflect padding);
* ``lgs``: Local Gradient Smoothing (Naseer et al., WACV 2019), a patch-specific defense: it finds windows of
  dense image gradients (where a high-frequency sticker sits) and darkens them in proportion to the gradient.

Every defense is also applied to the clean images, so its cost in clean accuracy is measured on the same images.
The attacker does not know about the defense (a non-adaptive evaluation; see the report's limitations).

Images: the first test image of each non-toaster class (999 images, as in E1), each with the 2 E3 placements it
gets in ``evaluate.py``, so the ``none`` row reproduces the E3 predictions for these images exactly.
All seven models stay loaded and score each defended batch; results are saved after every sticker.

    python -m advpatch.defenses --patches runs/patches/e3/*_full_seed*/patch.pt --out runs/eval/e6.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms.functional import gaussian_blur

from .attacks import first_per_class
from .data import TOASTER, load_split_tensors, to_float
from .evaluate import EVAL_SEED, fixed_placements, patch_id
from .models import get_device, load_model, parse_models
from .patch import apply_patch, load_patch
from .utils import run_metadata, write_json

DEFENSES = ["none", "jpeg75", "jpeg50", "blur1", "blur2", "lgs"]


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    """JPEG round trip of float [0, 1] images (encoded on the CPU as uint8, like a saved photo)."""
    u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    encoded = encode_jpeg(list(u8), quality=quality)
    decoded = torch.stack(decode_jpeg(encoded))
    return decoded.to(x.device).float().div_(255.0)


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel = 2 * math.ceil(3 * sigma) + 1
    return gaussian_blur(x, [kernel, kernel], [sigma, sigma])


def local_gradient_smoothing(x: torch.Tensor, window: int = 15, stride: int = 5, threshold: float = 0.1,
                             smoothing: float = 2.3) -> torch.Tensor:
    """Local Gradient Smoothing (Naseer et al., 2019), with the paper's default hyperparameters.

    1. g = first-order gradient magnitude of the grey image, scaled to [0, 1] per image;
    2. keep g only inside sliding windows (window x window, given stride) whose mean g exceeds ``threshold``;
    3. return x * (1 - clip(smoothing * g, 0, 1)): dense high-frequency regions are suppressed.
    """
    grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    gx = F.pad(grey[..., :, 1:] - grey[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(grey[..., 1:, :] - grey[..., :-1, :], (0, 0, 0, 1))
    g = (gx**2 + gy**2).sqrt()
    g_min = g.amin(dim=(2, 3), keepdim=True)
    g_max = g.amax(dim=(2, 3), keepdim=True)
    g = (g - g_min) / (g_max - g_min).clamp(min=1e-8)
    density = F.avg_pool2d(g, window, stride)  # one value per window
    selected = (density > threshold).float()
    cover = F.conv_transpose2d(selected, torch.ones(1, 1, window, window, device=x.device), stride=stride)
    h, w = x.shape[-2:]
    cover = F.pad(cover, (0, max(0, w - cover.shape[-1]), 0, max(0, h - cover.shape[-2])))[..., :h, :w]
    g = g * (cover > 0).float()
    return x * (1 - (smoothing * g).clamp(0, 1))


def defend(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "none":
        return x
    if name.startswith("jpeg"):
        return jpeg(x, int(name[4:]))
    if name.startswith("blur"):
        return blur(x, float(name[4:]))
    if name == "lgs":
        return local_gradient_smoothing(x)
    raise KeyError(f"unknown defense {name!r}; choose from {DEFENSES}")


@torch.no_grad()
def predict(model, x: torch.Tensor) -> torch.Tensor:
    return model(x).argmax(1).cpu()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patches", nargs="+", type=Path, required=True, help="patch.pt files (E3 stickers)")
    p.add_argument("--models", default="all")
    p.add_argument("--defenses", default=",".join(DEFENSES))
    p.add_argument("--target", type=int, default=TOASTER)
    p.add_argument("--k", type=int, default=2, help="placements per image, as in evaluate.py")
    p.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    p.add_argument("--max-angle", type=float, default=22.5)
    p.add_argument("--limit", type=int, default=0, help="use only the first N of the 999 images")
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True, help="JSON summary; predictions go next to it (.npz)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = get_device(args.device)
    model_names = parse_models(args.models)
    defenses = [d.strip() for d in args.defenses.split(",") if d.strip()]

    all_images, all_labels = load_split_tensors("test")
    keep = all_labels != args.target
    all_images, all_labels = all_images[keep], all_labels[keep]  # the 2,997 images of evaluate.py
    n_all = len(all_images)
    images, labels, index = first_per_class(all_images, all_labels, exclude=args.target)
    if args.limit:
        images, labels, index = images[: args.limit], labels[: args.limit], index[: args.limit]
    n = len(images)

    config = {k: (str(v) if isinstance(v, Path) else [str(p) for p in v] if k == "patches" else v)
              for k, v in vars(args).items()}
    config |= {"n_images": n, "image_selection": "first test image of each class, toaster excluded",
               "placements": f"evaluate.fixed_placements over the {n_all} E3 test images, rows of these images",
               "models": model_names, "defense_list": defenses}
    npz_path = args.out.with_suffix(".npz")
    if args.out.exists():  # resume: stickers already done are skipped
        results = json.loads(args.out.read_text())
        if results["config"]["n_images"] != n:
            raise ValueError(f"{args.out} was made with different images; use another --out")
        results["config"] = config
        arrays = dict(np.load(npz_path)) if npz_path.exists() else {}
    else:
        results, arrays = {"config": config, "clean": {}, "patches": {}}, {}
    results.setdefault("runs", []).append(run_metadata(device))
    arrays["labels"] = labels.numpy().astype(np.int16)
    arrays["test_index"] = index.numpy().astype(np.int32)

    def save() -> None:
        write_json(args.out, results)
        np.savez_compressed(npz_path, **arrays)

    t0 = time.time()
    models = {name: load_model(name, device) for name in model_names}

    def score(make_batch) -> dict:
        """Predictions of every model under every defense, for batches built by make_batch(start)."""
        preds = {(d, m): [] for d in defenses for m in model_names}
        for start in range(0, n, args.batch_size):
            x = make_batch(start)
            for d in defenses:
                xd = defend(d, x)
                for m in model_names:
                    preds[(d, m)].append(predict(models[m], xd))
        return {key: torch.cat(v) for key, v in preds.items()}

    if not all(d in results["clean"] and all(m in results["clean"][d] for m in model_names) for d in defenses):
        clean = score(lambda s: to_float(images[s : s + args.batch_size], device))
        for (d, m), pred in clean.items():
            results["clean"].setdefault(d, {})[m] = {"top1": (pred == labels).float().mean().item()}
            arrays[f"clean/{d}/{m}"] = pred.numpy().astype(np.int16)
        print("clean top-1: " + "  ".join(f"{d}: " + " ".join(f"{r['top1']:.3f}" for r in results["clean"][d].values())
                                          for d in defenses), flush=True)
        save()

    placement_cache = {}
    for path in args.patches:
        pid = patch_id(path)
        done = results["patches"].get(pid, {}).get("results", {})
        if all(d in done and all(m in done[d] for m in model_names) for d in defenses):
            print(f"skip {pid}")
            continue
        patch, meta = load_patch(path)
        patch = patch.to(device)
        if meta["scale"] not in placement_cache:
            placement_cache[meta["scale"]] = fixed_placements(n_all, args.k, meta["scale"], args.eval_seed,
                                                              args.max_angle)
        placements = placement_cache[meta["scale"]]
        t1 = time.time()
        per_block = []
        for j in range(args.k):
            rows = index + j * n_all  # placement j of each selected image, exactly as in evaluate.py

            def make_batch(start, rows=rows, patch=patch, placements=placements):
                x = to_float(images[start : start + args.batch_size], device)
                return apply_patch(x, patch, placements[rows[start : start + args.batch_size]])

            per_block.append(score(make_batch))
        entry = {"meta": meta, "results": {}}
        for d in defenses:
            for m in model_names:
                pred = torch.stack([block[(d, m)] for block in per_block])  # (K, n)
                entry["results"].setdefault(d, {})[m] = {
                    "success": (pred == args.target).float().mean().item(),
                    "patched_top1": (pred == labels).float().mean().item(),
                }
                arrays[f"{pid}/{d}/{m}"] = pred.numpy().astype(np.int16)
        results["patches"][pid] = entry
        row = "  ".join(f"{d}={entry['results'][d][meta['sources'][0]]['success']:.3f}" for d in defenses)
        print(f"{pid} ({time.time() - t1:.0f}s, total {time.time() - t0:.0f}s) white-box: {row}", flush=True)
        save()
    results["wall_s"] = round(time.time() - t0, 1)
    save()
    return results


if __name__ == "__main__":
    main()
