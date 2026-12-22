"""Measure saliency inside E3 stickers on a fixed ImageNetV2 test sample."""
from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import timm
import torch

from advpatch.data import REPO_ROOT, TOASTER, load_split_tensors, to_float
from advpatch.evaluate import EVAL_SEED, fixed_placements
from advpatch.models import DISPLAY, get_device, load_model
from advpatch.patch import apply_patch, load_patch
from advpatch.viz import attention_rollout, grad_cam, sticker_mass

TARGETS = ("resnet50", "densenet121", "convnext_t", "effnet_b0", "vit_b16", "deit_s")
TRANSFER = dict(zip(TARGETS, ("vit_b16", "deit_s", "resnet50", "densenet121",
                             "deit_s", "resnet50"), strict=True))
METHODS = ("Grad-CAM", "Attention rollout")


def cam_layer(net, target):
    if target == "resnet50":
        return net.layer4[-1]
    if target == "densenet121":
        return net.features.denseblock4
    if target == "convnext_t":
        return net.stages[-1]
    return net.blocks[-1]


def example_figure(examples, path):
    """One transferred sticker that fooled the model and one that did not, per method, drawn at print size (7 in)."""
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), layout="constrained")
    for ax, (method, success) in zip(axes.flat, product(METHODS, (True, False)), strict=True):
        ax.set_axis_off()
        ax.set_title(f"{method}\ntransfer {'success' if success else 'failure'}", fontsize=8)
        example = examples.get((method, "transfer", success))
        if example is None:
            ax.text(0.5, 0.5, "No valid map", ha="center", va="center", transform=ax.transAxes)
            continue
        pixels, saliency, mask, target, source, mass = example
        ax.imshow(pixels.permute(1, 2, 0))
        ax.imshow(saliency, cmap="inferno", alpha=(0.65 * saliency).numpy(), vmin=0, vmax=1)
        ax.contour(mask, levels=[0.5], colors=["#49f3ff"], linewidths=0.8)
        ax.text(0.5, -0.03, f"{DISPLAY[source]} → {DISPLAY[target]}\n{mass:.1%} inside the sticker",
                transform=ax.transAxes, ha="center", va="top", fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def write_outputs(rows, examples, args, device):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_name("attention_config.json").write_text(json.dumps({
        "split": "test", "sample_seed": args.seed, "placement_seed": EVAL_SEED,
        "images_per_pair": args.limit, "batch_size": args.batch_size, "device": str(device),
        "transfer_sources": TRANSFER, "patch_seed": 0, "patch_area": 0.10,
        "placements_per_image": 1, "max_angle_deg": 22.5, "target_class": TOASTER,
        "grad_cam_target": "toaster logit on both successes and failures",
        "rollout": "mean heads, identity residual, row normalization, class token",
        "mass": "soft-mask-weighted fraction of positive saliency; blank for zero mass",
    }, indent=2) + "\n")
    example_figure(examples, args.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/tables/attention_mass.csv")
    parser.add_argument("--figure", type=Path, default=REPO_ROOT / "report/figures/attention_examples.png")
    args = parser.parse_args()
    if min(args.limit, args.batch_size) < 1:
        parser.error("--limit and --batch-size must be positive")

    device = get_device(args.device)
    images, labels = load_split_tensors("test")
    valid = torch.where(labels != TOASTER)[0]
    if args.limit > len(valid):
        parser.error(f"--limit cannot exceed {len(valid)}")
    sample = valid[torch.randperm(len(valid), generator=torch.Generator().manual_seed(args.seed))[:args.limit]]
    images = images[sample]
    placements = fixed_placements(len(images), 1, 0.10, EVAL_SEED, 22.5)

    timm.layers.set_fused_attn(False)
    rows, examples = [], {}
    for target, transfer_source in TRANSFER.items():
        model = load_model(target, device)
        is_vit = target in ("vit_b16", "deit_s")
        method = METHODS[int(is_vit)]
        for relation, source in (("own", target), ("transfer", transfer_source)):
            patch_path = REPO_ROOT / "runs/patches/e3" / f"{source}_s0.10_full_seed0/patch.pt"
            patch, _ = load_patch(patch_path)
            patch = patch.to(device)
            successes = 0
            for start in range(0, len(images), args.batch_size):
                end = start + args.batch_size
                pixels = to_float(images[start:end], device)
                placement = placements[start:end]
                patched = apply_patch(pixels, patch, placement)
                mask = apply_patch(torch.zeros_like(pixels), torch.ones_like(patch), placement)[:, 0]
                if is_vit:
                    logits, maps = attention_rollout(model, patched)
                else:
                    logits, maps = grad_cam(model, patched, cam_layer(model.net, target), TOASTER)
                masses = sticker_mass(maps, mask).tolist()
                areas = mask.mean(dim=(-2, -1)).tolist()
                predictions = logits.argmax(dim=1).tolist()
                for offset, (prediction, mass, area) in enumerate(zip(predictions, masses, areas, strict=True)):
                    success = prediction == TOASTER
                    successes += success
                    valid_map = math.isfinite(mass)
                    rows.append({
                        "image_index": int(sample[start + offset]), "source": source, "model": target,
                        "method": method, "relation": relation, "top1": prediction, "success": int(success),
                        "mask_area": area, "attention_mass": mass if valid_map else "",
                    })
                    key = (method, relation, success)
                    if valid_map and key not in examples:
                        saliency = maps[offset].cpu()
                        examples[key] = (patched[offset].cpu(), saliency / saliency.max(), mask[offset].cpu(),
                                         target, source, mass)
            print(f"{target} / {source}: {successes}/{len(images)} toaster predictions", flush=True)
        del model
    write_outputs(rows, examples, args, device)
    print(f"Saved {len(rows)} rows to {args.output} and figure to {args.figure}", flush=True)


if __name__ == "__main__":
    main()
