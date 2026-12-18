"""Train a universal, targeted adversarial patch (Brown et al., 2017) against one or more source models.

The patch is optimized with Adam to maximize log p(target) over random training images and random
placements (EOT). With several sources the loss is the mean of their cross-entropies (an ensemble).
Every ``--eval-every`` steps the patch is scored on the validation split at fixed placements, on the
source models only; the best validation patch is kept. The test split is never touched here.

Example:
    python -m advpatch.train_patch --sources resnet50 --scale 0.10 --seed 0 \
        --out runs/patches/e2/resnet50_s0.10_full_seed0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import TOASTER, load_split_tensors, to_float
from .models import get_device, load_model, parse_models
from .patch import Patch, apply_patch, sample_placements, save_patch, side_for_scale, total_variation
from .utils import run_metadata, write_json

VAL_PLACEMENT_SEED = 999


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", required=True, help="models to attack: all, cnn, vit or a comma list")
    p.add_argument("--target", type=int, default=TOASTER, help="target ImageNet class (859 = toaster)")
    p.add_argument("--scale", type=float, default=0.10, help="patch area as a fraction of the image")
    p.add_argument("--res", type=int, default=0, help="parameter resolution; 0 = full (side x side)")
    p.add_argument("--tv", type=float, default=0.0, help="total-variation penalty weight")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--scale-jitter", type=float, default=0.2, help="relative area jitter during training")
    p.add_argument("--max-angle", type=float, default=22.5, help="max rotation (degrees)")
    p.add_argument("--color-jitter", type=float, default=0.1, help="brightness/contrast jitter (training)")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


@torch.no_grad()
def targeted_success(models, images_u8, patch, placements, target, device, batch_size=50) -> list[float]:
    """Fraction of images each model classifies as ``target`` with the patch applied."""
    hits = [0] * len(models)
    for start in range(0, len(images_u8), batch_size):
        x = to_float(images_u8[start : start + batch_size], device)
        xp = apply_patch(x, patch, placements[start : start + batch_size])
        for i, model in enumerate(models):
            hits[i] += (model(xp).argmax(1) == target).sum().item()
    return [h / len(images_u8) for h in hits]


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = get_device(args.device)
    if device.type == "cuda":  # TF32 matmuls on A100: ~2x faster, well within the noise of patch training
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    sources = parse_models(args.sources)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    train_x, train_y = load_split_tensors("train")
    val_x, val_y = load_split_tensors("val")
    train_x = train_x[train_y != args.target]  # never paste a toaster sticker onto a toaster
    val_x = val_x[val_y != args.target]

    models = [load_model(name, device) for name in sources]
    side = side_for_scale(args.scale)
    patch = Patch(side, args.res, generator=gen).to(device)
    opt = torch.optim.Adam(patch.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    target = torch.full((args.batch_size,), args.target, device=device, dtype=torch.long)
    val_placements = sample_placements(
        len(val_x), args.scale, generator=torch.Generator().manual_seed(VAL_PLACEMENT_SEED),
        max_angle_deg=args.max_angle,
    )

    meta = {
        "sources": sources, "target": args.target, "scale": args.scale, "side": side,
        "res": patch.res, "tv": args.tv, "seed": args.seed, "steps": args.steps,
        "batch_size": args.batch_size, "lr": args.lr, "scale_jitter": args.scale_jitter,
        "max_angle": args.max_angle, "color_jitter": args.color_jitter,
    }
    history, best = [], {"val_success": -1.0, "step": 0}
    best_patch = patch().detach().clone()
    t0, running_loss, running_hits = time.time(), 0.0, 0.0

    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train_x), (args.batch_size,), generator=gen)
        x = to_float(train_x[idx], device)
        placements = sample_placements(
            args.batch_size, args.scale, generator=gen, scale_jitter=args.scale_jitter,
            max_angle_deg=args.max_angle, color_jitter=args.color_jitter,
        )
        opt.zero_grad(set_to_none=True)
        step_loss, step_hits = 0.0, 0.0
        for model in models:  # one backward per model keeps peak memory at one model's activations
            logits = model(apply_patch(x, patch(), placements))
            loss = F.cross_entropy(logits, target) / len(models)
            loss.backward()
            step_loss += loss.item()
            step_hits += (logits.argmax(1) == args.target).float().mean().item() / len(models)
        if args.tv > 0:
            (args.tv * total_variation(patch())).backward()
        opt.step()
        patch.project_()
        sched.step()
        running_loss += step_loss
        running_hits += step_hits

        if step % args.eval_every == 0 or step == args.steps:
            current = patch().detach()
            per_model = targeted_success(models, val_x, current, val_placements, args.target, device)
            val_success = sum(per_model) / len(per_model)
            n = args.eval_every if step % args.eval_every == 0 else step % args.eval_every
            record = {
                "step": step, "train_loss": running_loss / n, "train_success": running_hits / n,
                "val_success": val_success, "val_success_per_source": dict(zip(sources, per_model)),
                "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(record)
            running_loss, running_hits = 0.0, 0.0
            print(
                f"step {step:5d}  loss {record['train_loss']:.3f}  train {record['train_success']:.3f}  "
                f"val {val_success:.3f}  ({record['elapsed_s']:.0f}s)", flush=True,
            )
            if val_success > best["val_success"]:
                best = {"val_success": val_success, "step": step}
                best_patch = current.clone()

    meta |= {"best_step": best["step"], "best_val_success": best["val_success"]}
    save_patch(args.out, best_patch, meta)
    summary = {"meta": meta, "history": history, "run": run_metadata(device), "wall_s": round(time.time() - t0, 1)}
    write_json(args.out / "train.json", summary)
    print(f"saved {args.out}/patch.png  best val {best['val_success']:.3f} at step {best['step']}")
    return summary


if __name__ == "__main__":
    main()
