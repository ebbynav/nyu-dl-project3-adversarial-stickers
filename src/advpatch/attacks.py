"""E1: the invisible-noise baseline. Do L-inf adversarial perturbations transfer between CNNs and ViTs?

This reproduces the setting of Mahmood et al. (ICCV 2021) at small scale: untargeted PGD (Madry et al., 2018),
MI-FGSM (Dong et al., 2018) and DI-FGSM (Xie et al., 2019) at eps = 4/255, crafted on each of the seven main
models and scored on all seven. MI-FGSM (momentum) and DI-FGSM (random resize-and-pad input diversity) are the
two classic tricks for better transfer, so they are compared against plain PGD.

Images: the first test image of every class except toaster (999 images), the same pixels for every model.
Adversarial images are rounded to the uint8 grid (a real, savable image); since clean pixels are on that grid
and eps is a multiple of 1/255, rounding keeps the perturbation within eps.

Metric for each (source, target) pair, following Mahmood et al.: the fooling rate, i.e. the share of images
that the target classifies correctly when clean and misclassifies after the attack. The diagonal is white-box.

All seven models stay loaded, and each batch is attacked on the source and immediately scored on every target,
so no adversarial images are stored. Results are written after every (attack, seed, source), and a rerun skips
entries that exist, so an interrupted run resumes.

    python -m advpatch.attacks --out runs/eval/e1.json                       # everything (scripts/run_e1.sh)
    python -m advpatch.attacks --sources resnet50 --attacks pgd --seeds 0 --limit 64 --out /tmp/e1_smoke.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchattacks

from .data import TOASTER, load_split_tensors, to_float
from .models import MAIN_MODELS, get_device, load_model, parse_models
from .utils import run_metadata, write_json

EPS = 4 / 255
ALPHA = 1 / 255
STEPS = 10
ATTACKS = ["pgd", "mifgsm", "difgsm"]


def make_attack(name: str, model: torch.nn.Module, eps: float = EPS, alpha: float = ALPHA, steps: int = STEPS):
    """The three untargeted L-inf attacks of E1 (torchattacks; the model takes [0, 1] pixels)."""
    if name == "pgd":
        return torchattacks.PGD(model, eps=eps, alpha=alpha, steps=steps, random_start=True)
    if name == "mifgsm":
        return torchattacks.MIFGSM(model, eps=eps, alpha=alpha, steps=steps, decay=1.0)
    if name == "difgsm":
        return torchattacks.DIFGSM(model, eps=eps, alpha=alpha, steps=steps, decay=0.0, diversity_prob=0.5)
    raise KeyError(f"unknown attack {name!r}; choose from {ATTACKS}")


def first_per_class(images: torch.Tensor, labels: torch.Tensor, exclude: int = TOASTER):
    """The first image of every class (in split order), without the excluded class: 999 test images."""
    seen: set[int] = set()
    idx = []
    for i, label in enumerate(labels.tolist()):
        if label != exclude and label not in seen:
            seen.add(label)
            idx.append(i)
    idx_t = torch.tensor(idx)
    return images[idx_t], labels[idx_t], idx_t


@torch.no_grad()
def predict(model, x: torch.Tensor) -> torch.Tensor:
    return model(x).argmax(1).cpu()


def fooling_rate(clean_pred: torch.Tensor, adv_pred: torch.Tensor, labels: torch.Tensor) -> dict:
    """Share of clean-correct images that the attack makes wrong (Mahmood et al., 2021)."""
    correct = clean_pred == labels
    fooled = correct & (adv_pred != labels)
    return {"rate": fooled.sum().item() / max(correct.sum().item(), 1), "n_correct": int(correct.sum()),
            "adv_top1": (adv_pred == labels).float().mean().item()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", default="all", help="models to craft on (see models.parse_models)")
    p.add_argument("--targets", default="all", help="models to score on")
    p.add_argument("--attacks", default=",".join(ATTACKS))
    p.add_argument("--seeds", default="0,1,2", help="seeds for PGD (the only attack with a random start)")
    p.add_argument("--other-seeds", default="0", help="seeds for MI-FGSM and DI-FGSM")
    p.add_argument("--eps", type=float, default=EPS)
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--limit", type=int, default=0, help="use only the first N images (0 = all 999)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True, help="JSON summary; predictions go next to it (.npz)")
    return p.parse_args(argv)


def summarize(per_seed: dict) -> dict:
    """{attack: {source: {target: mean rate over seeds}}} from {attack: {seed: {source: {target: {...}}}}}."""
    out: dict = {}
    for attack, seeds in per_seed.items():
        for seed_results in seeds.values():
            for source, targets in seed_results.items():
                for target, r in targets.items():
                    out.setdefault(attack, {}).setdefault(source, {}).setdefault(target, []).append(r["rate"])
    return {a: {s: {t: float(np.mean(v)) for t, v in ts.items()} for s, ts in ss.items()} for a, ss in out.items()}


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False  # keep gradients exact on A100s
    sources, targets = parse_models(args.sources), parse_models(args.targets)
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    seeds_for = {a: [int(s) for s in (args.seeds if a == "pgd" else args.other_seeds).split(",")] for a in attacks}

    images, labels = load_split_tensors("test")
    images, labels, index = first_per_class(images, labels)
    if args.limit:
        images, labels, index = images[: args.limit], labels[: args.limit], index[: args.limit]
    n = len(images)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config |= {"n_images": n, "image_selection": "first test image of each class, toaster excluded",
               "metric": "fooling rate: clean-correct on target and wrong after attack", "quantized_uint8": True,
               "source_models": sources, "target_models": targets}
    npz_path = args.out.with_suffix(".npz")
    if args.out.exists():  # resume
        results = json.loads(args.out.read_text())
        if results["config"]["n_images"] != n or results["config"]["eps"] != args.eps:
            raise ValueError(f"{args.out} was made with different images or eps; use another --out")
        results["config"] = config
        arrays = dict(np.load(npz_path)) if npz_path.exists() else {}
    else:
        results = {"config": config, "clean": {}, "per_seed": {}, "results": {}}
        arrays = {}
    results.setdefault("runs", []).append(run_metadata(device))
    arrays["labels"] = labels.numpy().astype(np.int16)
    arrays["test_index"] = index.numpy().astype(np.int32)

    def save() -> None:
        results["results"] = summarize(results["per_seed"])
        write_json(args.out, results)
        np.savez_compressed(npz_path, **arrays)

    t0 = time.time()
    models = {name: load_model(name, device) for name in dict.fromkeys(sources + targets)}
    clean_pred = {}
    for name in targets:
        clean_pred[name] = torch.cat([predict(models[name], to_float(images[i : i + args.batch_size], device))
                                      for i in range(0, n, args.batch_size)])
        results["clean"][name] = {"top1": (clean_pred[name] == labels).float().mean().item()}
        arrays[f"clean/{name}"] = clean_pred[name].numpy().astype(np.int16)
    print("clean top-1: " + "  ".join(f"{m}={r['top1']:.3f}" for m, r in results["clean"].items()), flush=True)
    save()

    for source in sources:
        for attack_name in attacks:
            for seed in seeds_for[attack_name]:
                slot = results["per_seed"].setdefault(attack_name, {}).setdefault(str(seed), {})
                if source in slot and all(t in slot[source] for t in targets):
                    print(f"skip {attack_name} seed {seed} {source}")
                    continue
                attack = make_attack(attack_name, models[source], args.eps, args.alpha, args.steps)
                torch.manual_seed(seed)
                adv_pred = {t: [] for t in targets}
                linf = 0.0
                t1 = time.time()
                for i in range(0, n, args.batch_size):
                    x = to_float(images[i : i + args.batch_size], device)
                    y = labels[i : i + args.batch_size].to(device)
                    adv = (attack(x, y) * 255).round() / 255  # back onto the uint8 grid
                    linf = max(linf, (adv - x).abs().max().item())
                    for t in targets:
                        adv_pred[t].append(predict(models[t], adv))
                slot[source] = {}
                for t in targets:
                    pred = torch.cat(adv_pred[t])
                    slot[source][t] = fooling_rate(clean_pred[t], pred, labels)
                    arrays[f"{attack_name}/seed{seed}/{source}/{t}"] = pred.numpy().astype(np.int16)
                if linf > args.eps + 1e-6:
                    raise RuntimeError(f"perturbation {linf * 255:.2f}/255 exceeds eps")
                row = "  ".join(f"{t}={r['rate']:.3f}" for t, r in slot[source].items())
                print(f"{attack_name} seed {seed} on {source} ({time.time() - t1:.0f}s, total "
                      f"{time.time() - t0:.0f}s): {row}", flush=True)
                save()
    results["wall_s"] = round(time.time() - t0, 1)
    save()
    return results


if __name__ == "__main__":
    main()
