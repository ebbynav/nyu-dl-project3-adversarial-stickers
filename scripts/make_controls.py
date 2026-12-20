"""Make the control patches that every trained patch is compared against (Brown et al., 2017).

* toaster_photo: a real toaster photo from the TRAIN split, resized to the patch size. Of the six train
  toaster photos we use the one with the highest mean toaster probability across all seven models, i.e.
  the most convincing natural toaster: a strong control, chosen without favouring any single model.
* noise: uniform random pixels (seed 0), the starting point of patch optimization.
* gray: a flat 0.5 grey square, which only occludes.

    python scripts/make_controls.py --scales 0.05 0.10 0.15 0.20 0.25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from advpatch.data import REPO_ROOT, TOASTER, load_split_tensors, to_float
from advpatch.models import MAIN_MODELS, get_device, load_model
from advpatch.patch import save_patch, side_for_scale

OUT_DIR = REPO_ROOT / "runs" / "patches" / "controls"


@torch.no_grad()
def most_toaster_like_photo(device: torch.device) -> tuple[torch.Tensor, int, dict[str, list[float]]]:
    images, labels = load_split_tensors("train")
    toasters = images[labels == TOASTER]
    x = to_float(toasters, device)
    probs = {}
    for name in MAIN_MODELS:
        model = load_model(name, device)
        probs[name] = model(x).softmax(1)[:, TOASTER].cpu().tolist()
        del model
    mean = torch.tensor(list(probs.values())).mean(0)
    best = int(mean.argmax())
    return toasters[best].float() / 255.0, best, probs


def resize(image: torch.Tensor, side: int) -> torch.Tensor:
    return F.interpolate(image[None], size=(side, side), mode="bilinear", antialias=True, align_corners=False)[0].clamp(0, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scales", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25])
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    photo, index, probs = most_toaster_like_photo(get_device(args.device))
    print(f"toaster photo: train toaster #{index}; mean p(toaster) per photo:",
          [round(sum(col) / len(col), 3) for col in zip(*probs.values())])
    for scale in args.scales:
        side = side_for_scale(scale)
        base = {"sources": [], "target": TOASTER, "scale": scale, "side": side, "res": side, "seed": 0}
        save_patch(args.out / f"toaster_photo_s{scale:.2f}", resize(photo, side),
                   base | {"kind": "toaster_photo", "photo_index": index})
        noise = torch.rand(3, side, side, generator=torch.Generator().manual_seed(0))
        save_patch(args.out / f"noise_s{scale:.2f}", noise, base | {"kind": "noise"})
        save_patch(args.out / f"gray_s{scale:.2f}", torch.full((3, side, side), 0.5), base | {"kind": "gray"})
    print(f"wrote controls for scales {args.scales} to {args.out}")


if __name__ == "__main__":
    main()
