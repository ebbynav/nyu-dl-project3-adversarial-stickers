"""Print sheet for E5 (physical tests): stickers at a fixed physical size on US Letter, with cut lines.

    python scripts/make_print_sheet.py                 # writes report/print/stickers_letter.pdf (+ stickers.csv)
    python scripts/make_print_sheet.py --size-cm 10    # bigger stickers

Print at 100% / "actual size" (no "fit to page"), then check the 5 cm scale bar with a ruler. Each sticker gets a
letter; the letter-to-sticker key is in stickers.csv, so photos can be labelled by letter (e.g. mug_B_60cm_0deg.jpg).
Patches are upsampled bilinearly, as in training, rather than printed as blocky 71x71 pixels.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image  # noqa: E402

from advpatch.data import REPO_ROOT  # noqa: E402
from advpatch.patch import load_patch  # noqa: E402

CM = 1 / 2.54  # inches per cm
PAGE_W, PAGE_H = 8.5, 11.0  # US Letter, inches

# (run directory under runs/patches, description). Seed 0 of each; the ensemble stickers can be added later.
STICKERS = [
    ("e3/resnet50_s0.10_full_seed0", "made on ResNet-50 (CNN), full resolution"),
    ("e3/vit_b16_s0.10_full_seed0", "made on ViT-B/16 (ViT), full resolution"),
    ("e3/deit_s_s0.10_full_seed0", "made on DeiT-S (ViT), full resolution; broadest digital transfer"),
    ("e4/resnet50_s0.10_r16_seed0", "made on ResNet-50, low frequency (16x16 parameters)"),
    ("e4/vit_b16_s0.10_r16_seed0", "made on ViT-B/16, low frequency (16x16 parameters)"),
    ("controls/toaster_photo_s0.10", "control: real toaster photo"),
    ("controls/noise_s0.10", "control: uniform random noise"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size-cm", type=float, default=8.0, help="printed side length of each sticker")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "report" / "print" / "stickers_letter.pdf")
    return p.parse_args()


def upsampled(run_dir: str, pixels: int) -> np.ndarray:
    patch, _ = load_patch(REPO_ROOT / "runs" / "patches" / run_dir / "patch.pt")
    array = (patch.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return np.asarray(Image.fromarray(array).resize((pixels, pixels), Image.BILINEAR))


def main() -> None:
    args = parse_args()
    side = args.size_cm * CM
    pixels = round(side * args.dpi)
    cols = max(1, int((PAGE_W - 1.0) // (side + 0.4)))
    rows = max(1, int((PAGE_H - 1.6) // (side + 0.55)))
    per_page = cols * rows
    gap_x = (PAGE_W - cols * side) / (cols + 1)
    gap_y = (PAGE_H - 1.0 - rows * side) / (rows + 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    key = []
    with PdfPages(args.out) as pdf:
        for page_start in range(0, len(STICKERS), per_page):
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            for i, (run_dir, description) in enumerate(STICKERS[page_start : page_start + per_page]):
                letter = chr(ord("A") + page_start + i)
                r, c = divmod(i, cols)
                left = gap_x + c * (side + gap_x)
                bottom = PAGE_H - 0.6 - (r + 1) * (side + gap_y)
                ax = fig.add_axes((left / PAGE_W, bottom / PAGE_H, side / PAGE_W, side / PAGE_H))
                ax.imshow(upsampled(run_dir, pixels), interpolation="none")
                ax.set_axis_off()
                cut = 0.08  # cut line 2 mm outside the sticker
                fig.add_artist(plt.Rectangle(((left - cut) / PAGE_W, (bottom - cut) / PAGE_H),
                                             (side + 2 * cut) / PAGE_W, (side + 2 * cut) / PAGE_H,
                                             fill=False, linewidth=0.4, edgecolor="#bdbdbd", linestyle="--"))
                fig.text((left + side / 2) / PAGE_W, (bottom - 0.22) / PAGE_H, letter, ha="center",
                         va="center", fontsize=11, fontweight="bold", color="#191919")
                key.append({"letter": letter, "patch": f"runs/patches/{run_dir}", "description": description,
                            "printed_cm": args.size_cm})
            bar = 5 * CM  # scale bar to check the printer did not rescale
            fig.add_artist(plt.Line2D([0.5 / PAGE_W, (0.5 + bar) / PAGE_W], [0.35 / PAGE_H] * 2,
                                      linewidth=1.5, color="#191919"))
            fig.text((0.6 + bar) / PAGE_W, 0.35 / PAGE_H, "5 cm: print at 100% (actual size), check with a ruler",
                     va="center", fontsize=8, color="#666666")
            pdf.savefig(fig)
            plt.close(fig)

    with open(args.out.with_name("stickers.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["letter", "patch", "description", "printed_cm"])
        writer.writeheader()
        writer.writerows(key)
    print(f"wrote {args.out.relative_to(REPO_ROOT)} ({len(STICKERS)} stickers, {per_page} per page)")


if __name__ == "__main__":
    main()
