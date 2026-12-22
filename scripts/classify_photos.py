"""Validate and score the E5 physical-photo grid."""
from __future__ import annotations

import argparse
import csv
import json
import re
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STICKERS = ("none", *"ABCDEFG")
# The printed A and B sheets were swapped in the E5 capture filenames.
PRINTED_STICKER = {sticker: sticker for sticker in STICKERS} | {"A": "B", "B": "A"}
DISTANCES = ("near", "far")
ANGLES = ("0", "45")
PHOTO_NAME = re.compile(r"([a-z0-9_-]+)_(none|[A-G])_(near|far)_(0|45)\.jpe?g")
PREDICTION_FIELDS = (
    "photo", "object", "sticker", "printed_sticker", "distance", "angle", "model",
    "top1", "top1_name", "is_toaster", "p_toaster",
)


def collect_photos(folder):
    photos = {}
    if not folder.is_dir():
        raise ValueError(f"Photo directory does not exist: {folder}")
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        match = PHOTO_NAME.fullmatch(path.stem + path.suffix.lower())
        if not match:
            raise ValueError(f"Unexpected JPEG name: {path.name}")
        key = match.groups()
        if key in photos:
            raise ValueError(f"Duplicate photo condition: {photos[key].name}, {path.name}")
        photos[key] = path
    objects = sorted({key[0] for key in photos})
    missing = sorted(set(product(objects, STICKERS, DISTANCES, ANGLES)) - photos.keys())
    print(f"Found {len(photos)} photos across {len(objects)} objects.")
    for key in missing:
        print("Missing:", "_".join(key) + ".jpg")
    if len(objects) != 6 or missing:
        raise ValueError("Expected six objects and all 32 photo conditions for each object.")
    return photos


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def predict(photos, batch_size):
    import torch
    from timm.data import ImageNetInfo

    from advpatch.data import TOASTER, preprocess, to_float
    from advpatch.models import MAIN_MODELS, get_device, load_model

    device = get_device()
    labels = ImageNetInfo()
    entries = list(photos.items())
    images = torch.stack([preprocess(path) for _, path in entries])
    rows = []
    with torch.inference_mode():
        for name in MAIN_MODELS:
            print(f"Scoring {name} on {device}", flush=True)
            model = load_model(name, device).eval()
            for start in range(0, len(images), batch_size):
                pixels = to_float(images[start:start + batch_size], device)
                probabilities = model(pixels).softmax(dim=1)
                top1 = probabilities.argmax(dim=1).tolist()
                toaster_probs = probabilities[:, TOASTER].tolist()
                for ((obj, sticker, distance, angle), path), label, prob in zip(
                    entries[start:start + batch_size], top1, toaster_probs, strict=True
                ):
                    rows.append({
                        "photo": path.name, "object": obj, "sticker": sticker, "distance": distance,
                        "angle": angle, "model": name, "top1": label,
                        "top1_name": labels.index_to_description(label),
                        "is_toaster": int(label == TOASTER), "p_toaster": prob,
                    })
            del model
    return rows, str(device)


def write_results(rows, device, args):
    import matplotlib.pyplot as plt

    from advpatch.models import DISPLAY, MAIN_MODELS

    for row in rows:
        row["printed_sticker"] = PRINTED_STICKER[row["sticker"]]
        row["is_toaster"] = int(row["is_toaster"])

    tables = args.output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    write_csv(tables / "e5_physical_predictions.csv", PREDICTION_FIELDS, rows)
    summary = []
    for sticker, model in product(STICKERS, MAIN_MODELS):
        group = [row for row in rows if row["printed_sticker"] == sticker and row["model"] == model]
        hits = sum(row["is_toaster"] for row in group)
        summary.append({"sticker": sticker, "model": model, "n": len(group), "toaster_top1": hits,
                        "toaster_rate": hits / len(group)})
    write_csv(tables / "e5_physical_summary.csv", tuple(summary[0]), summary)
    (tables / "e5_physical_config.json").write_text(json.dumps(
        {"photos": str(args.photos), "device": device, "batch_size": args.batch_size,
         "models": MAIN_MODELS, "n_predictions": len(rows), "seed": None,
         "preprocessing": "advpatch.data.preprocess",
         "capture_to_printed_sticker": PRINTED_STICKER}, indent=2
    ) + "\n")

    rates = [row["toaster_rate"] for row in summary]
    matrix = [rates[i:i + len(MAIN_MODELS)] for i in range(0, len(rates), len(MAIN_MODELS))]
    fig, ax = plt.subplots(figsize=(9, 5))
    heatmap = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(MAIN_MODELS)), [DISPLAY[name] for name in MAIN_MODELS], rotation=30, ha="right")
    ax.set_yticks(range(len(STICKERS)), ["No sticker", *STICKERS[1:]])
    ax.set(xlabel="Classifier", ylabel="Printed sticker", title="E5 physical photos")
    for y, row in enumerate(matrix):
        for x, rate in enumerate(row):
            ax.text(x, y, f"{rate:.0%}", ha="center", va="center",
                    color="white" if rate > 0.6 else "black")
    fig.colorbar(heatmap, ax=ax, label="Fraction classified as toaster")
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {len(rows)} predictions and {len(summary)} summary rows to {tables}")
    print(f"Wrote figure to {args.figure}")
    write_examples(rows, args.photos, args.figure.with_name("e5_examples.png"))


EXAMPLES = (
    ("pen_none_near_0.jpg", "Pen, no sticker"),
    ("pen_D_near_0.jpg", "Pen + D, close"),
    ("pen_D_far_0.jpg", "Pen + D, far"),
    ("sunscreen_D_near_0.jpg", "Sunscreen + D, close"),
    ("laptop_D_near_0.jpg", "Laptop + D, close"),
)


def write_examples(rows, photos, output):
    """What ResNet-50 sees (the 224-pixel centre crop of each photo) for a success, a far shot and a framing failure,
    drawn at print size (7 in wide)."""
    import matplotlib.pyplot as plt

    from advpatch.data import preprocess

    if not all((photos / filename).is_file() for filename, _ in EXAMPLES):
        return
    predictions = {(row["photo"], row["model"]): row["top1_name"] for row in rows}
    fig, axes = plt.subplots(1, len(EXAMPLES), figsize=(7.0, 1.75), layout="constrained")
    for ax, (filename, condition) in zip(axes, EXAMPLES, strict=True):
        ax.imshow(preprocess(photos / filename).permute(1, 2, 0).numpy())
        top1 = predictions[filename, "resnet50"].split(",")[0]
        ax.set_title(f"{condition}\nResNet-50: {top1}", fontsize=7.5)
        ax.set_axis_off()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=ROOT / "data/physical")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--figure", type=Path, default=ROOT / "report/figures/e5_physical.png")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check-only", action="store_true", help="Validate the photo grid without loading models.")
    parser.add_argument("--from-predictions", type=Path, help="Regenerate figures and summaries from an existing CSV.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        photos = collect_photos(args.photos)
    except ValueError as error:
        parser.error(str(error))
    if args.check_only:
        return
    if args.from_predictions:
        with args.from_predictions.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        run_config = args.from_predictions.with_name("e5_physical_config.json")
        config = json.loads(run_config.read_text())
        device, args.batch_size = config["device"], config["batch_size"]
    else:
        rows, device = predict(photos, args.batch_size)
    write_results(rows, device, args)


if __name__ == "__main__":
    main()
