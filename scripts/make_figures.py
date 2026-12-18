"""Regenerate every report figure and table from the JSON summaries in runs/eval/.

    python scripts/make_figures.py            # writes report/figures/*.png and results/tables/*.csv

Figures whose inputs do not exist yet are skipped with a note, so this can run at any stage.
Colours follow one fixed scheme: CNN sources blue, ViT sources orange, controls grey.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from advpatch.data import REPO_ROOT  # noqa: E402
from advpatch.models import DISPLAY, FAMILY, MODEL_ZOO  # noqa: E402

EVAL_DIR = REPO_ROOT / "runs" / "eval"
FIG_DIR = REPO_ROOT / "report" / "figures"
TABLE_DIR = REPO_ROOT / "results" / "tables"

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 of the reference palette
GREY, GREY_LIGHT = "#8c8c8c", "#bdbdbd"
FAMILY_COLOR = {"cnn": BLUE, "vit": ORANGE}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5,
    "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def load(name: str) -> dict | None:
    path = EVAL_DIR / f"{name}.json"
    if not path.exists():
        print(f"skip: {path.relative_to(REPO_ROOT)} not found")
        return None
    return json.loads(path.read_text())


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    print(f"wrote report/figures/{name}.png")


def table_clean() -> None:
    clean = load("clean_test")
    if clean is None:
        return
    rows = [
        {"model": DISPLAY[m], "family": FAMILY[m].upper(), "timm id": MODEL_ZOO[m],
         "top1 (%)": round(100 * r["top1"], 1)}
        for m, r in clean["clean"].items()
    ]
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLE_DIR / "clean_accuracy.csv", index=False)
    print("wrote results/tables/clean_accuracy.csv")


def patch_rows(results: dict) -> pd.DataFrame:
    """One row per (patch, target model) with the patch's metadata."""
    rows = []
    for pid, entry in results["patches"].items():
        meta = entry["meta"]
        kind = meta.get("kind") or ("+".join(meta["sources"]) if meta["sources"] else "unknown")
        for model, r in entry["results"].items():
            rows.append({"patch": pid, "kind": kind, "sources": tuple(meta["sources"]), "scale": meta["scale"],
                         "res": meta.get("res"), "side": meta.get("side"), "seed": meta.get("seed"),
                         "target_model": model, "success": r["success"], "patched_top1": r["patched_top1"]})
    return pd.DataFrame(rows)


def fig_e2_size_sweep() -> None:
    """Success vs patch area on a white-box CNN and a white-box ViT, with controls (Brown et al., Fig. 3)."""
    results = load("e2")
    if results is None:
        return
    df = patch_rows(results)
    df = df[df["patch"].str.contains("/e2/") | df["kind"].isin(["toaster_photo", "noise"])]
    targets = ["resnet50", "vit_b16"]
    lines = [  # (label, selector, colour, linestyle)
        ("patch trained on ResNet-50", lambda d: d["sources"] == ("resnet50",), BLUE, "-"),
        ("patch trained on ViT-B/16", lambda d: d["sources"] == ("vit_b16",), ORANGE, "-"),
        ("real toaster photo", lambda d: d["kind"] == "toaster_photo", GREY, "--"),
        ("random noise", lambda d: d["kind"] == "noise", GREY_LIGHT, ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, target in zip(axes, targets):
        sub = df[df["target_model"] == target]
        for label, select, color, style in lines:
            d = sub[select(sub)].sort_values("scale")
            if d.empty:
                continue
            ax.plot(100 * d["scale"], 100 * d["success"], style, color=color, marker="o", label=label)
        ax.set_title(f"Evaluated on {DISPLAY[target]}")
        ax.set_xlabel("Patch area (% of image)")
        ax.set_ylim(-2, 102)
    axes[0].set_ylabel("Targeted success (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "e2_size_sweep")
    out = df.pivot_table(index=["kind", "scale"], columns="target_model", values="success").round(4)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLE_DIR / "e2_size_sweep.csv")


def main() -> None:
    table_clean()
    fig_e2_size_sweep()


if __name__ == "__main__":
    main()
