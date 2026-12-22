"""Regenerate every report figure and table from the JSON summaries in runs/eval/.

    python scripts/make_figures.py            # writes report/figures/*.png and results/tables/*.csv

Figures whose inputs do not exist yet are skipped with a note, so this can run at any stage.
Colours follow one fixed scheme: CNN sources blue, ViT sources orange, controls grey.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from advpatch.data import REPO_ROOT
from advpatch.models import DISPLAY, FAMILY, MODEL_ZOO, ZOO_MODELS

EVAL_DIR = REPO_ROOT / "runs" / "eval"
FIG_DIR = REPO_ROOT / "report" / "figures"
TABLE_DIR = REPO_ROOT / "results" / "tables"

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 of the reference palette
GREY, GREY_LIGHT = "#8c8c8c", "#bdbdbd"
FAMILY_COLOR = {"cnn": BLUE, "vit": ORANGE}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5,
    "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


SAME_PLACEMENTS = ("split", "target", "k", "eval_seed", "max_angle", "n_images", "limit")


def load(name: str) -> dict | None:
    """runs/eval/<name>.json merged with every part file runs/eval/<name>__*.json.

    Parts evaluate disjoint subsets (more seeds, more models) with the same placements, which is checked here;
    results for the same patch from different parts are merged model by model.
    """
    paths = [p for p in [EVAL_DIR / f"{name}.json", *sorted(EVAL_DIR.glob(f"{name}__*.json"))] if p.exists()]
    if not paths:
        print(f"skip: runs/eval/{name}.json not found")
        return None
    merged = None
    for path in paths:
        part = json.loads(path.read_text())
        if merged is None:
            merged = {"config": part["config"], "clean": dict(part["clean"]), "patches": {}, "parts": []}
        mismatch = [k for k in SAME_PLACEMENTS if part["config"].get(k) != merged["config"].get(k)]
        if mismatch:
            raise ValueError(f"{path.name} was evaluated with different {mismatch} than {merged['parts'][0]}")
        merged["clean"].update(part["clean"])
        for pid, entry in part["patches"].items():
            slot = merged["patches"].setdefault(pid, {"meta": entry["meta"], "results": {}})
            slot["results"].update(entry["results"])
        merged["parts"].append(path.name)
    return merged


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


BLUE_RAMP = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORDER = ["resnet50", "densenet121", "effnet_b0", "convnext_t", "swin_t", "deit_s", "vit_b16"]
ENSEMBLE_LABEL = {"cnn4": "4 CNNs", "vit3": "3 ViTs", "mix4": "R50+D121+ViT-B+DeiT-S",
                  "rec3": "ResNet-50 x 3 recipes", "arch3": "R50+D121+EffNet-B0"}


def source_name(sources: tuple) -> str:
    """Short source label: a single model's display name or an ensemble's name."""
    members = {
        ("resnet50", "densenet121", "convnext_t", "effnet_b0"): "cnn4",
        ("vit_b16", "deit_s", "swin_t"): "vit3",
        ("resnet50", "densenet121", "vit_b16", "deit_s"): "mix4",
        ("resnet50", "resnet50_tv2", "resnet50_a1"): "rec3",
        ("resnet50", "densenet121", "effnet_b0"): "arch3",
    }
    if len(sources) == 1:
        return sources[0]
    return members.get(tuple(sources), "+".join(sources))


def fig_e3_transfer() -> None:
    """Transfer matrix: rows = sticker source, columns = evaluated model, mean success over seeds."""
    results = load("e3")
    if results is None:
        return
    df = patch_rows(results)
    df["source"] = df["sources"].map(source_name)
    mean = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="mean")
    std = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="std")
    seeds = df.groupby("source")["seed"].nunique()
    rows = [m for m in ORDER if m in mean.index] + [e for e in ENSEMBLE_LABEL if e in mean.index]
    cols = [m for m in ORDER if m in mean.columns]
    mean, std = mean.loc[rows, cols], std.reindex(index=rows, columns=cols)

    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(rows) + 1.2))
    ylabels = [(DISPLAY.get(r) or ENSEMBLE_LABEL[r]) + f" (n={seeds[r]})" for r in rows]
    draw_heatmap(ax, mean, ylabels)
    n_single = sum(r in ORDER for r in rows)
    if n_single < len(rows):
        ax.axhline(n_single - 0.5, color="white", linewidth=3)
    ax.set_title("Targeted success (%) of 10%-area toaster stickers", loc="left")
    save(fig, "e3_transfer_matrix")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (100 * mean).round(1).to_csv(TABLE_DIR / "e3_transfer_mean.csv")
    (100 * std).round(1).to_csv(TABLE_DIR / "e3_transfer_std.csv")


def draw_heatmap(ax, mean: pd.DataFrame, ylabels: list[str], fontsize: float = 7.5) -> None:
    """Success matrix (fractions) as a single-hue heatmap with the percentage printed in every cell."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    ax.imshow(100 * mean.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            v = 100 * mean.iat[i, j]
            if pd.isna(v):  # not evaluated
                continue
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=fontsize, color="white" if v >= 55 else TEXT)
    ax.set_xticks(range(mean.shape[1]), [DISPLAY[c] for c in mean.columns], rotation=35, ha="right")
    ax.set_yticks(range(mean.shape[0]), ylabels)
    ax.set_xlabel("Evaluated on")
    ax.set_ylabel("Sticker trained on")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# Recipe study: classic recipes first, the two modern ResNet-50s next to the heavy-recipe models, and the second
# pair (DeiT-S and ViT-S AugReg: one ViT-S/16 architecture, two recipes) side by side.
RECIPE_ORDER = ["resnet50", "densenet121", "effnet_b0", "resnet50_tv2", "resnet50_a1", "convnext_t", "swin_t",
                "deit_s", "vit_s_augreg", "vit_b16"]
RECIPE_PAIRS = ("ResNet-50", "DeiT-S", "ViT-S")  # labels drawn in bold


def fig_recipe() -> None:
    """Transfer matrix of the E3 single-model stickers plus stickers from the same architectures trained with other
    recipes: ResNet-50 (torchvision 2021, timm A1) and ViT-S/16 (AugReg, next to DeiT-S), all evaluated on every
    model of the matrix. Rows that share an architecture differ only in the training recipe."""
    recipe, e3, zoo = load("recipe"), load("e3"), load("zoo")
    if recipe is None or e3 is None:
        return
    parts = [patch_rows(e3), patch_rows(recipe)] + ([patch_rows(zoo)] if zoo else [])
    df = pd.concat(parts, ignore_index=True)
    df = df[df["sources"].map(len) == 1]
    df = df.drop_duplicates(["patch", "target_model"])
    df["source"] = df["sources"].map(lambda s: s[0])
    mean = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="mean")
    std = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="std")
    seeds = df.groupby("source")["seed"].nunique()
    rows = [m for m in RECIPE_ORDER if m in mean.index]
    cols = [m for m in RECIPE_ORDER if m in mean.columns]
    mean, std = mean.reindex(index=rows, columns=cols), std.reindex(index=rows, columns=cols)

    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.3))
    draw_heatmap(ax, mean, [f"{DISPLAY[r]} (n={seeds[r]})" for r in rows])
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        if label.get_text().startswith(RECIPE_PAIRS):
            label.set_fontweight("bold")
            label.set_color(TEXT)
    ax.set_title("Same architecture, different training recipes: targeted success (%)", loc="left")
    save(fig, "recipe_transfer_matrix")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (100 * mean).round(1).to_csv(TABLE_DIR / "recipe_transfer_mean.csv")
    (100 * std).round(1).to_csv(TABLE_DIR / "recipe_transfer_std.csv")


FULL_RES = 71  # side of a 10%-area sticker; "full" parameterization


def fig_e4_lowres() -> None:
    """Success against the sticker's parameter resolution r: on its own source model(s), and averaged over
    the unseen CNNs and unseen ViTs. Full-resolution points are the matching E3 stickers (same seeds)."""
    from advpatch.models import CNNS, VITS

    e4, e3 = load("e4"), load("e3")
    if e4 is None or e3 is None:
        return
    low = patch_rows(e4)
    full = patch_rows(e3)
    full = full[full["sources"].isin(set(low["sources"])) & full["seed"].isin(set(low["seed"]))].copy()
    full["res"] = FULL_RES
    df = pd.concat([low, full], ignore_index=True)
    df["res"] = df["res"].fillna(FULL_RES).replace(0, FULL_RES).astype(int)
    sources = [s for s in [("resnet50",), ("vit_b16",)] if s in set(df["sources"])]
    sources += sorted(s for s in set(df["sources"]) if len(s) > 1)

    resolutions = sorted(df["res"].unique())
    xpos = {r: i for i, r in enumerate(resolutions)}
    fig, axes = plt.subplots(1, len(sources), figsize=(2.3 * len(sources), 1.4), sharey=True, squeeze=False)
    table = []
    for ax, src in zip(axes[0], sources):
        d = df[df["sources"] == src]
        groups = [  # (label, target models, colour, style)
            ("its own model(s)", list(src), TEXT, "-"),
            ("unseen CNNs (mean)", [m for m in CNNS if m not in src], BLUE, "--"),
            ("unseen ViTs (mean)", [m for m in VITS if m not in src], ORANGE, "--"),
        ]
        for offset, (label, targets, color, style) in zip((0.0, -0.08, 0.08), groups):  # dodge overlapping bars
            if not targets:
                continue
            per_seed = d[d["target_model"].isin(targets)].groupby(["res", "seed"])["success"].mean()
            stats = per_seed.groupby("res").agg(["mean", "std", "count"]).reindex(resolutions)
            x = [xpos[r] + offset for r in stats.index]
            ax.errorbar(x, 100 * stats["mean"], yerr=100 * stats["std"].fillna(0), fmt=style, marker="o",
                        color=color, capsize=2.5, label=label)
            for r, row in stats.iterrows():
                table.append({"source": source_name(src), "targets": label, "res": r, "mean": round(100 * row["mean"], 1),
                              "std": round(100 * row["std"], 1) if row["count"] > 1 else None, "seeds": int(row["count"])})
        n_seeds = d["seed"].nunique()
        if len(src) == 1:
            title = f"Trained on {DISPLAY.get(src[0])}\n(n={n_seeds} seeds)"
        else:  # the member list is too long for one panel-wide line
            title = f"Trained on the {len(src)}-model ensemble\n({ENSEMBLE_LABEL.get(source_name(src), source_name(src))}; n={n_seeds})"
        ax.set_title(title, fontsize=8)
        ax.set_xticks(range(len(resolutions)), [f"{r}\n(full)" if r == FULL_RES else str(r) for r in resolutions])
        ax.set_ylim(-2, 102)
    axes[0][len(sources) // 2].set_xlabel("Parameter resolution r (r x r)")
    axes[0][0].set_ylabel("Targeted success (%)")
    axes[0][len(sources) // 2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.52), ncol=3, fontsize=7.5,
                                      handlelength=2.5, columnspacing=1.5)
    save(fig, "e4_lowres")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(TABLE_DIR / "e4_lowres.csv", index=False)


ENSEMBLE_ORDER = ["cnn4", "vit3", "mix4", "rec3", "arch3"]


def fig_transfer_all() -> None:
    """The report's main matrix: every single-model sticker source (main models and recipe twins, twins next to
    their originals) and every ensemble, on every model they were evaluated on. Outlined cells are the sticker's own
    training model(s) (white-box); blank cells were not evaluated."""
    from matplotlib.patches import Rectangle

    df = all_rows("e3", "recipe", "zoo")
    if df.empty:
        return
    mean = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="mean")
    std = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="std")
    seeds = df.groupby("source")["seed"].nunique()
    members = df.drop_duplicates("source").set_index("source")["sources"]
    singles = [m for m in RECIPE_ORDER if m in mean.index]
    ensembles = [e for e in ENSEMBLE_ORDER if e in mean.index]
    rows, cols = singles + ensembles, [m for m in RECIPE_ORDER if m in mean.columns]
    mean, std = mean.reindex(index=rows, columns=cols), std.reindex(index=rows, columns=cols)

    fig, ax = plt.subplots(figsize=(5.4, 0.175 * len(rows) + 0.35))  # with its labels about 7 in wide: print at 100%
    labels = [f"{DISPLAY.get(r) or ENSEMBLE_LABEL[r]} (n={seeds[r]})" for r in rows]
    draw_heatmap(ax, mean, labels, fontsize=7)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if c in members[r]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.2))
    if ensembles:
        ax.axhline(len(singles) - 0.5, color="white", linewidth=4)
    for label in ax.get_yticklabels()[: len(singles)] + ax.get_xticklabels():
        if label.get_text().startswith(RECIPE_PAIRS):
            label.set_fontweight("bold")
            label.set_color(TEXT)
    ax.set_title("Targeted success (%) of 10%-area toaster stickers; outlined: trained on", loc="left")
    save(fig, "transfer_matrix_all")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (100 * mean).round(1).to_csv(TABLE_DIR / "transfer_all_mean.csv")
    (100 * std).round(1).to_csv(TABLE_DIR / "transfer_all_std.csv")


def all_rows(*names: str) -> pd.DataFrame:
    """patch_rows of several result sets (and their part files), one row per (patch, target model)."""
    parts = [patch_rows(r) for r in (load(n) for n in names) if r is not None]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["patch", "target_model"])
    df["source"] = df["sources"].map(source_name)
    return df


def clean_top1(*names: str) -> dict:
    out = {}
    for r in (load(n) for n in names):
        if r is not None:
            out.update({m: v["top1"] for m, v in r["clean"].items() if isinstance(v, dict) and "top1" in v})
    return out


# Recipe zoo: every ResNet-50 in the study, as a target, grouped by the lineage of its training recipe (from the
# model cards, see RECIPE_NOTES): classic SGD/cross-entropy recipes (torchvision 2016, Gluon, AugMix, and the
# semi-supervised models fine-tuned on ImageNet-1k), torchvision's 2021 recipe, and timm's recipes.
R50_GROUPS = [
    ("Classic recipes", ["resnet50", "resnet50_gluon", "resnet50_am", "resnet50_ssl", "resnet50_swsl"]),
    ("torchvision 2021", ["resnet50_tv2"]),
    ("timm recipes", ["resnet50_ra", "resnet50_a3", "resnet50_a2", "resnet50_d", "resnet50_a1"]),
]
R50_TARGETS = [t for _, ts in R50_GROUPS for t in ts]
ZOO_GROUPS = [  # (sticker sources, legend label, colour, marker)
    (("resnet50",), "ResNet-50 (torchvision) stickers", BLUE, "o"),
    (("resnet50_a1",), "ResNet-50 (A1, timm) stickers", ORANGE, "s"),
    (("convnext_t", "swin_t"), "ConvNeXt-T and Swin-T stickers", AQUA, "D"),
]


def fig_zoo() -> None:
    """Which stickers fool each ResNet-50? Every set of ResNet-50 weights (same architecture; recipe and data differ),
    grouped by recipe lineage, against stickers from the classic ResNet-50, the timm A1 ResNet-50, and two
    modern-recipe architectures. Error bars: std over stickers (seeds; 6 = 2 sources x 3 seeds). Also writes the
    full source x target table and every model's clean accuracy."""
    df = all_rows("e3", "recipe", "zoo")
    if df.empty or not df["target_model"].isin(ZOO_MODELS).any():
        print("skip: zoo results not found")
        return
    df = df[df["sources"].map(len) == 1]
    clean = clean_top1("clean_test", "recipe", "zoo")
    have = set(df["target_model"])
    y, labels, headers, pos = {}, [], [], 0  # top to bottom: header row, then that group's targets
    for group, targets in R50_GROUPS:
        targets = [t for t in targets if t in have]
        if not targets:
            continue
        headers.append(pos)
        labels.append(group)
        pos += 1
        for t in sorted(targets, key=lambda t: -clean.get(t, 0)):
            y[t] = pos
            labels.append(f"{DISPLAY[t]}  {100 * clean[t]:.1f}%" if t in clean else DISPLAY[t])
            pos += 1

    fig, ax = plt.subplots(figsize=(3.4, 0.15 * pos + 0.15))  # with labels and legend about 7 in wide
    spans = {}
    for k, (sources, label, color, marker) in enumerate(ZOO_GROUPS):
        d = df[df["source"].isin(sources) & df["target_model"].isin(y)]
        stats = d.groupby("target_model")["success"].agg(["mean", "std", "count"])
        if stats.empty:
            continue
        ys = [y[t] + (k - 1) * 0.24 for t in stats.index]
        ax.errorbar(100 * stats["mean"], ys, xerr=100 * stats["std"].fillna(0), fmt=marker, color=color,
                    markersize=4.5, capsize=2, linewidth=1, label=f"{label} (n={int(stats['count'].max())})")
        for t, m in stats["mean"].items():
            spans.setdefault(t, []).append(100 * m)
    for t, xs in spans.items():
        ax.plot([min(xs), max(xs)], [y[t], y[t]], color=GREY_LIGHT, linewidth=1, zorder=0)
    ax.set_yticks(range(pos), labels)
    for i in headers:
        tick = ax.get_yticklabels()[i]
        tick.set_fontweight("bold")
        tick.set_color(TEXT)
        if i:
            ax.axhline(i - 0.5, color=TEXT_2, linewidth=0.6)
    ax.set_ylim(pos - 0.5, -0.5)
    ax.set_xlabel("Targeted success on this ResNet-50 (%)")
    ax.set_xlim(-2, 102)
    ax.set_title("Eleven ResNet-50s as targets (clean top-1 on our test split)", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1, frameon=False, fontsize=7.5,
              handletextpad=0.3, labelspacing=0.9)
    ax.set_axisbelow(True)
    save(fig, "zoo_resnet50_targets")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    mean = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="mean")
    (100 * mean).round(1).to_csv(TABLE_DIR / "zoo_transfer_mean.csv")
    pd.Series({DISPLAY[m]: round(100 * v, 1) for m, v in clean.items() if m in DISPLAY}, name="top1").to_csv(
        TABLE_DIR / "clean_accuracy_all.csv")


ENSEMBLE_COMPARE = [  # (source, colour, marker)
    ("resnet50", GREY, "o"), ("arch3", BLUE, "s"), ("rec3", ORANGE, "D")]
HELD_OUT = ["convnext_t", "swin_t", "deit_s", "vit_s_augreg", "vit_b16", "convnext_t_22k", "vit_s_augreg21k"]


def fig_ensembles() -> None:
    """Recipe-diverse vs architecture-diverse ensembles of the same size: three ResNet-50 recipes (rec3) against
    ResNet-50 + DenseNet-121 + EfficientNet-B0 (arch3), both containing the classic ResNet-50, on targets that
    neither ensemble trained on. The classic ResNet-50 sticker alone is the reference."""
    df = all_rows("e3", "recipe", "zoo")
    if df.empty or not {"rec3", "arch3"} <= set(df["source"]):
        print("skip: rec3/arch3 results not found")
        return
    targets = [t for t in HELD_OUT if t in set(df["target_model"])]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    table = []
    for k, (source, color, marker) in enumerate(ENSEMBLE_COMPARE):
        d = df[(df["source"] == source) & df["target_model"].isin(targets)]
        stats = d.groupby("target_model")["success"].agg(["mean", "std", "count"]).reindex(targets)
        x = [i + (k - 1) * 0.2 for i in range(len(targets))]
        label = DISPLAY.get(source) or ENSEMBLE_LABEL[source]
        ax.errorbar(x, 100 * stats["mean"], yerr=100 * stats["std"].fillna(0), fmt=marker, color=color,
                    markersize=5, capsize=2.5, linewidth=1, label=f"{label} (n={int(stats['count'].max())})")
        for t, row in stats.iterrows():
            table.append({"source": source, "target": t, "mean": round(100 * row["mean"], 1),
                          "std": round(100 * row["std"], 1), "seeds": row["count"]})
    ax.set_xticks(range(len(targets)), [DISPLAY[t].replace(" (", "\n(") for t in targets])
    ax.set_ylabel("Targeted success (%)")
    ax.set_title("Held-out models: recipe-diverse vs architecture-diverse ensemble", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=7,
              handletextpad=0.2, columnspacing=1.2)
    ax.set_axisbelow(True)
    save(fig, "ensembles_recipe_vs_arch")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(TABLE_DIR / "ensembles_recipe_vs_arch.csv", index=False)


ATTACK_LABEL = {"pgd": "PGD", "mifgsm": "MI-FGSM", "difgsm": "DI-FGSM"}


def spearman_ci_by_source(items, x: dict, y: dict, source, key: str, n: int = 2000) -> tuple[float, float, float]:
    """Spearman rho of x[i] against y[i] over ``items``, with a 95% interval from resampling source models.

    Items that share a source model (the pairs of one noise source, the three seeds of one sticker source) are not
    independent, so the bootstrap draws whole source models with replacement, as for the predictors in stats.py.
    """
    import zlib

    import numpy as np
    from scipy.stats import spearmanr

    items = list(items)
    rho = float(spearmanr([x[i] for i in items], [y[i] for i in items]).statistic)
    groups: dict = {}
    for i in items:
        groups.setdefault(source(i), []).append(i)
    names = sorted(groups)
    rng = np.random.default_rng([0, zlib.crc32(key.encode())])
    draws = []
    for _ in range(n):
        pick = [i for s in rng.choice(names, len(names)) for i in groups[s]]
        xs, ys = [x[i] for i in pick], [y[i] for i in pick]
        if len(set(xs)) > 1 and len(set(ys)) > 1:
            draws.append(spearmanr(xs, ys).statistic)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return rho, float(lo), float(hi)


def block_means(matrix: pd.DataFrame) -> dict:
    """Mean off-diagonal value of a source x target matrix within and across the CNN/ViT families."""
    out = {}
    for src_fam in ("cnn", "vit"):
        for tgt_fam in ("cnn", "vit"):
            vals = [matrix.at[s, t] for s in matrix.index for t in matrix.columns
                    if s != t and FAMILY[s] == src_fam and FAMILY[t] == tgt_fam]
            out[f"{src_fam}->{tgt_fam}"] = sum(vals) / len(vals) if vals else float("nan")
    return out


def fig_e1_noise_transfer() -> None:
    """E1: 7x7 fooling-rate matrices of eps = 4/255 noise, one panel per attack (mean over seeds)."""
    path = EVAL_DIR / "e1.json"
    if not path.exists():
        print("skip: runs/eval/e1.json not found")
        return
    e1 = json.loads(path.read_text())
    attacks = [a for a in ATTACK_LABEL if a in e1["results"]]
    if not attacks:
        print("skip: runs/eval/e1.json has no finished attacks yet")
        return
    fig, axes = plt.subplots(1, len(attacks), figsize=(3.3 * len(attacks), 3.2), sharey=True)
    axes = [axes] if len(attacks) == 1 else list(axes)
    rows, groups = [], []
    for ax, attack in zip(axes, attacks):
        mean = pd.DataFrame(e1["results"][attack]).T  # rows = source, columns = target
        order = [m for m in ORDER if m in mean.index and m in mean.columns]
        mean = mean.loc[order, order]
        seeds = len(e1["per_seed"][attack])
        draw_heatmap(ax, mean, [DISPLAY[m] for m in order])
        ax.set_title(f"{ATTACK_LABEL[attack]} (n={seeds} seed{'s' if seeds > 1 else ''})", loc="left")
        ax.set_ylabel("Noise crafted on" if ax is axes[0] else "")
        for s in order:
            for t in order:
                rows.append({"attack": attack, "source": s, "target": t, "fooling_rate": round(100 * mean.at[s, t], 1)})
        groups.append({"attack": attack, **{k: round(100 * v, 1) for k, v in block_means(mean).items()}})
    fig.suptitle(f"Untargeted fooling rate (%) of L-inf noise, eps = {round(e1['config']['eps'] * 255)}/255, "
                 f"{e1['config']['n_images']} images", x=0.01, y=1.04, ha="left", fontsize=9.5)
    save(fig, "e1_noise_transfer")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLE_DIR / "e1_noise_transfer.csv", index=False)
    # Family blocks (off-diagonal means), with the E3 stickers alongside for the noise-vs-sticker comparison.
    e3 = load("e3")
    if e3 is not None:
        df = patch_rows(e3)
        df = df[df["sources"].map(len) == 1]
        df["source"] = df["sources"].map(lambda s: s[0])
        sticker = df.pivot_table(index="source", columns="target_model", values="success", aggfunc="mean")
        order = [m for m in ORDER if m in sticker.index]
        groups.append({"attack": "sticker (E3, targeted)",
                       **{k: round(100 * v, 1) for k, v in block_means(sticker.loc[order, order]).items()}})
    pd.DataFrame(groups).to_csv(TABLE_DIR / "e1_family_blocks.csv", index=False)
    if e3 is not None:  # does a pair that shares noise also share stickers? (42 off-diagonal source -> target pairs)
        pairs = [(s, t) for s in order for t in order if s != t]
        corr = []
        for attack in attacks:
            noise = {(s, t): e1["results"][attack][s][t] for s, t in pairs}
            stick = {(s, t): sticker.at[s, t] for s, t in pairs}
            rho, lo, hi = spearman_ci_by_source(pairs, noise, stick, lambda st: st[0], f"e1:{attack}")
            corr.append({"attack": attack, "spearman_vs_sticker": round(rho, 3), "ci_low": round(lo, 3),
                         "ci_high": round(hi, 3), "pairs": len(pairs), "source_models": len(order)})
        pd.DataFrame(corr).to_csv(TABLE_DIR / "e1_noise_vs_sticker.csv", index=False)


DEFENSE_LABEL = {"none": "none", "jpeg75": "JPEG q75", "jpeg50": "JPEG q50", "blur1": "blur σ=1",
                 "blur2": "blur σ=2", "lgs": "LGS"}


def fig_e6_defenses() -> None:
    """E6: sticker success under each input-transformation defense (white-box and transferred), and its clean cost."""
    path = EVAL_DIR / "e6.json"
    if not path.exists():
        print("skip: runs/eval/e6.json not found")
        return
    e6 = json.loads(path.read_text())
    defenses = [d for d in DEFENSE_LABEL if d in e6["clean"]]
    rows = []
    for pid, entry in e6["patches"].items():
        source = entry["meta"]["sources"][0]
        for d, per_model in entry["results"].items():
            for m, r in per_model.items():
                rows.append({"patch": pid, "source": source, "seed": entry["meta"].get("seed"), "defense": d,
                             "target": m, "white_box": m == source, "success": r["success"],
                             "patched_top1": r["patched_top1"]})
    df = pd.DataFrame(rows)
    # Average over targets within each sticker first, then over stickers (each sticker counts once).
    per_patch = df.groupby(["defense", "white_box", "patch"])["success"].mean().reset_index()
    summary = per_patch.groupby(["defense", "white_box"])["success"].agg(["mean", "std", "count"]).reset_index()
    clean = {d: sum(r["top1"] for r in e6["clean"][d].values()) / len(e6["clean"][d]) for d in defenses}

    fig, ax = plt.subplots(figsize=(6.6, 1.6))
    width = 0.27
    series = [("white-box (sticker's own model)", True, BLUE), ("transferred (other 6 models)", False, ORANGE)]
    for k, (label, wb, color) in enumerate(series):
        s = summary[summary["white_box"] == wb].set_index("defense").reindex(defenses)
        # no error bars: the spread is across very different stickers (see e6_white_box_by_source.csv), not noise
        ax.bar([i + (k - 1) * width for i in range(len(defenses))], 100 * s["mean"], width, color=color, label=label)
    ax.bar([i + width for i in range(len(defenses))], [100 * clean[d] for d in defenses], width, color=GREY_LIGHT,
           label="clean top-1 accuracy (mean of 7 models)")
    for i, d in enumerate(defenses):
        ax.text(i + width, 100 * clean[d] + 1.5, f"{100 * clean[d]:.0f}", ha="center", fontsize=6.5, color=TEXT_2)
    ax.set_xticks(range(len(defenses)), [DEFENSE_LABEL[d] for d in defenses])
    ax.set_ylabel("Success or accuracy (%)", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_title("Toaster-sticker success under cheap input defenses (999 images x 2 placements)",
                 loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5, handletextpad=0.4)
    ax.set_axisbelow(True)
    save(fig, "e6_defenses")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table = summary.pivot_table(index="defense", columns="white_box", values="mean").reindex(defenses)
    table.columns = ["transfer_success" if not c else "white_box_success" for c in table.columns]
    table["clean_top1"] = [clean[d] for d in defenses]
    (100 * table).round(1).to_csv(TABLE_DIR / "e6_defenses.csv")
    # Which stickers survive? Each sticker's high-frequency share (the same definition as E4: spectral power above a
    # quarter of the highest frequency) against its white-box success under each defense, over the 21 stickers.
    from advpatch.patch import high_frequency_share, load_patch

    # The upper-half cutoff is a sensitivity check: the conclusion for JPEG depends on the definition.
    patches = {pid: load_patch(REPO_ROOT / pid / "patch.pt")[0] for pid in e6["patches"]}
    source_of = {pid: entry["meta"]["sources"][0] for pid, entry in e6["patches"].items()}
    wb = df[df["white_box"]]
    freq = []
    for cutoff in (0.25, 0.5):
        hf = {pid: high_frequency_share(t, cutoff) for pid, t in patches.items()}
        for d in defenses[1:]:
            sub = wb[wb["defense"] == d]
            success = dict(zip(sub["patch"], sub["success"]))
            key = f"e6:{d}" if cutoff == 0.25 else f"e6:{d}:cutoff{cutoff}"
            rho, lo, hi = spearman_ci_by_source(list(success), hf, success, source_of.get, key)
            freq.append({"defense": d, "cutoff": cutoff, "spearman_highfreq_vs_success": round(rho, 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3), "stickers": len(sub),
                         "source_models": sub["source"].nunique()})
    pd.DataFrame(freq).to_csv(TABLE_DIR / "e6_frequency_vs_survival.csv", index=False)
    per_source = 100 * wb.pivot_table(index="source", columns="defense", values="success", aggfunc="mean")
    per_source = per_source.reindex(index=[m for m in ORDER if m in per_source.index], columns=defenses).round(1)
    hf = pd.Series({pid: high_frequency_share(t) for pid, t in patches.items()})
    per_source["hf_share"] = hf.groupby(hf.index.map(source_of)).mean().round(3)
    per_source.to_csv(TABLE_DIR / "e6_white_box_by_source.csv")


GALLERY_STICKERS = ["resnet50", "densenet121", "effnet_b0", "convnext_t", "swin_t", "deit_s", "vit_b16", "resnet50_a1"]


def fig_gallery() -> None:
    """What the stickers look like: three test images with the ResNet-50 sticker (seed 0) at their first evaluation
    placement, labelled with the predictions saved by the evaluation (no model is run here), and the seed-0
    sticker of eight sources."""
    import numpy as np
    from matplotlib.gridspec import GridSpec
    from timm.data import ImageNetInfo

    from advpatch.data import IMAGE_DIR, TOASTER, load_splits, preprocess
    from advpatch.evaluate import EVAL_SEED, fixed_placements
    from advpatch.patch import apply_patch, load_patch

    pid = "runs/patches/e3/resnet50_s0.10_full_seed0"
    npz_path = EVAL_DIR / "e3.npz"
    if not npz_path.exists() or not (REPO_ROOT / pid / "patch.pt").exists():
        print("skip: gallery needs runs/eval/e3.npz and the ResNet-50 seed-0 sticker")
        return
    preds = np.load(npz_path)
    labels = preds["labels"]
    test = [(rel, y) for rel, y in load_splits()["test"] if y != TOASTER]
    n = len(test)
    assert n == len(labels) and all(y == labels[i] for i, (_, y) in enumerate(test))
    own = preds[f"{pid}/resnet50"][0]  # placement 0 of every image
    other = preds[f"{pid}/vit_b16"][0]
    # skip tench (class 0): its photos usually show the angler's face
    hits_own = np.flatnonzero((own == TOASTER) & (labels != 0))
    # two images where the sticker also fools ViT-B/16 and one where it does not
    picks = [*hits_own[other[hits_own] == TOASTER][:2], *hits_own[other[hits_own] != TOASTER][:1]]
    patch, _ = load_patch(REPO_ROOT / pid / "patch.pt")
    placement = fixed_placements(n, 2, 0.10, EVAL_SEED, 22.5)
    info = ImageNetInfo()
    name = lambda c: info.index_to_description(int(c)).split(",")[0]

    fig = plt.figure(figsize=(6.4, 2.3))
    left = GridSpec(1, 3, left=0.005, right=0.655, top=0.9, bottom=0.17, wspace=0.05)
    for k, i in enumerate(picks):
        x = preprocess(IMAGE_DIR / test[i][0]).float().unsqueeze(0) / 255
        patched = apply_patch(x, patch, placement[i:i + 1])[0].permute(1, 2, 0).clamp(0, 1).numpy()
        ax = fig.add_subplot(left[0, k])
        ax.imshow(patched)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"true class: {name(labels[i])}", fontsize=6.5, loc="left", pad=2)
        ax.set_xlabel(f"ResNet-50: {name(own[i])}\nViT-B/16: {name(other[i])}", fontsize=6.5, loc="left", labelpad=2)
    right = GridSpec(3, 3, left=0.68, right=0.995, top=0.93, bottom=0.07, wspace=0.08, hspace=0.38)
    for k, src in enumerate(GALLERY_STICKERS):
        folder = "recipe" if src.startswith("resnet50_") else "e3"
        path = REPO_ROOT / f"runs/patches/{folder}/{src}_s0.10_full_seed0/patch.png"
        if not path.exists():
            continue
        ax = fig.add_subplot(right[k // 3, k % 3])
        ax.imshow(plt.imread(path), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(DISPLAY[src], fontsize=6, pad=1.5)
    save(fig, "sticker_gallery")

def main() -> None:
    table_clean()
    fig_e1_noise_transfer()
    fig_e6_defenses()
    fig_e2_size_sweep()
    fig_e3_transfer()
    fig_recipe()
    fig_e4_lowres()
    fig_transfer_all()
    fig_zoo()
    fig_ensembles()
    fig_gallery()


if __name__ == "__main__":
    main()
