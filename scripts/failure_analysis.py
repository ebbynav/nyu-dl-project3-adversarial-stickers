"""Failure analysis of the E3 toaster stickers, from the per-image predictions saved by evaluate.py (runs/eval/*.npz).

  PYTHONPATH=src python scripts/failure_analysis.py

1. White-box failures: which true classes resist a sticker on the very model it was trained on, and what the model
   predicts instead.
2. Uncertainty: transfer success on images the target model classifies correctly vs. incorrectly without a sticker.
3. Near misses: when a sticker does not reach "toaster", which classes gain predictions, compared with the noise,
   grey and real-toaster-photo controls of the same size (E2).

Writes results/tables/failure_*.csv, results/tables/failure_summary.json and report/figures/failure_analysis.png.
Uses the single-model E3 stickers (7 sources x 3 seeds, all on all 7 models, 2 fixed placements per image).
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from make_figures import BLUE, DISPLAY, EVAL_DIR, GREY, ORANGE, ORDER, TABLE_DIR, TEXT, TEXT_2, plt, save
from timm.data import ImageNetInfo

TARGET = 859  # toaster
CONTROLS = {"noise_s0.10": "random-noise sticker", "gray_s0.10": "grey sticker",
            "toaster_photo_s0.10": "real toaster photo"}
_info = ImageNetInfo()


def class_name(i: int) -> str:
    return _info.index_to_description(int(i)).split(",")[0]


def load_e3_predictions() -> dict[tuple[str, int, str], np.ndarray]:
    """(source model, seed, target model) -> predicted classes, shape (placements, images)."""
    pat = re.compile(r"runs/patches/e3/(\w+?)_s0\.10_full_seed(\d+)/(\w+)$")
    preds = {}
    for f in sorted(EVAL_DIR.glob("e3*.npz")):
        z = np.load(f)
        for key in z:
            m = pat.match(key)
            if m and m.group(1) in ORDER and m.group(3) in ORDER:
                preds[(m.group(1), int(m.group(2)), m.group(3))] = z[key].astype(int)
    return preds


def whitebox_failures(preds, labels) -> tuple[pd.DataFrame, dict]:
    hits = [(preds[k] == TARGET) for k in preds if k[0] == k[2]]
    per_image = np.stack(hits).mean(axis=(0, 1))
    df = (pd.DataFrame({"class_id": labels, "success": per_image}).groupby("class_id")["success"]
          .agg(["mean", "size"]).reset_index().rename(columns={"mean": "whitebox_success", "size": "n_images"}))
    df["class"] = df["class_id"].map(class_name)
    df["whitebox_success"] = (100 * df["whitebox_success"]).round(1)
    df = df.sort_values(["whitebox_success", "class_id"])[["class_id", "class", "n_images", "whitebox_success"]]

    kept = missed = 0
    for k, p in preds.items():
        if k[0] != k[2]:
            continue
        miss = p != TARGET
        missed += int(miss.sum())
        kept += int((p == labels[None, :])[miss].sum())
    summary = {"whitebox_success_pct": round(100 * float(per_image.mean()), 2),
               "whitebox_trials": int(sum(h.size for h in hits)),
               "whitebox_failures": missed,
               "failures_keeping_true_label_pct": round(100 * kept / max(missed, 1), 1),
               "classes_with_any_failure": int((df["whitebox_success"] < 100).sum())}
    return df, summary


def uncertainty(preds, labels, clean) -> pd.DataFrame:
    rows = []
    for tgt in ORDER:
        ok = clean[f"clean/{tgt}"].astype(int) == labels
        per_seed = []
        for seed in sorted({k[1] for k in preds}):
            hits = np.stack([preds[(s, seed, tgt)] == TARGET for s in ORDER if s != tgt and (s, seed, tgt) in preds])
            per_seed.append((hits[:, :, ok].mean(), hits[:, :, ~ok].mean()))
        per_seed = 100 * np.array(per_seed)
        rows.append({"target": tgt, "n_clean_correct": int(ok.sum()), "n_clean_wrong": int((~ok).sum()),
                     "success_clean_correct": round(per_seed[:, 0].mean(), 1),
                     "success_clean_wrong": round(per_seed[:, 1].mean(), 1),
                     "ratio": round(per_seed[:, 1].mean() / per_seed[:, 0].mean(), 2),
                     "ratio_std_over_seeds": round((per_seed[:, 1] / per_seed[:, 0]).std(ddof=1), 2)})
    return pd.DataFrame(rows)


def class_gain(arrays, clean) -> dict[int, float]:
    """Change in how often each class (other than toaster) is predicted, vs. the same model without a sticker,
    per 1000 stickered images."""
    gain, total = Counter(), 0
    for tgt, p in arrays:
        before = Counter(clean[f"clean/{tgt}"].astype(int).tolist())
        for row in p:
            after = Counter(row[row != TARGET].tolist())
            for c in set(after) | set(before):
                gain[c] += after.get(c, 0) - before.get(c, 0)
            total += row.size
    return {c: 1000 * g / total for c, g in gain.items()}


def near_misses(preds, clean, top: int = 10) -> pd.DataFrame:
    e2 = np.load(EVAL_DIR / "e2.npz")
    groups = {"adversarial stickers (transferred)": class_gain([(k[2], p) for k, p in preds.items() if k[0] != k[2]],
                                                                clean)}
    for ctl, label in CONTROLS.items():
        groups[label] = class_gain([(m, e2[f"runs/patches/controls/{ctl}/{m}"].astype(int)) for m in ORDER], clean)
    rows = []
    for label, g in groups.items():
        for rank, c in enumerate(sorted(g, key=g.get, reverse=True)[:top], 1):
            row = {"sticker": label, "rank": rank, "class_id": c, "class": class_name(c), "gain_per_1000": round(g[c], 1)}
            row.update({f"same class, {lbl}": round(gg.get(c, 0.0), 1) for lbl, gg in groups.items() if lbl != label})
            rows.append(row)
    return pd.DataFrame(rows)


def figure(unc: pd.DataFrame, near: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    y = np.arange(len(unc))[::-1]
    for yi, (_, r) in zip(y, unc.iterrows()):
        ax1.plot([r["success_clean_correct"], r["success_clean_wrong"]], [yi, yi], color=GREY, linewidth=1.5, zorder=1)
    ax1.scatter(unc["success_clean_correct"], y, s=36, color=GREY, zorder=2, label="target right without sticker")
    ax1.scatter(unc["success_clean_wrong"], y, s=36, color=BLUE, zorder=2, label="target wrong without sticker")
    ax1.set_yticks(y, [DISPLAY[t] for t in unc["target"]])
    ax1.set_xlabel("Transferred-sticker success (%)")
    ax1.set_xlim(0, max(55, unc["success_clean_wrong"].max() + 5))
    ax1.set_title("Transferred stickers succeed more often on\nimages the target gets wrong without them", loc="left")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=7, handletextpad=0.1,
               columnspacing=0.8)

    adv = near[near["sticker"] == "adversarial stickers (transferred)"].head(8)
    y = np.arange(len(adv))[::-1]
    ax2.barh(y, adv["gain_per_1000"], height=0.6, color=BLUE, label="adversarial (transferred)")
    ax2.scatter(adv["same class, real toaster photo"], y, marker="D", s=22, color=ORANGE, zorder=3,
                label="real toaster photo")
    ax2.scatter(adv["same class, random-noise sticker"], y, marker="o", s=22, color=TEXT_2, zorder=3,
                label="random-noise sticker")
    ax2.set_yticks(y, adv["class"])
    ax2.axvline(0, color=TEXT, linewidth=0.8)
    ax2.set_xlabel("Extra predictions of the class per 1000 stickered images")
    ax2.set_title("Classes that gain predictions when a\ntransferred sticker misses toaster", loc="left")
    ax2.set_axisbelow(True)
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=3, fontsize=7, handletextpad=0.1,
               columnspacing=0.8)
    fig.tight_layout()
    save(fig, "failure_analysis")


def main() -> None:
    clean = np.load(EVAL_DIR / "clean_test.npz")
    labels = clean["labels"].astype(int)
    preds = load_e3_predictions()
    print(f"{len(preds)} (sticker, model) prediction arrays")

    classes, summary = whitebox_failures(preds, labels)
    unc = uncertainty(preds, labels, clean)
    near = near_misses(preds, clean)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    classes.to_csv(TABLE_DIR / "failure_whitebox_classes.csv", index=False)
    unc.to_csv(TABLE_DIR / "failure_uncertainty.csv", index=False)
    near.to_csv(TABLE_DIR / "failure_near_miss.csv", index=False)
    summary["most_resistant_classes"] = classes.head(10)[["class", "whitebox_success"]].values.tolist()
    (TABLE_DIR / "failure_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(unc.to_string(index=False))
    figure(unc, near)


if __name__ == "__main__":
    main()
