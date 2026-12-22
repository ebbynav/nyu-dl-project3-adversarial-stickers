"""Uncertainty and explanation for the report's claims, from the per-image predictions (runs/eval/*.npz).

  PYTHONPATH=src python scripts/stats.py

1. Transfer with 95% CIs for every (sticker source, target model) pair that was evaluated, and for the specific
   contrasts the report makes (two-level bootstrap: resample the 3 seeds, then the 2,997 test images; images are
   resampled jointly for both sides of a contrast because every sticker is scored on the same images and placements).
   -> results/tables/stats_transfer_ci.csv, stats_contrasts.csv
2. What predicts transfer between two models? Spearman correlation, over all directed (source, target) pairs of
   single-model stickers, between transfer success and: same family (CNN/ViT), same architecture, clean error
   consistency (Cohen's kappa; Geirhos et al., 2020), CKA and gradient alignment (runs/eval/alignment.json).
   CIs resample source models. -> stats_predictors.csv, stats_pairs.csv, report/figures/transfer_predictors.png
3. Frequency content vs transfer over every single-model sticker that works white-box (>= 50% on its own model):
   high-frequency share of the sticker (power above a quarter of the maximum frequency, as in E2/E4) against its
   mean success on the main models of other architectures; overall and within each source model.
   -> stats_frequency.csv, stats_frequency_summary.csv
Parts whose inputs are missing (e.g. before the zoo or alignment runs) are skipped with a message.
"""
from __future__ import annotations

import json
import zlib
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from make_figures import BLUE, EVAL_DIR, ORANGE, REPO_ROOT, TABLE_DIR, TEXT, plt, save
from scipy.stats import spearmanr

from advpatch.models import ARCH, DISPLAY, FAMILY, MAIN_MODELS, ZOO_MODELS
from advpatch.patch import high_frequency_share, load_patch

TARGET = 859
N_BOOT = 2000


def rng_for(key: str) -> np.random.Generator:
    """A generator seeded by the quantity's name, so each CI is reproducible whatever else the script computes."""
    return np.random.default_rng([0, zlib.crc32(key.encode())])
ENSEMBLES = ("cnn4", "vit3", "mix4", "rec3", "arch3")
N_TEST = 2997  # non-toaster test images, the set every sticker is scored on


# ---------------------------------------------------------------------------------------------------- loading
def load_predictions():
    """hits[(patch dir, model)] = bool (k, N) 'top-1 is toaster'; clean[model] = int (N,); labels (N,)."""
    hits, clean, labels = {}, {}, None
    for f in sorted(EVAL_DIR.glob("*.npz")):
        # smoke: a 100-image test run; e1 (noise) and e6 (defenses): 999 images and their own key layout
        if f.stem in ("smoke", "e1", "e6"):
            continue
        z = np.load(f)
        if len(z["labels"]) != N_TEST:
            raise ValueError(f"{f.name}: {len(z['labels'])} images, expected the {N_TEST} non-toaster test images")
        for key in z.files:
            if key == "labels":
                labels = z[key].astype(int) if labels is None else labels
            elif key.startswith("clean/"):
                clean.setdefault(key[len("clean/"):], z[key].astype(int))
            else:
                patch, model = key.rsplit("/", 1)
                hits.setdefault((patch, model), z[key] == TARGET)
    return hits, clean, labels


@cache
def meta(patch: str) -> dict:
    m = json.loads((REPO_ROOT / patch / "meta.json").read_text())
    name = Path(patch).name.split("_s0.")[0]  # resnet50, rec3, vit_s_augreg, ...
    res = m.get("res") or 0
    res = 0 if res >= m.get("side", 71) else res  # full-resolution stickers record res = side (71): call them 0
    return {"name": name, "sources": tuple(m["sources"]), "seed": m["seed"], "res": res,
            "exp": Path(patch).parts[2], "val": m.get("best_val_success")}


def stickers(hits, name: str, res: int = 0) -> list[str]:
    """Patch dirs of one sticker source (all seeds): E4 if res > 0, else the full-resolution E3/recipe ones."""
    pats = sorted({p for p, _ in hits if p.startswith(("runs/patches/e3", "runs/patches/e4", "runs/patches/recipe"))})
    return [p for p in pats if meta(p)["name"] == name and meta(p)["res"] == res]


def rows(hits, patches, targets) -> np.ndarray:
    """(len(patches), N): per-image success averaged over placements and over ``targets``."""
    out = []
    for p in patches:
        missing = [t for t in targets if (p, t) not in hits]
        if missing:
            raise KeyError(f"{p} not evaluated on {missing}")
        out.append(np.mean([hits[(p, t)].mean(0) for t in targets], axis=0))
    return np.stack(out)


# -------------------------------------------------------------------------------------------------- bootstrap
def boot(groups: list[np.ndarray], key: str, combine=lambda m: m[0], n: int = N_BOOT) -> tuple[float, float, float]:
    """Point estimate and 95% CI of combine([mean of group_i]) under a two-level bootstrap: seeds (rows) are
    resampled within each group, images (columns) jointly across groups."""
    n_img = groups[0].shape[1]
    rng = rng_for(key)
    draws = np.empty(n)
    for b in range(n):
        img = rng.integers(0, n_img, n_img)
        means = []
        for g in groups:
            seeds = rng.integers(0, len(g), len(g))
            means.append(g[np.ix_(seeds, img)].mean())
        draws[b] = combine(means)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(combine([g.mean() for g in groups])), float(lo), float(hi)


def transfer_table(hits) -> pd.DataFrame:
    """Every evaluated (full-resolution source, target) pair with a bootstrap CI."""
    by_source = {}
    for p, t in hits:
        m = meta(p) if not p.startswith(("runs/patches/e2", "runs/patches/controls")) else None
        if m and m["res"] == 0:
            by_source.setdefault(m["name"], {}).setdefault(t, []).append(p)
    out = []
    for source, targets in sorted(by_source.items()):
        for target, patches in sorted(targets.items()):
            est, lo, hi = boot([rows(hits, sorted(patches), [target])], f"{source}->{target}")
            out.append({"source": source, "target": target, "seeds": len(patches), "success": 100 * est,
                        "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(out).round(2)


def contrasts(hits) -> pd.DataFrame:
    """The specific comparisons the report makes; skipped if their stickers or evaluations are missing."""
    def diff(m):
        return m[0] - m[1]

    def same_stickers(name, target_a, target_b):  # paired: the same stickers on two targets
        p = stickers(hits, name)
        return [rows(hits, p, [target_a]) - rows(hits, p, [target_b])]

    unseen = lambda src: [m for m in MAIN_MODELS if ARCH[m] != ARCH.get(src, src)]
    specs = {
        "A1 ResNet-50 stickers: ConvNeXt-T minus ResNet-50": lambda: same_stickers("resnet50_a1", "convnext_t", "resnet50"),
        "tv2 ResNet-50 stickers: ConvNeXt-T minus ResNet-50": lambda: same_stickers("resnet50_tv2", "convnext_t", "resnet50"),
        "ConvNeXt-T stickers: A1 ResNet-50 minus ResNet-50": lambda: same_stickers("convnext_t", "resnet50_a1", "resnet50"),
        "Swin-T stickers: A1 ResNet-50 minus ResNet-50": lambda: same_stickers("swin_t", "resnet50_a1", "resnet50"),
        "ResNet-50 stickers: A1 ResNet-50 minus ConvNeXt-T": lambda: same_stickers("resnet50", "resnet50_a1", "convnext_t"),
        "DeiT-S stickers: ViT-S AugReg minus ViT-B/16": lambda: same_stickers("deit_s", "vit_s_augreg", "vit_b16"),
        "ViT-S AugReg stickers: ViT-B/16 minus DeiT-S": lambda: same_stickers("vit_s_augreg", "vit_b16", "deit_s"),
        "ViT-S AugReg stickers: ConvNeXt-T minus DeiT-S": lambda: same_stickers("vit_s_augreg", "convnext_t", "deit_s"),
        "ViT-B/16 stickers: ViT-S AugReg minus DeiT-S": lambda: same_stickers("vit_b16", "vit_s_augreg", "deit_s"),
        # Larger-pretraining twins (targets only): same architecture and recipe, ImageNet-21k/22k pretraining.
        "Swin-T stickers: ConvNeXt-T minus ConvNeXt-T (IN-22k)": lambda: same_stickers("swin_t", "convnext_t", "convnext_t_22k"),
        "ConvNeXt-T stickers: ConvNeXt-T (IN-22k) minus ResNet-50": lambda: same_stickers("convnext_t", "convnext_t_22k", "resnet50"),
        "ResNet-50 stickers: ConvNeXt-T (IN-22k) minus ConvNeXt-T": lambda: same_stickers("resnet50", "convnext_t_22k", "convnext_t"),
        "ViT-B/16 stickers: ViT-S AugReg minus ViT-S AugReg (IN-21k)": lambda: same_stickers("vit_b16", "vit_s_augreg", "vit_s_augreg21k"),
        "ViT-S AugReg stickers: ViT-S AugReg (IN-21k) minus DeiT-S": lambda: same_stickers("vit_s_augreg", "vit_s_augreg21k", "deit_s"),
    }
    for src in ("resnet50", "vit_b16"):
        for r in (16, 32):
            specs[f"E4 {DISPLAY[src]}: r={r} minus full res, mean over other-architecture main models"] = (
                lambda src=src, r=r: [rows(hits, stickers(hits, src, r), unseen(src)),
                                      rows(hits, stickers(hits, src), unseen(src))], diff)
    mix_held = [m for m in MAIN_MODELS if m not in ("resnet50", "densenet121", "vit_b16", "deit_s")]
    for r in (16, 32):  # the mixed CNN+ViT ensemble (NYU HPC), on the three main models outside it
        specs[f"E4 mix4 ensemble: r={r} minus full res, mean over ConvNeXt-T, EfficientNet-B0 and Swin-T"] = (
            lambda r=r: [rows(hits, stickers(hits, "mix4", r), mix_held), rows(hits, stickers(hits, "mix4"), mix_held)],
            diff)
    held = ["convnext_t", "swin_t", "deit_s", "vit_b16", "vit_s_augreg"]  # held out by rec3, arch3 and ResNet-50
    for a, b in (("rec3", "arch3"), ("rec3", "resnet50"), ("arch3", "resnet50")):
        specs[f"Ensembles on {', '.join(DISPLAY[t] for t in held)}: {a} minus {b}"] = (
            lambda a=a, b=b: [rows(hits, stickers(hits, a), held), rows(hits, stickers(hits, b), held)], diff)

    # HPC ensembles of one or both families (cnn4, vit3, mix4), on the main models outside each ensemble.
    cnns = [m for m in MAIN_MODELS if FAMILY[m] == "cnn"]
    vits = [m for m in MAIN_MODELS if FAMILY[m] == "vit"]
    specs["Ensembles: 3-ViT stickers on the 4 CNNs minus 4-CNN stickers on the 3 ViTs"] = (
        lambda: [rows(hits, stickers(hits, "vit3"), cnns), rows(hits, stickers(hits, "cnn4"), vits)], diff)
    specs["Ensembles: 4-CNN stickers on the 3 ViTs minus single-CNN stickers on the 3 ViTs"] = (
        lambda: [rows(hits, stickers(hits, "cnn4"), vits)] + [rows(hits, stickers(hits, c), vits) for c in cnns],
        lambda m: m[0] - np.mean(m[1:]))
    specs["Ensembles: 3-ViT stickers on the 4 CNNs minus single-ViT stickers on the 4 CNNs"] = (
        lambda: [rows(hits, stickers(hits, "vit3"), cnns)] + [rows(hits, stickers(hits, v), cnns) for v in vits],
        lambda m: m[0] - np.mean(m[1:]))
    # ... and on the 13 models no ensemble trained on (recipe twins and zoo), all evaluated at the same placements.
    extra = ["resnet50_tv2", "resnet50_a1", "vit_s_augreg", *ZOO_MODELS]
    for a, b in (("mix4", "cnn4"), ("mix4", "vit3"), ("cnn4", "vit3")):
        specs[f"Ensembles on the 13 extra models: {a} minus {b}"] = (
            lambda a=a, b=b: [rows(hits, stickers(hits, a), extra), rows(hits, stickers(hits, b), extra)], diff)

    # Recipe zoo: the same stickers on timm-recipe vs classic-recipe ResNet-50s (excluding each sticker's own model).
    timm = ["resnet50_ra", "resnet50_a3", "resnet50_a2", "resnet50_d"]
    classic = ["resnet50_gluon", "resnet50_am", "resnet50_ssl", "resnet50_swsl"]
    for src in ("resnet50_a1", "resnet50", "convnext_t"):
        specs[f"Zoo: {DISPLAY[src]} stickers on timm ResNet-50s (RA, A3, A2, D) minus classic ones "
              f"(Gluon, AugMix, SSL, SWSL)"] = (
            lambda src=src: [rows(hits, stickers(hits, src), timm), rows(hits, stickers(hits, src), classic)], diff)

    # Family blocks of the E3 matrix: mean over the (source, target) cells of a block, each source's seeds resampled.
    fam = {"CNN": [m for m in MAIN_MODELS if FAMILY[m] == "cnn"], "ViT": [m for m in MAIN_MODELS if FAMILY[m] == "vit"]}

    def block(src_fam, tgt_fam):
        return [rows(hits, stickers(hits, s), [t for t in fam[tgt_fam] if t != s]) for s in fam[src_fam]]

    for sf, tf in (("CNN", "CNN"), ("ViT", "ViT"), ("CNN", "ViT"), ("ViT", "CNN")):
        specs[f"E3 block mean: {sf} stickers on other {tf}s"] = (lambda sf=sf, tf=tf: block(sf, tf), np.mean)
    for (a, b), (c, d) in ((("ViT", "CNN"), ("CNN", "ViT")), (("CNN", "CNN"), ("CNN", "ViT")),
                           (("ViT", "CNN"), ("ViT", "ViT"))):
        n_first = len(fam[a])
        specs[f"E3 blocks: {a}->{b} minus {c}->{d}"] = (
            lambda a=a, b=b, c=c, d=d: block(a, b) + block(c, d),
            lambda m, n=n_first: np.mean(m[:n]) - np.mean(m[n:]))
    out = []
    for name, spec in specs.items():
        build, combine = (spec, lambda m: m[0]) if callable(spec) else spec
        try:
            groups = build()
        except (KeyError, ValueError) as err:
            print(f"skip contrast '{name}': {str(err)[:90]}")
            continue
        if any(len(g) == 0 for g in groups):
            print(f"skip contrast '{name}': no stickers")
            continue
        est, lo, hi = boot(groups, name, combine)
        out.append({"contrast": name, "estimate_pp": 100 * est, "lo": 100 * lo, "hi": 100 * hi,
                    "seeds": "/".join(str(len(g)) for g in groups)})
    return pd.DataFrame(out).round(2)


# -------------------------------------------------------------------------------------------------- predictors
def kappa(a_correct: np.ndarray, b_correct: np.ndarray) -> float:
    """Error consistency (Geirhos et al., 2020): agreement on which images are right/wrong beyond chance."""
    pa, pb = a_correct.mean(), b_correct.mean()
    observed = (a_correct == b_correct).mean()
    expected = pa * pb + (1 - pa) * (1 - pb)
    return float((observed - expected) / (1 - expected))


def predictor_pairs(table: pd.DataFrame, clean, labels) -> pd.DataFrame:
    singles = table[~table["source"].isin(ENSEMBLES) & (table["source"] != table["target"])].copy()
    singles = singles[singles["source"].isin(ARCH) & singles["target"].isin(ARCH)]
    singles["same_family"] = [float(FAMILY[s] == FAMILY[t]) for s, t in zip(singles["source"], singles["target"])]
    singles["same_architecture"] = [float(ARCH[s] == ARCH[t]) for s, t in zip(singles["source"], singles["target"])]
    singles["error_consistency"] = [
        kappa(clean[s] == labels, clean[t] == labels) if s in clean and t in clean else np.nan
        for s, t in zip(singles["source"], singles["target"])]
    path = EVAL_DIR / "alignment.json"
    if path.exists():
        al = json.loads(path.read_text())
        idx = {m: i for i, m in enumerate(al["models"])}
        for key, col in (("cka", "cka"), ("grad_pooled", "grad_align_pooled"), ("grad_raw", "grad_align_raw")):
            singles[col] = [al[key][idx[s]][idx[t]] if s in idx and t in idx else np.nan
                            for s, t in zip(singles["source"], singles["target"])]
    else:
        print("no runs/eval/alignment.json yet: CKA and gradient alignment skipped")
    return singles


PREDICTORS = {"same_family": "same family (CNN/ViT)", "same_architecture": "same architecture",
              "error_consistency": "clean error consistency (kappa)", "cka": "feature similarity (CKA)",
              "grad_align_pooled": "gradient alignment, 8x8 pooled", "grad_align_raw": "gradient alignment, raw"}


def predictor_table(pairs: pd.DataFrame) -> pd.DataFrame:
    out = []
    sources = pairs["source"].unique()
    for col, label in PREDICTORS.items():
        if col not in pairs or pairs[col].isna().all():
            continue
        d = pairs.dropna(subset=[col])
        rho = spearmanr(d[col], d["success"]).statistic
        draws, rng = [], rng_for(col)
        for _ in range(N_BOOT):  # resample source models (pairs sharing a source are not independent)
            pick = rng.choice(sources, len(sources))
            dd = pd.concat([d[d["source"] == s] for s in pick])
            if dd[col].nunique() > 1:
                draws.append(spearmanr(dd[col], dd["success"]).statistic)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        out.append({"predictor": label, "column": col, "spearman_rho": rho, "lo": lo, "hi": hi, "pairs": len(d),
                    "sources": d["source"].nunique(), "targets": d["target"].nunique()})
    return pd.DataFrame(out).round(3)


def predictor_figure(pairs: pd.DataFrame, pred: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.1]})
    y = np.arange(len(pred))[::-1]
    ax1.barh(y, pred["spearman_rho"], height=0.55, color=BLUE)
    ax1.errorbar(pred["spearman_rho"], y, xerr=[pred["spearman_rho"] - pred["lo"], pred["hi"] - pred["spearman_rho"]],
                 fmt="none", ecolor=TEXT, capsize=2.5, linewidth=1)
    ax1.set_yticks(y, pred["predictor"])
    ax1.axvline(0, color=TEXT, linewidth=0.8)
    ax1.set_xlabel("Spearman correlation with transfer")
    ax1.set_title("What predicts sticker transfer?", loc="left")
    ax1.set_axisbelow(True)
    ax1.grid(axis="y", visible=False)

    cont = pred[~pred["column"].isin(["same_family", "same_architecture"])]
    best = cont.loc[cont["spearman_rho"].abs().idxmax(), "column"] if len(cont) else "error_consistency"
    d = pairs.dropna(subset=[best])
    same = d["same_architecture"] == 1
    ax2.scatter(d.loc[~same, best], d.loc[~same, "success"], s=14, color=BLUE, alpha=0.8, label="different architecture")
    ax2.scatter(d.loc[same, best], d.loc[same, "success"], s=18, color=ORANGE, marker="D", alpha=0.9,
                label="same architecture, other recipe/data")
    ax2.set_xlabel(PREDICTORS[best])
    ax2.set_ylabel("Transfer success (%)")
    ax2.set_title(f"Transfer vs {PREDICTORS[best].split(' (')[0]}", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=7, handletextpad=0.2, frameon=False)
    fig.tight_layout()
    save(fig, "transfer_predictors")


# --------------------------------------------------------------------------------------------------- frequency
def sticker_hf_share(patch: str) -> float:
    return high_frequency_share(load_patch(REPO_ROOT / patch / "patch.pt")[0])


def frequency(hits) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = []
    for p in sorted({p for p, _ in hits}):
        if not p.startswith(("runs/patches/e3", "runs/patches/e4", "runs/patches/recipe")):
            continue
        m = meta(p)
        if len(m["sources"]) != 1:
            continue
        src = m["sources"][0]
        others = [t for t in MAIN_MODELS if ARCH[t] != ARCH[src]]
        if (p, src) not in hits or any((p, t) not in hits for t in others):
            continue
        out.append({"patch": p, "source": src, "res": m["res"] or 71, "seed": m["seed"],
                    "whitebox": 100 * hits[(p, src)].mean(), "transfer": 100 * rows(hits, [p], others).mean(),
                    "hf_share": sticker_hf_share(p)})
    df = pd.DataFrame(out)
    ok = df[df["whitebox"] >= 50]
    summary = [{"subset": "all working stickers", "n": len(ok),
                "spearman_rho": spearmanr(ok["hf_share"], ok["transfer"]).statistic}]
    for src, d in ok.groupby("source"):
        if len(d) >= 5:
            summary.append({"subset": f"within {src}", "n": len(d),
                            "spearman_rho": spearmanr(d["hf_share"], d["transfer"]).statistic})
    # pooled within-source: rank both variables within each source, then correlate
    ranked = ok.assign(hf_r=ok.groupby("source")["hf_share"].rank(pct=True),
                       tr_r=ok.groupby("source")["transfer"].rank(pct=True))
    multi = ranked[ranked.groupby("source")["source"].transform("size") >= 3]
    summary.append({"subset": "within-source ranks, pooled", "n": len(multi),
                    "spearman_rho": spearmanr(multi["hf_r"], multi["tr_r"]).statistic})
    return df.round(4), pd.DataFrame(summary).round(3)


def asymmetry_loo(hits) -> pd.DataFrame:
    """The E3 family asymmetry (ViT stickers on CNNs minus CNN stickers on ViTs), recomputed with each of the seven
    main models left out as both source and target. The bootstrap resamples seeds and images, not models, so this
    shows how much the family-level number rests on individual models."""
    out = []
    for left_out in [None, *MAIN_MODELS]:
        keep = [m for m in MAIN_MODELS if m != left_out]
        cnn = [m for m in keep if FAMILY[m] == "cnn"]
        vit = [m for m in keep if FAMILY[m] == "vit"]
        vc = [rows(hits, stickers(hits, v), cnn) for v in vit]
        cv = [rows(hits, stickers(hits, c), vit) for c in cnn]
        n_vc = len(vc)
        key = f"loo:{left_out}" if left_out else "E3 blocks: ViT->CNN minus CNN->ViT"  # (none) = that contrast
        est, lo, hi = boot(vc + cv, key, lambda m, n=n_vc: np.mean(m[:n]) - np.mean(m[n:]))
        out.append({"left_out": left_out or "(none)", "vit_to_cnn": 100 * np.mean([g.mean() for g in vc]),
                    "cnn_to_vit": 100 * np.mean([g.mean() for g in cv]), "asymmetry_pp": 100 * est,
                    "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(out).round(2)


def main() -> None:
    hits, clean, labels = load_predictions()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table = transfer_table(hits)
    table.to_csv(TABLE_DIR / "stats_transfer_ci.csv", index=False)
    print(f"transfer CIs: {len(table)} (source, target) pairs")
    con = contrasts(hits)
    con.to_csv(TABLE_DIR / "stats_contrasts.csv", index=False)
    print(con.to_string(index=False))
    loo = asymmetry_loo(hits)
    loo.to_csv(TABLE_DIR / "stats_asymmetry_loo.csv", index=False)
    print(loo.to_string(index=False))
    pairs = predictor_pairs(table, clean, labels)
    pairs.to_csv(TABLE_DIR / "stats_pairs.csv", index=False)
    pred = predictor_table(pairs)
    pred.to_csv(TABLE_DIR / "stats_predictors.csv", index=False)
    print(pred.to_string(index=False))
    predictor_figure(pairs, pred)
    freq, summary = frequency(hits)
    freq.to_csv(TABLE_DIR / "stats_frequency.csv", index=False)
    summary.to_csv(TABLE_DIR / "stats_frequency_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
