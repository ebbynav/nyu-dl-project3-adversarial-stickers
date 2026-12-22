"""Build and execute notebooks/results.ipynb: every figure and key table of the report, regenerated from the committed
evaluation files (runs/eval), with no GPU and no training.

    python scripts/build_notebook.py            # writes and runs the notebook (about a minute)
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "notebooks" / "results.ipynb"

md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
CELLS = [
    md("# Adversarial stickers: results\n\n"
       "Every figure and key table of the report, rebuilt from the committed evaluation files in `runs/eval/` "
       "(per-sticker JSON summaries and per-image `.npz` predictions). Nothing here trains or evaluates a model; "
       "the commands that produced the inputs are in the README. Success = % of the 2,997 non-toaster test images "
       "x 2 fixed placements classified as *toaster*; mean over 3 seeds unless stated."),
    code("import json\n"
         "import sys\n"
         "import warnings\n"
         "from pathlib import Path\n"
         "\n"
         "import pandas as pd\n"
         "from IPython.display import Image, display\n"
         "\n"
         "warnings.filterwarnings('ignore')  # library deprecation notices\n"
         "REPO = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "sys.path[:0] = [str(REPO / 'src'), str(REPO / 'scripts')]\n"
         "import make_figures as mf  # importable once the path above is set\n"
         "import stats\n"
         "\n"
         "pd.set_option('display.width', 160)\n"
         "FIG, TAB = REPO / 'report' / 'figures', REPO / 'results' / 'tables'\n"
         "def show(name, width=720):\n"
         "    display(Image(filename=str(FIG / f'{name}.png'), width=width))"),
    md("## Models and clean accuracy (ImageNetV2 test split, 2,997 images)"),
    code("mf.table_clean()\n"
         "path = TAB / 'clean_accuracy_all.csv'\n"
         "pd.read_csv(path if path.exists() else TAB / 'clean_accuracy.csv')"),
    md("## What the stickers look like\n\n"
       "Three test images with the ResNet-50 sticker at their first evaluation placement (labels are the predictions "
       "saved by the evaluation), and the seed-0 sticker of eight source models."),
    code("mf.fig_gallery()\nshow('sticker_gallery')"),
    md("## E1: the invisible-noise baseline (untargeted L-inf, eps 4/255; fooling rate on 999 images)"),
    code("mf.fig_e1_noise_transfer()\nshow('e1_noise_transfer')\n"
         "display(pd.read_csv(TAB / 'e1_family_blocks.csv'))\n"
         "pd.read_csv(TAB / 'e1_noise_vs_sticker.csv')"),
    md("## E2: sticker size sweep (reproduction of Brown et al., 2017) with controls"),
    code("mf.fig_e2_size_sweep()\nshow('e2_size_sweep')"),
    md("## E3: transfer matrix (rows: sticker trained on; columns: model attacked)"),
    code("mf.fig_e3_transfer()\nshow('e3_transfer_matrix', 560)\n"
         "pd.read_csv(TAB / 'e3_transfer_mean.csv', index_col=0)"),
    md("## All stickers on all models: recipe twins next to their originals, ensembles below\n\n"
       "Outlined cells: the model(s) the sticker was trained on. Blank: not evaluated."),
    code("mf.fig_transfer_all()\nshow('transfer_matrix_all', 680)"),
    md("## Recipe twins: same architecture, different training recipe"),
    code("mf.fig_recipe()\nshow('recipe_transfer_matrix', 640)"),
    md("## Recipe zoo: eleven sets of ResNet-50 weights as targets"),
    code("mf.fig_zoo()\nif (FIG / 'zoo_resnet50_targets.png').exists():\n    show('zoo_resnet50_targets', 640)"),
    md("## Ensembles: recipe-diverse (rec3) vs architecture-diverse (arch3), on models neither was trained on"),
    code("mf.fig_ensembles()\nif (FIG / 'ensembles_recipe_vs_arch.png').exists():\n"
         "    show('ensembles_recipe_vs_arch', 640)\n    display(pd.read_csv(TAB / 'ensembles_recipe_vs_arch.csv'))"),
    md("## E4: low-frequency stickers (our extension; negative result)"),
    code("mf.fig_e4_lowres()\nshow('e4_lowres')"),
    md("## E6: input defenses against the E3 stickers"),
    code("mf.fig_e6_defenses()\nshow('e6_defenses')\n"
         "display(pd.read_csv(TAB / 'e6_defenses.csv'))\n"
         "display(pd.read_csv(TAB / 'e6_white_box_by_source.csv'))\n"
         "pd.read_csv(TAB / 'e6_frequency_vs_survival.csv')"),
    md("## Uncertainty: bootstrap CIs and contrasts\n\n"
       "Two-level bootstrap (resample seeds, then images; 2,000 draws). Contrasts resample images jointly."),
    code("hits, clean, labels = stats.load_predictions()\n"
         "table = stats.transfer_table(hits)\n"
         "contrasts = stats.contrasts(hits)\n"
         "contrasts"),
    md("## Does the ViT-to-CNN asymmetry rest on one model?\n\n"
       "Mean transfer from ViT stickers to CNNs minus CNN stickers to ViTs (7 main models), with each model left out "
       "in turn."),
    code("stats.asymmetry_loo(hits)"),
    md("## What predicts transfer between two models?\n\n"
       "Spearman correlation over directed (source, target) pairs of single-model stickers; CIs resample source models."),
    code("pairs = stats.predictor_pairs(table, clean, labels)\n"
         "pred = stats.predictor_table(pairs)\n"
         "stats.predictor_figure(pairs, pred)\n"
         "show('transfer_predictors')\npred"),
    md("## Frequency content vs transfer, over every sticker that works on its own model"),
    code("freq, summary = stats.frequency(hits)\nsummary"),
    md("## Failure analysis\n\n"
       "From `scripts/failure_analysis.py`: white-box failures by class, transfer on images the target already gets "
       "wrong, and the classes that stickers push images toward when they miss."),
    code("show('failure_analysis')\n"
         "summary = json.loads((TAB / 'failure_summary.json').read_text())\n"
         "{k: v for k, v in summary.items() if not isinstance(v, list)}"),
    code("pd.read_csv(TAB / 'failure_uncertainty.csv')"),
    md("## Printed stickers (E5)\n\n"
       "From `scripts/classify_photos.py`: 192 phone photos (six objects; no sticker or one of seven printed stickers; "
       "two distances; two angles), each classified by the seven main models. A-C are the seed-0 full-resolution "
       "stickers of ResNet-50, ViT-B/16 and DeiT-S, D and E the r = 16 stickers of ResNet-50 and ViT-B/16, F the "
       "toaster photo and G noise. The A and B prints were swapped when the photos were named; the `printed_sticker` "
       "column maps them back."),
    code("show('e5_examples')\n"
         "show('e5_physical', width=560)\n"
         "e5 = pd.read_csv(TAB / 'e5_physical_predictions.csv')\n"
         "own = {'A': 'resnet50', 'B': 'vit_b16', 'C': 'deit_s', 'D': 'resnet50', 'E': 'vit_b16'}\n"
         "e5['own_model'] = [own.get(s) == m for s, m in zip(e5.printed_sticker, e5.model, strict=True)]\n"
         "stickered = e5[e5.printed_sticker.isin(list('ABCDE'))]\n"
         "stickered.groupby(['own_model', 'distance']).is_toaster.agg(['sum', 'count'])"),
    md("## Where the models look\n\n"
       "From `scripts/run_attention.py`: the share of toaster Grad-CAM (CNNs) or class-token attention-rollout "
       "(ViT-B/16, DeiT-S) mass inside the sticker, which covers 10% of the image; 200 test images per model and "
       "sticker."),
    code("show('attention_examples')\n"
         "att = pd.read_csv(TAB / 'attention_mass.csv')\n"
         "att.groupby(['method', 'relation', 'success']).attention_mass.agg(['mean', 'count']).round(3)"),
]


def main() -> None:
    nb = nbformat.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(exist_ok=True)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
    nbformat.write(nb, OUT)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
