# Vedant Pradhan: E1 (noise baseline) and E6 (defenses)

This folder collects my part of the project. The code and results live in the shared repo layout (so
`make_figures.py` and the tests find them); this page lists where.

| What | Where |
|---|---|
| E1 attacks (PGD, MI-FGSM, DI-FGSM, 7x7 transfer) | [`src/advpatch/attacks.py`](../src/advpatch/attacks.py), [`scripts/run_e1.sh`](../scripts/run_e1.sh) |
| E6 defenses (JPEG, blur, Local Gradient Smoothing) | [`src/advpatch/defenses.py`](../src/advpatch/defenses.py), [`scripts/run_e6.sh`](../scripts/run_e6.sh) |
| Tests | [`tests/test_attacks_defenses.py`](../tests/test_attacks_defenses.py) |
| Results | `runs/eval/e1.json`, `runs/eval/e6.json` (+ `.npz` per-image predictions), logs in `runs/logs/*_colab.log` |
| Figures | [`report/figures/e1_noise_transfer.png`](../report/figures/e1_noise_transfer.png), [`report/figures/e6_defenses.png`](../report/figures/e6_defenses.png) (from `fig_e1_noise_transfer` / `fig_e6_defenses` in `scripts/make_figures.py`) |
| Tables | `results/tables/e1_*.csv`, `results/tables/e6_*.csv` |
| Report sections III-E, IV-B, IV-H | [`report_sections.md`](report_sections.md) |
| Colab notebook used for the runs (NVIDIA L4; self-contained, code and stickers embedded) | [`colab_e1_e6.ipynb`](colab_e1_e6.ipynb) |

Reproduce: `bash scripts/run_e1.sh` and `bash scripts/run_e6.sh` (GPU recommended: about 1.5 h each on an L4),
then `PYTHONPATH=src python scripts/make_figures.py`.
