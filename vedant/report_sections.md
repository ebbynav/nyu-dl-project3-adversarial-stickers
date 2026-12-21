# Vedant's report sections (paste into the Google Doc)

Section letters follow Ebby's TODO notes (III-E, IV-B, IV-H); adjust headings to match the doc.
Figures: `report/figures/e1_noise_transfer.png`, `report/figures/e6_defenses.png`.
Tables: `results/tables/e1_*.csv`, `results/tables/e6_*.csv`.

---

## III-E. Noise baseline and input defenses

**Noise baseline (E1).** To compare stickers with the classic invisible attack, we reproduce the setting of Mahmood
et al. [ICCV 2021] on our seven models. We craft untargeted L∞ perturbations with ε = 4/255, 10 steps of size
1/255, using three attacks from torchattacks [Kim, 2020]: PGD with a random start [Madry et al., 2018], MI-FGSM
(momentum, decay 1.0) [Dong et al., 2018] and DI-FGSM (random resize-and-pad with probability 0.5) [Xie et al.,
2019]. MI-FGSM and DI-FGSM are standard tricks for better transfer. Each attack is crafted on each of the seven
models and scored on all seven. We use the first test image of every class except toaster (999 images), round
adversarial images to the uint8 grid, and report the *fooling rate*: the share of images the target model
classifies correctly when clean that it misclassifies after the attack. PGD is run with 3 seeds, MI-FGSM and
DI-FGSM with 1 (they have no random start, apart from DI's input diversity).

**Defenses (E6).** We test three cheap input transformations, applied to the whole patched image before the model:
JPEG compression (quality 75 and 50), Gaussian blur (σ = 1 and 2 pixels), and Local Gradient Smoothing (LGS)
[Naseer et al., WACV 2019], which is designed for patches: it finds windows of dense image gradient and darkens them
(window 15, stride 5, threshold 0.1, smoothing factor 2.3, as in the paper). We use all 21 single-model E3 stickers
(7 sources × 3 seeds), the same 999 images, and the 2 fixed E3 placements per image (1,998 trials per number). With
no defense the predictions match E3 exactly. Applying each defense to the clean images gives its cost in clean
accuracy. The attacker does not know about the defense (non-adaptive evaluation).

---

## IV-B. Does invisible noise transfer? (E1)

Fig. X shows the three 7×7 matrices. All three attacks fool their own model almost always (white-box ≥ 99.5% for
PGD and MI-FGSM, ≥ 97.6% for DI-FGSM), but transfer is far weaker: on average over the 42 off-diagonal pairs PGD
fools 19.3% of images, MI-FGSM 28.1% and DI-FGSM 34.0%. The two transfer tricks therefore work as reported,
with input diversity the stronger one. PGD seeds agree closely (mean standard deviation 0.4 pp, at most 0.9 pp
per pair), so differences of a few points between pairs are real.

**Reproducing Mahmood et al.** Averaged by family, PGD noise transfers better within a family than across it:
CNN→CNN 26.3% versus CNN→ViT 14.2%, and ViT→ViT 20.5% versus ViT→CNN 16.8%. The classic CNNs barely touch the
plain ViTs (ResNet-50 and DenseNet-121 noise fools ViT-B/16 on 6-7% and DeiT-S on 8-9% of images). This
reproduces their main finding at small scale.

**But the family averages hide the same structure as the stickers.** The strongest cross-family pair is ConvNeXt-T
→ Swin-T (41% for PGD, 58% for DI-FGSM), higher than ConvNeXt-T's transfer to any other CNN (22-24% for PGD).
In the other direction Swin-T noise fools ConvNeXt-T more than any other model (26%). ConvNeXt-T is a CNN trained
with the Swin/DeiT-style recipe, so noise, like the stickers (Section IV-C), follows training lineage as well as
architecture. The other high-transfer pairs are also "same lineage" pairs: ResNet-50 ↔ DenseNet-121 (38% / 40%;
both classic torchvision recipes) and DeiT-S ↔ ViT-B/16 (25% / 32%). Across the 42 pairs, PGD noise transfer and
targeted sticker transfer are correlated (Spearman ρ = 0.54, p = 0.0002; MI-FGSM 0.50, DI-FGSM 0.39): model pairs
that share noise also tend to share stickers.

**Noise versus stickers.** The two attacks are not directly comparable in strength (noise is untargeted and
touches every pixel by at most 4/255; a sticker must force one specific class with 10% of the pixels). The useful
comparison is their *pattern*. With block means of CNN→CNN 26.1%, CNN→ViT 12.4%, ViT→CNN 24.3% and ViT→ViT 20.7%,
the stickers show the same CNN→ViT weakness as PGD noise, but ViT stickers transfer to CNNs better than ViT noise
does (24.3% vs 16.8%).

---

## IV-H. Do cheap defenses stop the stickers? (E6)

Fig. Y and Table Z summarize E6. Without a defense the 21 stickers reach 99.1% on their own model and 21.6% on the
other six; clean top-1 is 67.9% (mean of seven models, 999 images).

* **JPEG is a weak defense against most stickers.** At quality 50, white-box success only falls to 67.4%, while
  clean accuracy drops 5.6 pp. The effect depends strongly on the source model: ResNet-50 and DenseNet-121
  stickers are almost unaffected (96.6% and 97.9%), while Swin-T stickers collapse (6.3%) and ConvNeXt-T stickers
  halve (34.3%).
* **Blur works, but at a high price.** σ = 2 brings white-box success down to 5.4% and transfer to 0.6%, but it
  also cuts clean accuracy by 16.7 pp (to 51.2%). σ = 1 costs less (−4.7 pp) and leaves 58.9% white-box success.
  The ViT stickers survive blur best (DeiT-S 17.3%, ViT-B/16 16.0% at σ = 2, versus ≤ 3.6% for the CNNs).
* **LGS gives the best trade-off.** It is built for patches and cuts white-box success to 17.2% and transfer to
  1.6%, for −6.7 pp of clean accuracy, less than JPEG q50 and much less than blur σ = 2.

**Why some stickers survive.** Survival is predicted by how much fine detail a sticker contains. Over the 21
stickers, the share of spectral power in the upper half of a sticker's frequencies correlates negatively with
its white-box success under every defense (Spearman ρ = −0.64 for JPEG q50, −0.67 for blur σ = 2, −0.76 for blur
σ = 1, −0.47 for LGS; all p < 0.05). Swin-T and ConvNeXt-T produce the most high-frequency stickers, and these are
the ones that JPEG removes.

**Limitations.** This is a non-adaptive evaluation: the stickers were trained without knowing the defense. An
attacker who includes JPEG or blur in the Expectation over Transformation during training would likely recover
much of the success, as shown for other preprocessing defenses [Athalye et al., 2018], so these numbers are an
upper bound on what the defenses achieve. LGS's darkened regions are also visible, and we did not test whether it
hurts physical-world images (E5).

---

## For the contributions paragraph

Vedant Pradhan: the invisible-noise baseline (E1: PGD, MI-FGSM and DI-FGSM, 7×7 transfer matrices, noise-vs-sticker
comparison) and the defense study (E6: JPEG, blur, Local Gradient Smoothing, frequency analysis);
`src/advpatch/attacks.py`, `src/advpatch/defenses.py`, `scripts/run_e1.sh`, `scripts/run_e6.sh`, their tests and
figures; report sections III-E, IV-B and IV-H.

## For the acknowledgments

torchattacks [Kim, 2020] for PGD, MI-FGSM and DI-FGSM. E1 and E6 ran on a Colab NVIDIA L4 GPU. Claude Code
(Anthropic) helped write the E1/E6 code, the figures and the draft of these sections; all numbers were checked
against the saved results.

## New references

* Mahmood, Mahmood, van Dijk. On the robustness of vision transformers to adversarial examples. ICCV 2021.
* Madry et al. Towards deep learning models resistant to adversarial attacks. ICLR 2018.
* Dong et al. Boosting adversarial attacks with momentum. CVPR 2018.
* Xie et al. Improving transferability of adversarial examples with input diversity. CVPR 2019.
* Naseer, Khan, Porikli. Local gradients smoothing: defense against localized adversarial attacks. WACV 2019.
* Athalye, Carlini, Wagner. Obfuscated gradients give a false sense of security. ICML 2018.
* Kim. Torchattacks: a PyTorch repository for adversarial attacks. arXiv 2010.01950, 2020.
