# Gradient-guided distillation in RT-DETRv4: a short fine-tuning study

I tested whether using the direction of gradients, and not only their size, makes distillation more useful when fine-tuning the RT-DETRv4-S object detector from a DINOv3 teacher. On 1,000 held-out COCO val2017 images, three epochs of fine-tuning lowered AP from 50.35 to about 46, and none of the three variants beat the control by a margin I can separate from run-to-run noise. A follow-up control run with batch normalization frozen, lower learning rates and a longer warm-up scored 50.09, avoiding nearly all of that loss.

## Background

[RT-DETRv4](https://arxiv.org/abs/2510.25257) adds a Deep Semantic Injector (DSI) that pulls the detector's deepest transformer feature (the AIFI output) toward features from a frozen vision foundation model. Gradient-guided Adaptive Modulation (GAM) sets the DSI loss weight λ once per epoch so that AIFI keeps a target share of the total gradient L1 norm. GAM looks at gradient size only. I wanted to know whether direction, meaning agreement between the detection gradient and the DSI gradient, would help.

I did not invent RT-DETRv4, DSI or GAM. The changes here are experiments on top of the [official code](https://github.com/RT-DETRs/RT-DETRv4).

## Variants

| Run | Change on shared AIFI gradients | Inspired by |
|---|---|---|
| A | Control: the upstream GAM, with passive gradient logging every 20 steps | RT-DETRv4 |
| B | λ_eff = λ (1 + 0.5 cos), where cos compares detection and DSI gradients | Gradient-cosine weighting [15] |
| C | One-sided Gradient Vaccine: rotate the DSI gradient toward detection when cos falls below its running average | PCGrad, Gradient Vaccine |
| D | Every 20 steps, pick a λ multiplier from {0.5, ..., 1.5} using a one-step SGD prediction of detection loss | GDMD [5]; one-step estimate as in [14]; loosely model predictive control [13] |

## Results

### Held-out evaluation

1,000 images sampled (seed 42) from the 5,000-image val2017 split. All models were scored on the same images. A to D are the short-decay runs after epoch 3.

| Model | AP | AP50 | AP75 | AP small | AP medium | AP large | AR@100 |
|---|---|---|---|---|---|---|---|
| Pretrained, no fine-tuning | **50.35** | 66.82 | 54.31 | 23.61 | 48.18 | 69.55 | 71.18 |
| A (control) | 45.86 | 61.82 | 49.59 | 20.88 | 41.84 | 65.56 | 68.28 |
| B (cosine) | 46.02 | 62.12 | 49.75 | 21.09 | 41.83 | 65.52 | 68.12 |
| C (GradVac) | 46.10 | 62.04 | 50.10 | 20.84 | 42.17 | 65.47 | 68.48 |
| D (predictive) | 46.11 | 62.24 | 49.74 | 20.65 | 41.76 | 65.51 | 68.13 |

![Held-out AP](figures/heldout_ap.png)

- Fine-tuning cost 4.2 to 4.5 AP. Run A scores below the pretrained model on 75 of the 79 classes present in the sample.
- B, C and D finish 0.16, 0.24 and 0.25 AP above A. D never changed its loss weight, so it is effectively a repeat of A, and its 0.25 gap is the best noise estimate I have.
- Annotations use box area and no crowd flags. Compare these numbers with each other. The paper's 49.8 AP for this model uses the official annotations on all of val2017, and size buckets here also differ.

![Per-class AP, pretrained against run A](figures/heldout_per_class.png)

### Diagnostics: where did the accuracy go?

| Model | AP | AP50 | AP75 | vs pretrained (AP) |
|---|---|---|---|---|
| Pretrained | 50.35 | 66.82 | 54.31 | |
| Pretrained, batch norm statistics re-estimated on training batches (no weight updates) | 48.70 | 65.25 | 52.84 | −1.65 |
| A, original recipe | 45.86 | 61.82 | 49.59 | −4.49 |
| A, frozen batch norm, ~10x lower LR, 500 warm-up steps | 50.09 | 66.78 | 53.88 | −0.26 |

![Diagnostics](figures/diagnostics_ap.png)

- Changed batch norm statistics alone cost 1.65 AP, so they are a substantial part of the loss but not all of it (65 of 79 classes went down; class-resampling interval for the difference excludes zero). The check does not separate the batch size of 2 from the effect of augmented inputs.
- The gentler recipe avoids nearly all the loss (75 of 79 classes up against the original A; 0.26 AP below the pretrained model, with a class-resampling interval of −0.62 to +0.11). It changes three things at once, so it does not isolate a cause, and it does not beat the pretrained model. It may help mostly because the model moves less.
- It also woke up GAM: the AIFI gradient share fell to 7.5 to 8.0%, below the dead band, so λ went from 5 to 8.4 to 13.2 over the three epochs.
- One seed. The run was interrupted during the third epoch and resumed from the end of the second. B to D were not rerun with this recipe.

### Evaluation during training (images from the training split)

These runs were first scored on 1,000 other images from the COCO **train** split. The starting checkpoint had very likely trained on them, so **these AP values are inflated** and say nothing about generalization. I keep them because they include the schedule and learning-rate runs.

| Run | LR schedule | AP | AP50 | AP75 | AP small | Train time (min) |
|---|---|---|---|---|---|---|
| A | short decay | 54.61 | 71.78 | 59.82 | 28.42 | 30.6 |
| B | short decay | 54.72 | 71.61 | 59.94 | 27.00 | 35.6 |
| C | short decay | 54.97 | 71.98 | 59.65 | 28.49 | 36.1 |
| D | short decay | 54.84 | 71.92 | 60.13 | 27.92 | 31.2 |
| A | long decay | 54.50 | 71.91 | 59.29 | 27.49 | 31.5 |
| C | long decay | 54.56 | 71.51 | 59.59 | 27.74 | 36.6 |
| A | short decay, 1.5x LR | 53.69 | 70.57 | 58.85 | 26.98 | 31.1 |

![AP by epoch](figures/ap_by_epoch.png)

### What the logs show

- Run D never changed anything. The controller chose a multiplier of 1.0 on all 224 decisions (one further probe recorded no decision). Switching needed a cross-term ratio above 0.0175, and the largest observed was 0.0161. D therefore repeats A, and on the training-split set the two still differ by 0.23 AP at epoch 3 and 0.40 AP at epoch 2.
- On the training-split set, C's gain over A (0.36 AP with short decay, 0.06 with long decay) is about the size of that noise. Its correction averaged 0.37% of the AIFI gradient (median under 0.1%).
- B raised λ by about 5% on average (3,887 probes up, 603 down). The paper's static-weight ablation (DEIM-L) moves by about 0.1 AP between λ = 10, 20 and 30, so little effect is expected from 5%.
- In the seven original runs GAM never changed λ. The AIFI share stayed between 10.1% and 10.8%, inside the 10 to 12% dead band, so λ stayed at 5.0 in every epoch.
- On the training-split set, a 1.5x learning rate lost 0.92 AP against A, the largest gap among the training runs.
- B and C cost 16 to 18% more training time because they probe gradients on every step.

![Gradient cosine before and after surgery in run C](figures/gradvac_cosine.png)

## Engineering notes

- On a single GPU, upstream GAM matches parameter names beginning `module.encoder.encoder`, which only exist under distributed training. Without a fix the AIFI share reads as zero and the code resets λ to its default of 20. The patch matches both forms.
- The upstream λ update uses a ratio of odds, while equation 14 of the paper is a direct ratio. Run A keeps the upstream code.
- The config key `no_aug_epoch` controls the final flat stretch of the learning-rate schedule. Augmentation is set separately by the transform policy, so the "short decay" and "long decay" runs use the same augmentation: Mosaic and MixUp in epoch 1, photometric distortion, zoom-out, IoU crop and flips in all three.
- A positional-embedding device and dtype mismatch needed a one-line fix.
- B to D use `torch.autograd.grad` to get separate detection and DSI gradients for the AIFI parameters, then run the normal backward pass. Under mixed precision, C adds its correction before unscaling and clipping.

## Layout

```
notebooks/   Colab notebook that runs every experiment (outputs cleared)
patches/     gam_experiments.patch (used for all seven runs), pilot_fixes.patch
src/gam.py   the experiment module, copied out of the patch for reading
tests/       9 unit tests for the gradient math and training loop
configs/     config of the earlier 500/200-image pilot
results/     per-run config, manifest, logs, summary.csv; heldout_val1000/ metrics and split; diag_*/ diagnostics
scripts/     dataset download, held-out metric extraction, result analysis, diagnostics
figures/     plots generated by scripts/analyze_results.py
```

Run folders keep their original names: `v1` is the short-decay schedule, `v3` the long-decay schedule, and `confirm_A_s42_v2` the 1.5x learning-rate run. `confirm` is the name of the 3,000/1,000 stage.

## Reproducing

Rebuild the tables and figures from the saved logs:

```bash
pip install -r requirements-analysis.txt
python scripts/analyze_results.py
```

Apply the patch to the pinned upstream commit and run the tests:

```bash
git clone https://github.com/RT-DETRs/RT-DETRv4.git upstream
git -C upstream checkout 55fefaaed7efe2a5f72d0a18fd4e05965e35c292
git -C upstream apply ../patches/gam_experiments.patch
RTDETR_ROOT=upstream python tests/test_gam.py
```

To retrain, open the notebook on a Colab GPU. You need to supply the RT-DETRv4-S checkpoint (`RTv4-S-hgnet.pth`, linked from the upstream README), the DINOv3 ViT-B/16 weights (under Meta's license), and a zip of the image subset made with `scripts/download_coco_subset.py`. The notebook expects them in specific Google Drive folders. DINOv3 is pinned to commit `6876159a11b4df116f30f667f8c9888617df0751`.

## Limitations and next steps

- One seed per configuration, three epochs, 3,000 training images, 1,000 held-out images. The paper's gains were measured over full training.
- Held-out annotations use box area and no crowd flags, so absolute values are not directly comparable with published ones.
- Of the original runs, only the four short-decay ones were scored on held-out images.
- The gentler recipe changes batch norm, learning rate and warm-up together, and GAM behaved differently under it.
- B to D were not rerun with the gentler recipe.
- There is no run without distillation, so its share of the effect is unknown.

Next I would repeat A and C with three seeds each on the gentler recipe and score them on all of val2017 with the official annotations, change batch norm, learning rate and warm-up one at a time, add a run without distillation, and rescale D's penalties so that it can act.

## References

1. Liao et al. [RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models](https://arxiv.org/abs/2510.25257). arXiv:2510.25257.
2. Yu et al. [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782). NeurIPS 2020.
3. Wang et al. [Gradient Vaccine](https://arxiv.org/abs/2010.05874). ICLR 2021.
4. Chen et al. [GradNorm](https://arxiv.org/abs/1711.02257). ICML 2018.
5. Dong et al. [GDMD: Guiding Distribution Matching Distillation with Gradient-Based Reinforcement Learning](https://arxiv.org/abs/2604.19009). arXiv:2604.19009.
6. Siméoni et al. [DINOv3](https://arxiv.org/abs/2508.10104). arXiv:2508.10104.
7. Lin et al. [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312). ECCV 2014.
8. Zhao et al. [DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069). CVPR 2024.
9. Peng et al. [D-FINE](https://arxiv.org/abs/2410.13842). ICLR 2025.
10. Huang et al. [DEIM: DETR with Improved Matching for Fast Convergence](https://arxiv.org/abs/2412.04234). CVPR 2025.
11. RT-DETRv4 official code: [RT-DETRs/RT-DETRv4](https://github.com/RT-DETRs/RT-DETRv4); DINOv3 code: [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3).
12. [finedet/coco2017](https://huggingface.co/datasets/finedet/coco2017) dataset.
13. Mayne et al. [Constrained model predictive control: Stability and optimality](https://doi.org/10.1016/S0005-1098(99)00214-9). Automatica 36(6), 2000.
14. X. Lin et al. [Adaptive Auxiliary Task Weighting for Reinforcement Learning](https://papers.nips.cc/paper_files/paper/2019/hash/0e900ad84f63618452210ab8baae0218-Abstract.html). NeurIPS 2019.
15. Du et al. [Adapting Auxiliary Losses Using Gradient Similarity](https://arxiv.org/abs/1812.02224). arXiv:1812.02224.

## Use of AI tools

I used ChatGPT to learn the method and, at my direction, to implement code changes. I chose the research question, the constraints and which runs to do. Claude helped design variant D, analyze the saved logs, organize this repository and draft the writing.

## License

My code is under the MIT license in [`LICENSE`](LICENSE). The files in `patches/` and `src/` modify or extend RT-DETRv4, which is Apache-2.0 (copy in `patches/`).
