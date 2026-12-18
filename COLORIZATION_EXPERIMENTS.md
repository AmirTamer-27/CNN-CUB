# Colorization Experiments Log

Runs 1–8 use the **previous Phase 1 encoder**: the scratch-trained `bird_cnn_delayed_pooling` classifier trained on bounding-box bird crops. Colorization uses the same bird crops at 320×320 with the stratified 80/20 split (seed 42). The input is the grayscale image repeated to 3 channels, except in the Lab runs.

Runs 9–12 add two changes, each covered in its own section below:
- a **segmentation-trained encoder** and segmented input images (background painted gray), and
- a **YCbCr output mode** that keeps the input lightness and predicts only color.

**Metric.** Validation PSNR = `10·log10(1 / MSE)`, where MSE is computed over **all validation pixels at once**, in RGB, with values in [0, 1]. Higher is better. The best epoch's value is reported, and each configuration was run once.

There are two PSNR regions, and they must not be mixed in one comparison:
- **Full PSNR:** every pixel of the 320×320 image. This is what runs 1–8 logged.
- **Bird PSNR:** only bird pixels, each pixel weighted by the soft segmentation mask (alpha). The background gets weight `1 − alpha`. Computed by `evaluate_bird_pixels.py`, or during training with `validation_region: bird`.

## Results summary

| # | Experiment | Output / loss | Encoder | Val PSNR (dB) |
|---|---|---|---|---|
| 1 | U-Net + skip connections | RGB, MAE | Frozen | 22.63 |
| 2 | Same as #1 | RGB, MAE | Blocks 5–6 unfrozen | **22.79** (22.7856) |
| 3 | Color-bin classification (313 Lab a/b bins) | Per-pixel cross-entropy | Frozen | 21.86 (21.856) |
| 4 | Conditional GAN (U-Net generator + discriminator) | RGB, MAE + adversarial | As in #1/#2 | 22.55 |
| 5 | Lab continuous regression (predict a/b, keep L) | Normalized a/b | Frozen | 22.35 (22.349) |
| 6 | U-Net, MSE loss | RGB, MSE | Frozen | 22.54 |
| 7 | U-Net, MSE loss | RGB, MSE | Blocks 5–6 unfrozen | 22.73 |
| 8 | U-Net, MSE loss | RGB, MSE | Blocks 4–6 unfrozen | *not run* |

**New encoder and output-mode runs.** All use MAE loss and blocks 5–6 unfrozen with adapted BatchNorm, the #2 setup.

| # | Input images | Encoder | Output | Full PSNR | Bird PSNR | Bird gain over gray input |
|---|---|---|---|---|---|---|
| 2 | Bbox crops | Old (bbox) | RGB | 22.79 logged / 22.95 re-scored | 21.64 | +1.13 |
| 9 | Segmented | Segmentation | RGB | 27.24 (inflated, see §9) | 21.82 | +0.88 |
| 10 | Bbox crops | Old (bbox) | **YCbCr** | 22.95 | `[TODO]` | `[TODO]` |
| 11 | Segmented | Segmentation | **YCbCr** | `[TODO]` | `[TODO]` (best seen 22.25 at epoch 8) | `[TODO]` |
| 12 | Bbox crops | Segmentation | YCbCr | *proposed* | | |
| 13 | Bbox crops | Old (bbox), + global fusion | YCbCr | 22.998 (best epoch) | `[TODO]` | `[TODO]` |
| 14 | Bbox crops | Old (bbox), + global fusion, plateau LR + PSNR checkpointing | YCbCr | **23.041** (best epoch) | `[TODO]` | `[TODO]` |

Background PSNR for #9 was 39.75 dB. Bird and gain columns for #10–11 come from `evaluate_bird_pixels.py` on each run's saved checkpoint.

The best full-image result is **#14, YCbCr + global fusion + plateau LR, at 23.04 dB** (#13: 23.00, #10: 22.95). All three are within about 0.1 dB of each other, and whether they beat #2 depends on the reproduction issue described in §10.

> **How to read the gaps.** Most differences are 0.05–0.25 dB from single runs. We have not measured how much PSNR moves between two runs that differ only in random seed. Until we do, gaps below about 0.1–0.15 dB (e.g. #2 vs #7, #4 vs #6) should be treated as *possibly noise*, not as evidence that one setup is better.

## 1–2. RGB U-Net with MAE loss

**Setup.** The six encoder blocks feed a five-stage decoder through skip connections: shallow maps restore edges and texture, while deep maps provide semantics such as "this is a wing". A sigmoid output gives RGB values in [0, 1]. The loss is L1 (MAE).

**Reasoning for unfreezing.** The encoder was trained to classify **color** images. In colorization it receives **grayscale** images, so its features were never optimized for this input or this task. Unfreezing the last two blocks lets the high-level features adapt.

**Result.** Unfreezing raised PSNR from 22.63 to 22.79 dB. The gain is small but goes in the expected direction.

**Diagnosis from validation samples.** The outputs were **under-saturated**. Our explanation is that the same grayscale feather pattern can belong to differently colored birds. The encoder produces similar features for both, so the decoder sees essentially the same input with different targets, for example blue on one bird and yellow on another. A regression loss is minimized by hedging between those targets, and the hedge is a dull, desaturated color.

*Added analysis:* this is the **multimodality problem** of colorization: one grayscale input has several plausible colorings. The precise form of the hedge depends on the loss; see the MAE vs MSE section below.

## 3. Color-bin classification

**Idea.** Turn per-pixel color prediction into classification over 313 quantized a/b bins. A classifier can put probability on "blue" *and* "yellow" and then pick one, instead of averaging them.

**Result.** 21.86 dB, the worst run.

*Added analysis:* this is expected. Picking a vivid but wrong mode costs more squared error than a hedged color. The implementation also had no rare-color rebalancing and used argmax decoding without temperature or annealed-mean, so it can't be credited with the published versions of this method. Our cross-entropy run was also short (6 epochs recorded).

## 4. Conditional GAN

**Idea.** A discriminator penalizes outputs that look unrealistic, including dull colors, which pushes the generator toward vivid, plausible colorings.

**Result.** 22.55 dB, below the plain MAE U-Net. We returned to the simpler model.

*Added analysis:* like color bins, a GAN is designed to improve realism, not PSNR. Adversarial training tends to *lower* PSNR because it penalizes the safe average. The GAN trainer also currently expects two values from the shared `validate()`, which now returns three (MAE, MSE, PSNR). It must be fixed before rerunning.

## 5. Lab continuous regression

**Idea.** Lab separates lightness **L** from color **a/b**. Since L is exactly the grayscale input, the model only predicts a/b and can't damage lightness. The hope was that this reduces how much the model has to predict.

**Result.** 22.35 dB with a frozen encoder, below RGB frozen (22.63).

**Our hypothesis.** The metric pipeline converts predictions back to RGB before computing PSNR, and this could be the cause.

*Added analysis (correction):*
- **The RGB conversion for the metric is correct, not a bug.** PSNR has to be computed in the same space for every run, or the runs can't be compared.
- **Lab does not store saturation for free.** Saturation (chroma) is `sqrt(a² + b²)`, which the model still predicts. Lab only removes lightness from the prediction. Averaging blue and yellow in a/b space also gives a ≈ 0, b ≈ 0, which is gray, so **Lab regression has the same averaging problem**.
- **More likely causes of the lower score:**
  1. **Loss/metric mismatch.** Training minimized error on normalized a/b. The Lab→RGB conversion is nonlinear and clamps out-of-gamut colors, so the best a/b error is not the best RGB MSE.
  2. **Input shift for a frozen encoder.** The encoder learned on RGB images, and the RGB runs feed it `rgb_to_grayscale` (a linear weighting of R, G, B). The Lab run feeds it `L/100`, which is a non-linear, roughly cube-root curve of luminance with a different distribution. A frozen encoder and its BatchNorm statistics can't adapt to that shift.

## 6–7. Switching the loss to MSE

**Idea.** PSNR is a direct function of MSE, so training on MSE should optimize the reported metric directly.

**Result.** Frozen: 22.54 dB (MAE gave 22.63). Blocks 5–6 unfrozen: 22.73 dB (MAE gave 22.79). MSE did **not** beat MAE, even though it is aligned with the metric. With single runs, the 0.06–0.09 dB gap may be noise.

## 9. Segmentation-trained encoder

**Why we tried it.** The colorization encoder is the Phase 1 classifier. A bbox crop still contains branches, sky and water, so part of what the classifier learns is background context. CUB ships a soft segmentation mask for every image. Training the classifier on images with the background removed should force its features onto the bird itself, and those features should transfer better to coloring the bird.

**How the images are built.** Each mask is a grayscale PNG with values 0–255, read as `alpha` in [0, 1] (1 = bird). Each pixel is blended as `alpha·image + (1 − alpha)·gray(128)`, so the background becomes flat gray and soft edges fade smoothly. The result is then cropped to the bounding box and resized and padded to 320×320 as before (`src/data/segmentation.py`). Only one of `use_bounding_boxes` or `use_segmentation` may be true, and the code checks this at startup.

**Classification result.** The segmentation encoder gained about **7–8 percentage points** of validation accuracy over the bbox encoder: `[TODO: old val acc]` → `[TODO: new val acc]` (run `3a28d79b14ff4661a6f553ea9fa7c0ca`). It used the best bbox random-search hyperparameters, early stopping (patience 15, min_delta 0.2), and kept the best checkpoint.

**Colorization result (#9, RGB, MAE, blocks 5–6).** The run logged **27.24 dB** full PSNR, which looked like a jump of more than 4 dB over #2. It was not one:

| Run | Full PSNR | Bird PSNR | Background PSNR | Bird gain over gray input |
|---|---|---|---|---|
| #2 old encoder, bbox crops | 22.95 (re-scored) | 21.64 | — | +1.13 |
| #9 segmentation encoder, segmented images | 27.24 | 21.82 | 39.75 | +0.88 |

- **Why full PSNR was inflated.** In segmented images the background is the same flat gray in both the input and the target. The model only has to output gray there, which it learns almost immediately, so background pixels have near-zero error (39.75 dB). Because PSNR averages MSE over all pixels first, a large block of near-perfect pixels pulls the full-image number far up. The 27 dB measures the background, not the colorization.
- **Bird PSNR is the fair comparison.** On bird pixels the two runs are 21.82 vs 21.64 dB, a **+0.18 dB** difference. This is within the range we suspect is single-run noise.
- **The gain over gray input moved the other way (+0.88 vs +1.13).** The "gray input" baseline scores the raw grayscale image against the color target, so it measures how hard the pixels are before the model does anything. It differs between the two runs (about 20.94 vs 20.51 dB) because soft mask edges blend background gray into the outermost bird pixels, which makes them easier. So part of #9's higher bird PSNR comes from easier pixels, not a better model. Measured as improvement over its own starting point, the segmentation run improved *less*.

**Conclusion.** The segmentation encoder clearly improved **classification**. It did **not** show a clear improvement in **colorization** of the bird. A plausible reason is that classification and colorization need different information: the classifier needs features that tell species apart, while colorization needs per-pixel color cues, and removing the background does not add those.

**Lesson for evaluation.** Any run whose background differs in difficulty, such as gray-filled versus natural, can only be compared on bird PSNR. We added `validation_region: bird` to training so checkpoint selection and early stopping can follow bird PSNR. It also logs full and background PSNR every epoch.

## 10. YCbCr output mode (replaces Lab)

**Idea.** Same goal as Lab (§5): the grayscale input already contains the image's lightness, so the model should not have to predict it and should not be able to damage it. The model predicts only the two color channels, and lightness is copied from the input.

**How it works** (`BirdYCbCrUNet`, `color_space: ycbcr`):
- YCbCr splits a pixel into **Y** (luma, lightness) and **Cb / Cr** (blue-difference and red-difference color). It is a **linear** transform of RGB.
- The luma weights are `Y = 0.2989·R + 0.587·G + 0.114·B`, the same weights `rgb_to_grayscale` uses to build the encoder input. So **Y is exactly the input gray channel**, with no approximation.
- The decoder outputs 2 channels, mapped through `0.5·tanh(·)` to Cb, Cr ∈ (−0.5, 0.5), the range real images occupy. At initialization the output is near 0, which means no color, so the model starts from the gray image instead of a random one.
- RGB is rebuilt with red and blue from the chroma, and green solved from the luma equation. The output's luma therefore equals the input luma exactly, so lightness cannot drift.
- **The loss and PSNR are both computed in RGB**, exactly as in the RGB runs. The output is clamped to [0, 1] only for evaluation. During training it stays unclamped, so out-of-range pixels still get a gradient pushing them back.

**Why it should beat Lab.** Lab lost to RGB (22.35 vs 22.63 frozen) because of three problems, and YCbCr removes all three:

| Problem | Lab run (#5) | YCbCr |
|---|---|---|
| **What the encoder sees** | `L/100`: L* is a cube-root curve of luminance, a different distribution from the `rgb_to_grayscale` images the encoder was trained on. The frozen encoder and its BatchNorm statistics saw shifted inputs. | The same `rgb_to_grayscale` input as every RGB run. No input shift. |
| **What the loss measures** | Error on normalized a/b. PSNR is measured in RGB after a nonlinear conversion, so the a/b-optimal prediction is not the RGB-MSE-optimal one. | Loss in RGB, the same space as PSNR. Training optimizes what is reported. |
| **Conversion behavior** | Nonlinear Lab→RGB with gamma curves. Many a/b pairs fall outside the RGB gamut and get clamped, which hides errors and distorts gradients. | Linear: a chroma error maps to an RGB error by a fixed scale. Gradients pass through cleanly. |

YCbCr keeps the one benefit Lab offered, that lightness is never predicted, without these costs. The averaging problem remains: hedging between blue and yellow chroma still gives near-zero chroma, which is gray. YCbCr protects lightness, not saturation.

**Results.**
- **#10 (bbox crops, old encoder): 22.95 dB full PSNR**, versus 22.79 logged for the same setup in RGB (#2), so **+0.16 dB**. Bird PSNR: `[TODO]`.
- **#11 (segmented, segmentation encoder):** final bird PSNR `[TODO]`. During training, bird PSNR swung between 21.67 and 22.25 dB from one epoch to the next.

**Caution about the +0.16 dB.** When `evaluate_bird_pixels.py` re-scored the saved #2 RGB checkpoint, its full PSNR came out at **22.95 dB, not the 22.79 logged during training**. That 0.17 dB discrepancy is still unexplained. A `--cross-check` run is pending. If 22.95 is the correct figure for #2, then YCbCr **ties** RGB rather than beating it. The fair comparison is to re-score #10 with the same tool and compare both re-scored numbers, both full and bird.

**Checkpoint-selection caveat found during #11.** The checkpoint is chosen by the lowest validation loss, which is **MAE** for MAE runs, not by the highest PSNR. In #11, epoch 8 had the best PSNR (22.25) but MAE 0.0415, while epoch 9 had MAE 0.0414 but PSNR 21.88. The saved weights were therefore epoch 9's. MLflow's `best_validation_psnr` is the maximum over epochs and does **not** necessarily belong to the saved checkpoint. Option under consideration: a `checkpoint_metric: psnr` setting.

## 13–14. Global fusion (YCbCr, MAE, blocks 5–6 unfrozen)

**Why we tried it.** The plain U-Net decodes each pixel from a small neighbourhood of the 10×10 bottleneck, so evidence far away (the head, which identifies the species) cannot influence the belly's color. Global fusion copies the encoder's 512-number global average pool to every bottleneck position and mixes it in with a 1×1 convolution (`colorization_global_fusion_unet.py`). Nothing downstream of the bottleneck changes. It targets the multimodality problem (§1–2) from the information side: give the decoder the species-level cue instead of changing the loss.

**Results** (best-epoch full PSNR from MLflow):

| Run | Config | Best PSNR (dB) |
|---|---|---|
| #13 | MLflow run `..._globalFusion_psnr`: no scheduler, checkpoint by PSNR, patience 10, min_delta 0.02 dB. Best epoch 15 of 23. | 22.998 |
| #14 | MLflow run `..._globalFusion_plateau_psnr`: same, plus plateau LR (×0.5, patience 3). Best epoch 14 of 24. | 23.041 |

(Checked against the MLflow params on 2026-12-15. The repo file `colorization_global_fusion.yaml` still says MAE checkpointing and patience 8, so it is **not** what #13 ran with. Treat the MLflow params as the truth.)

**Reading them.**
- #14 beat #13 by **0.043 dB**, far below the ~0.1–0.15 dB we treat as possible noise. The two runs differ **only in the scheduler**, so the comparison is clean, but one 0.04 dB gap from single runs does not show the scheduler helps.
- In both runs the saved checkpoint is the best-PSNR epoch, so the reported numbers match the weights.
- Both runs peak around epoch 14–15 and stop at 23–24 epochs, which points to quick overfitting (see the augmentation note in the code review).
- Against #10 (plain YCbCr, 22.95): +0.05 dB (#13) and +0.09 dB (#14). Also within the noise range, so global fusion is **not yet shown to help**. Re-score all three with `evaluate_bird_pixels.py` for a like-for-like comparison, as in the §10 caution.
- Still missing for a clean ablation: the plain YCbCr model with the plateau/PSNR settings (`colorization_plateau_psnr.yaml`), which separates the scheduler's effect from global fusion's.

## References behind the methods

- **Color bins (§3):** Zhang, Isola, Efros, *Colorful Image Colorization*, ECCV 2016. Predicts a distribution over quantized Lab a/b bins instead of a continuous color, to handle multimodality.
- **GAN (§4):** Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks* (pix2pix), CVPR 2017. Pairs a conditional discriminator with a U-Net generator and a pixel (L1) loss.

## Current decision: segmented images vs bbox crops

| | Bbox crops, full PSNR | Segmented images, bird PSNR |
|---|---|---|
| Comparable with runs 1–8 | Yes, same data and metric | No. Only #2 and #9 have bird PSNR so far. |
| What the number measures | Bird **plus** the natural background inside the box | The bird only |
| Comparable with published results | Closer. Papers report full-image PSNR on natural images. | No standard equivalent |
| Inflation risk | Some, because sky and plain backgrounds are easy | None for bird PSNR. Full PSNR is meaningless here. |
| Colorization gain shown so far | — | +0.18 dB bird PSNR from the new encoder, likely noise |

**Leaning:** continue on **bbox crops with full PSNR as the main metric**, because most experiments and the best results already use that setup. Report **bird PSNR as a secondary metric** for the final models using `evaluate_bird_pixels.py`, which also works on bbox runs. That covers the "the background inflates PSNR" question in the discussion without switching pipelines. Final decision: `[TODO]`.

## MAE vs MSE: how they shape optimization here

Take one pixel whose grayscale pattern is shared by blue birds (target `b`) and yellow birds (target `y`). In each RGB channel:

| | MSE `(ŷ − t)²` | MAE `|ŷ − t|` |
|---|---|---|
| Best constant prediction | The **mean** of plausible targets. 50/50 blue/yellow gives the midpoint, which is grayish. | The **median**. At 60/40 it picks the majority color outright; at exactly 50/50, any value between them is equally good. |
| Gradient | `2(ŷ − t)`: proportional to the error | `sign(ŷ − t)`: same size for every pixel |
| Which pixels drive learning | Large-error pixels dominate. Those are mostly the ambiguous, inherently unpredictable plumage colors. Well-predicted pixels (background, gray or brown birds) contribute almost nothing once their error is small. | Every pixel pulls equally, so the many easy pixels keep being refined. Outliers can't dominate. |
| Effect on saturation | Systematically pulls toward the average color, which means **more desaturation**. | Less averaging per channel, so usually a bit more vivid. This is why pix2pix-style models use L1. |

**Why MSE didn't win even though PSNR is built on MSE:**

- **In theory MSE should win on PSNR.** The prediction that minimizes squared error is the conditional mean, and that is also what maximizes PSNR. Our dataset-level PSNR is computed from total MSE, so the objectives match exactly.
- **So the gap comes from optimization and generalization, not the objective:**
  - With MSE, most of the gradient comes from the hard ambiguous pixels, where the remaining error is largely irreducible. The network spends effort fitting colors it can't really predict, and that can overfit the training birds.
  - With MAE, the gradient keeps refining the large majority of easy pixels, and that may carry over better to validation.
- **The hyperparameters were tuned for MAE.** The learning rates and early stopping were set during the MAE runs and were not retuned for MSE.
- **Single-seed noise** may explain much or all of the gap.

**A prediction we can check.** The MSE runs should look **more desaturated** than the MAE runs in the validation samples, because the mean hedges more than the median.

## The key tension

PSNR rewards the conditional mean, and the conditional mean is the desaturated color. So **the dullness we diagnosed is partly the PSNR-optimal behavior**, not only a model flaw. Every method aimed at vividness (bins, GAN) lowered PSNR, which is consistent with the colorization literature, where vivid methods typically score lower on PSNR. We need to decide which goal each experiment serves:

- **PSNR / MAE (numerical fidelity):** improve the encoder's features and the conditional-mean estimate.
- **Visual plausibility and vividness:** report a separate metric for it and accept a possible PSNR cost.

## Next steps (proposed, in priority order)

The Milestone 2 deadline is **18 Dec**, and captioning shares it. Colorization is 10% of the grade, judged on completeness, result quality and *understanding*, not on PSNR alone.

1. **Lock in the evaluation (cheap, high value for the report).**
   - Add **SSIM** (structure) and a **colorfulness** score (Hasler–Süsstrunk) next to PSNR and MAE. This makes the PSNR-vs-vividness trade-off measurable instead of only described.
   - ~~Add **bird-only PSNR**~~ **Done:** `evaluate_bird_pixels.py` and `validation_region: bird`.
   - Rerun the best config (now #10) with a second seed to estimate the noise floor. Most of the gaps we are deciding on (+0.16, +0.18 dB) are smaller than the epoch-to-epoch swing seen in #11.
   - Resolve the 22.79 vs 22.95 reproduction mismatch for #2 before claiming YCbCr beats RGB.
2. **Cheap PSNR gains on the RGB MAE model.**
   - **Flip test-time augmentation:** average the predictions for the image and its mirror. This reduces variance and usually adds a little PSNR, with no retraining.
   - Run **#8** (blocks 4–6 unfrozen), now on top of YCbCr. Prefer **MAE**, since MAE was at least as good.
3. **Better encoder features.**
   - ~~Use the segmentation-trained encoder~~ **Tried (#9, #11):** better classification, no clear colorization gain. Remaining test: segmentation encoder on **bbox crops** (#12). Note that it would then see backgrounds it never trained on.
   - Separately, consider fine-tuning the encoder on **grayscale** classification. That removes the color-to-gray input shift at its source.
   - Change one thing at a time so each gain can be attributed to its cause.
4. **Benchmarking (5% of the grade).** Run an open-source colorizer, such as Zhang et al.'s pretrained ECCV16/SIGGRAPH17 models, on the **same validation split**. Report the same metrics and explain the differences, for example vivid methods scoring lower on PSNR.
5. ~~Fix the Lab run~~ **Superseded by YCbCr (§10),** which removes the same problems more simply. Lab training was removed from the code. Old Lab runs can still be loaded for analysis.

## Test set results (official CUB test split)

Final from-scratch-encoder model: U-Net with global fusion, YCbCr output, blocks 5–6 fine-tuned, plateau scheduler.

| Images | MAE | MSE | PSNR (dB) |
|---|---|---|---|
| 5794 | 0.0358 | 0.004902 | **23.10** |

- Colorization run `6c24ee822de240968acd7218559f0190`, encoder run `6e6ca9d5dfd24a8399a690aa31c0dbdf`.
- Bounding-box crops, 320 px, full-image metrics. Validation PSNR of the same checkpoint: 23.04 dB.
- Produced with `analyzeValidation --split test`. Not logged to MLflow.

## Open items

- **Experiment #8** (blocks 4–6 unfrozen) has not been run.
- **Reproduction mismatch:** #2 logged 22.79 dB but re-scored at 22.95 dB. A `--cross-check` run is pending.
- **Checkpoint metric:** checkpoints are chosen by lowest MAE, not highest PSNR (§10).
- **Missing numbers:** classification accuracies (§9), and #10 and #11 bird PSNR and gain (§10).
- **GAN trainer:** `validate()` return-value mismatch, as noted in section 4.
- **Run-to-run noise:** not measured.
- **Second metric:** the brief requires more than one metric per task. We have PSNR and MAE; SSIM and a colorfulness score would cover structure and vividness.
