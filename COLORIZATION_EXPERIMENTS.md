# Colorization Experiments Log

All runs below use the **previous Phase 1 encoder**: the scratch-trained `bird_cnn_delayed_pooling` classifier trained on bounding-box bird crops. Colorization uses the same bird crops at 320×320 with the stratified 80/20 split (seed 42). The input is the grayscale image repeated to 3 channels, except in the Lab runs.

**Metric.** Validation PSNR = `10·log10(1 / MSE)`, where MSE is computed over **all validation pixels at once**, in RGB, with values in [0, 1]. Higher is better. The best epoch's value is reported, and each configuration was run once.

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
| 8 | U-Net, MSE loss (current `configs/colorization.yaml`) | RGB, MSE | Blocks 4–6 unfrozen | *not run yet* |

The best result so far is **#2, RGB U-Net with MAE loss and blocks 5–6 unfrozen, at 22.79 dB**.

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
   - Add **bird-only PSNR**, using the segmentation masks. Gray backgrounds are easy to predict and inflate full-image PSNR.
   - Rerun the best config (#2) with a second seed to estimate the noise floor.
2. **Cheap PSNR gains on the RGB MAE model.**
   - **Flip test-time augmentation:** average the predictions for the image and its mirror. This reduces variance and usually adds a little PSNR, with no retraining.
   - Run **#8** (blocks 4–6 unfrozen). Prefer **MAE** for it, since MAE was at least as good.
3. **Better encoder features.**
   - Use the segmentation-trained encoder if its classification accuracy improves.
   - Separately, consider fine-tuning the encoder on **grayscale** classification. That removes the color-to-gray input shift at its source.
   - Change one thing at a time so each gain can be attributed to its cause.
4. **Benchmarking (5% of the grade).** Run an open-source colorizer, such as Zhang et al.'s pretrained ECCV16/SIGGRAPH17 models, on the **same validation split**. Report the same metrics and explain the differences, for example vivid methods scoring lower on PSNR.
5. **Optional, only if time remains.** Fix the Lab run by computing the loss in RGB through a differentiable Lab→RGB conversion and unfreezing BatchNorm. This tests whether the loss/metric mismatch explains its 22.35 dB.

## Open items

- **Experiment #8** (MSE, blocks 4–6 unfrozen, the current config) has not been run.
- **Name mismatch:** `checkpoint_path` in `configs/colorization.yaml` says `blocks5_6` while `run_name` says `blocks4_5_6`.
- **GAN trainer:** `validate()` return-value mismatch, as noted in section 4.
- **Run-to-run noise:** not measured.
- **Second metric:** the brief requires more than one metric per task. We have PSNR and MAE; SSIM and a colorfulness score would cover structure and vividness.
