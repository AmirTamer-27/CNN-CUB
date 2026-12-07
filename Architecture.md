# Deep Learning Project Architecture and Experiment History

## 1. Project goal and current position

This project uses the CUB-200-2011 bird dataset for fine-grained species classification and bird image colorization. Classification is **Phase 1**: train an image encoder that learns useful bird features. Colorization is **Phase 2**: reuse that encoder in a U-Net that takes a grayscale bird image and reconstructs its colors.

The repository also contains a separate ImageNet-pretrained ResNeXt classification path. The colorization work currently uses the **scratch-trained delayed-pooling CNN**, not ResNeXt.

**Current position, as of December 4, 2026:** the RGB U-Net baseline, a conditional GAN variant, Lab color-bin classification, and Lab continuous regression have been explored. The most recent direction returns to RGB regression and changes its training loss from MAE to MSE. The current `configs/colorization.yaml` also unfreezes encoder blocks 4, 5, and 6. A result for this exact current configuration has **not** been established in the available history.

## 2. Data and evaluation boundaries

The scratch classification and colorization loaders use `Multimodal-Fatima/CUB_train`. They create an 80/20 split stratified by species label with seed 42. This keeps the validation class mix stable across comparable runs. `Multimodal-Fatima/CUB_test` is loaded separately for final classification testing; it is not part of training or validation.

For the main bird-crop experiments, the loader matches Hugging Face images to the original CUB `images.txt` and `bounding_boxes.txt` annotations. It crops the bird before the train/validation split, without adding a margin. Missing or ambiguous annotation matches cause an error rather than silently removing examples. The resulting image is resized to the configured square size with LANCZOS resampling and neutral gray padding.

Classification augmentation can include horizontal flips, contrast or brightness changes, a training-only random crop, and Cutout. Cutout replaces one random square with the same gray used for padding. Validation and test preparation are deterministic. The colorization configs currently disable these random augmentations: changing an image's colors would also change the target the model is supposed to recover.

The separate ResNeXt transfer-learning loader uses ImageNet normalization and its own augmentation pipeline. Its preprocessing and checkpoints should not be treated as interchangeable with the scratch CNN pipeline.

## 3. Phase 1: species classifier and reusable encoder

### Original scratch architecture

The first classifier was a six-block convolutional network. Each block extracts progressively more abstract image features; channel counts grow through **16, 32, 64, 128, 256, and 512**. Global average pooling converts the final feature maps to a 512-value representation, followed by dropout and a linear layer producing scores for 200 species.

The problem is fine-grained: two bird species can share overall shape and differ mainly in a small mark, wing pattern, or bill. This motivated experiments that preserve spatial detail and make the network focus on the bird.

### Why delayed pooling became central

The `BirdCNNDelayedPooling` variant keeps the first block at the original image resolution and starts spatial downsampling in block 2. Early pooling can discard small species cues before deeper layers can use them. Delaying it retains more detail, at the cost of more feature-map memory and computation.

Its six feature maps also make it suitable as a U-Net encoder: the decoder can retrieve information from shallow, high-resolution layers while using the deep layers for semantic context. The colorization encoder specifically requires weights from a `bird_cnn_delayed_pooling` classification run.

### Classification trials and what they tested

| Trial | Reason for trying it | Recorded conclusion or status |
| --- | --- | --- |
| Initial scratch CNN, then flip/contrast and dropout regularization | Establish a baseline and address overfitting | Implemented and trained; early experiments showed a substantial train/validation gap. |
| Delayed pooling | Preserve small species details | Became the encoder family used for later classification and colorization work. |
| Larger 320-pixel inputs | Give fine markings more pixels | Used in the later leading scratch experiments. |
| Cutout | Reduce reliance on one visible patch | A 70-epoch log reached **40.12% best validation accuracy**; the intervention alone was not the final answer. |
| Validation-loss learning-rate plateau | Reduce the step size when progress stalls | A logged 70-epoch trial reached **43.12% best validation accuracy**. A later Cutout-plus-plateau log reached **45.45%**. These logs are not controlled evidence that the scheduler alone caused each gain. |
| Bounding-box bird crops | Remove distracting backgrounds and devote pixels to the subject | A logged bounding-box trial reached **56.80% best validation accuracy** over 70 epochs, the highest value in the local logs reviewed for this document. |
| Random crops within bird crops | Vary the visible bird region | A logged 70-epoch trial reached **56.46% best validation accuracy**. It did not establish a gain over the logged bounding-box result. |
| Dropout2d after convolution blocks | Regularize feature maps rather than individual classifier values | A logged 100-epoch run reached **56.63% best validation accuracy**. Its budget and other settings need to be checked before attributing the difference to Dropout2d. |
| Multi-depth features | Combine shallow and deep features for classification | Implemented as a separate model. No comparable numeric result is asserted here. |
| Custom residual CNN and scratch ResNet-18 | Test residual feature learning against the six-block family | Implemented as separate architectures. Neither replaces the colorization encoder in the current code. |
| Cross-entropy plus cosine loss, cosine learning-rate schedule, AdamW, grid and random search | Explore objective, optimization, and regularization choices | Code and configurations exist. A config's presence does not establish a completed or superior run. |
| ImageNet-pretrained ResNeXt-101 | Compare scratch learning with transfer learning | Implemented with a classifier-only first stage and a later fine-tuning stage. It uses a separate loader and is not the Phase 2 encoder. |

The scratch CLI logs cross-entropy, accuracy, and macro recall. Saved scratch-classification weights are from the **final epoch**. A run's `best_val_accuracy` may therefore describe an earlier epoch and **does not necessarily describe its uploaded weights**. This matters when selecting a Phase 1 run for colorization or the official test command.

Grad-CAM validation analysis is available for inspecting where a saved classifier looks on correct, incorrect, and high-loss images. The official test command evaluates selected MLflow weights on `CUB_test` and produces aggregate and per-species metrics. The available record does not establish a final test score for the selected colorization encoder.

## 4. Phase 2: shared colorization architecture

The colorization training command downloads a Phase 1 run's weights from MLflow, constructs the delayed-pooling classifier, and loads its state. The classification head is no longer used to predict species during colorization. Instead, the six convolution blocks provide feature maps at several resolutions.

The U-Net decoder works from the deepest features back toward full image resolution. At each of five stages it:

1. Upsamples its current features to the size of a shallower encoder map.
2. Concatenates that encoder map as a **skip connection**.
3. Refines the combined features with two convolution, batch-normalization, and ReLU sequences.

Deep features help identify bird parts and context. Shallow skip features restore boundaries and texture that downsampling would otherwise lose. A final 1×1 convolution maps the decoder's 16 channels to the required per-pixel outputs.

The encoder starts frozen. A configuration can unfreeze named blocks; decoder parameters use a larger learning rate than unfrozen encoder parameters. This is meant to learn a new colorization head without immediately overwriting the useful Phase 1 features. The model keeps frozen encoder blocks in evaluation mode. When `adapt_trainable_batch_norm` is enabled, batch-normalization statistics in selected trainable blocks can adapt to grayscale input.

Colorization uses the same stratified split and, in the current configs, bounding-box bird crops at 320×320. Runs log to the `bird-colorization` MLflow experiment and retain a link to the source encoder run. Colorization checkpoints save the decoder and any explicitly trainable encoder blocks; analysis reconstructs the remaining encoder from the linked Phase 1 run.

## 5. Colorization trials and reasoning

### A. RGB regression baseline

The baseline converts the target RGB image to grayscale and repeats the grayscale channel three times so the existing three-channel encoder can accept it. The U-Net predicts three RGB values per pixel, bounded to `[0, 1]` by a sigmoid. Initially, training minimized mean absolute error:

$$\operatorname{MAE}=\operatorname{mean}(|\hat I-I|).$$

The validation loop also reports RGB MAE and PSNR. PSNR is derived from RGB mean squared error, with images in `[0,1]`:

$$\operatorname{PSNR}=10\log_{10}\left(\frac{1}{\operatorname{MSE}}\right).$$

The earlier RGB experiments achieved roughly **21.5–21.9 dB validation PSNR** and **0.039–0.040 validation MAE**, according to the recorded experiment discussions. Unfreezing the last two encoder blocks produced a small improvement. These are historical ranges, not a result for the latest config.

**Limitation:** a grayscale image may support several plausible colors. A pixelwise regression loss rewards a safe average of them, which can produce dull colors even when the output is structurally accurate. MAE and PSNR also do not fully describe whether a colorization looks convincing.

### B. Conditional GAN

The GAN trial reused the RGB U-Net as a generator and added a discriminator that receives the grayscale image together with either the real RGB image or the generated one. The discriminator produces one real/fake score for the whole image. The generator combines RGB MAE with a smaller adversarial term. The intent was to encourage plausible, vivid colors beyond what pixelwise MAE rewards.

The experiment was judged unsuccessful in our prior discussion, so we returned to the simpler U-Net. The current GAN trainer also has a code-level issue to resolve before rerunning it: it expects two values from the shared `validate` function, while that function currently returns **MAE, MSE, and PSNR**. The present code therefore should not be cited as a working, reproducible GAN evaluation without that correction.

### C. Lab color-bin classification

Lab separates lightness **L** from the two color channels **a** and **b**. This trial gives the encoder a three-channel repetition of normalized L and predicts a score for each of **313 discrete a/b color bins** at every pixel. Each target pixel is assigned its nearest bin; training uses per-pixel cross-entropy. At evaluation, the highest-scoring bin supplies a/b, which is combined with the original L and converted to RGB.

The motivation was to let the model choose a plausible color mode instead of averaging different colors together. The recorded frozen-encoder run improved validation cross-entropy from about **2.1955 to 2.0691** over epochs 1–6, while RGB MAE moved from about **0.0406 to 0.0389** and PSNR from about **21.52 to 21.86 dB**. We nevertheless judged the visual/result trade-off insufficient to keep this architecture as the main path.

This implementation uses nearest-bin targets and argmax reconstruction. It does **not** implement rare-color reweighting or a soft distribution over bins. Claims about those methods should not be attributed to this trial.

### D. Continuous Lab regression

This experiment also supplies L to the encoder but predicts two normalized continuous a/b channels with a tanh output. It combines the predicted a/b with the original L, converts both prediction and target back to RGB, and measures RGB MAE, MSE, and PSNR. The goal was to remove the discrete-bin output while keeping luminance separate from chroma.

It was an experimental alternative, not the current main config. Lab-to-RGB conversion can clamp values to `[0,1]`, so a Lab training loss and an RGB validation metric are related but not identical objectives.

### E. Return to RGB with MSE and partial encoder fine-tuning

The latest direction returns to the original RGB-output U-Net and sets `loss_function: MSE` in `configs/colorization.yaml`:

$$\operatorname{MSE}=\operatorname{mean}((\hat I-I)^2).$$

MSE penalizes large pixel errors more strongly than MAE and aligns directly with the squared-error quantity underlying PSNR. This is a testable reason to try it, **not a guarantee of better perceived colors or validation PSNR**.

The training script now selects MAE or MSE from the config. It uses the corresponding **RGB validation loss** for checkpoint selection and early stopping, while continuing to report RGB MAE, RGB MSE, and PSNR. Thus an MSE run is selected on validation MSE; the best MAE and PSNR logged for that run can occur at different epochs.

The current config names encoder blocks **4, 5, and 6** as trainable, enables batch-normalization adaptation in those blocks, and sets decoder and encoder learning rates to `0.001` and `0.00008` respectively. These deeper blocks can adapt high-level features to grayscale colorization while early blocks retain more of their Phase 1 representation. This is a wider fine-tuning experiment than the earlier request to unfreeze only blocks 5 and 6.

**Result status:** no completed metric for this exact MSE plus blocks-4/5/6 setup appears in the available local logs or conversation history. The configured `run_name` says `blocks4_5_6`, but its checkpoint filename says `blocks5_6`; the block list is the authoritative setting for what trains. The names should be aligned before relying on filenames as experiment records.

## 6. How runs are compared

For classification, compare validation accuracy, macro recall, loss curves, and Grad-CAM examples under the **same split and preprocessing**. A higher training accuracy with flat or declining validation accuracy signals poor generalization. Compare official test results only after selecting the model from validation.

For colorization, use the same validation images and compare:

- **RGB MAE and MSE:** pixel reconstruction error.
- **PSNR:** a logarithmic measure based on MSE; larger is better.
- **Visual samples:** color vividness, plausible plumage, clean boundaries, and whether the model simply predicts safe brown or gray.

A good PSNR can coexist with dull images because conservative colors may minimize average pixel error. The existing `analyzeValidation.py` is intended to show validation targets next to predictions from a saved RGB or continuous-Lab run. Keep the source encoder run ID, colorization run ID, config, and checkpoint together when presenting a result.

## 7. Where the main pieces live

| Location | Responsibility |
| --- | --- |
| `src/data/dataset.py`, `bounding_boxes.py`, `transforms.py` | Split, bird crops, preparation, augmentation, and loaders |
| `src/models/bird_cnn_delayed_pooling.py` | Phase 1 CNN and the Phase 2 encoder blocks |
| `src/cli.py`, `src/training/trainer.py` | Scratch classification training and evaluation entry points |
| `src/models/transfer.py`, `src/data/transfer_dataset.py` | Separate pretrained ResNeXt path |
| `src/models/colorization_unet.py` | RGB and continuous-Lab U-Nets, skip connections, encoder freezing |
| `src/training/colorization/train.py`, `lab_colors.py` | RGB/Lab regression training, metrics, checkpointing, color conversion |
| `src/models/colorization_crossEntropyBins_unet.py`, `src/training/colorization_crossEntropyBins/` | Discrete Lab-bin trial |
| `src/models/colorization_gan.py`, `src/training/colorization_gan/` | Conditional GAN trial |
| `configs/` | Experiment settings; inspect the exact config used for each recorded run |
| `reports/training_logs/` | Locally retained classification training evidence |
| MLflow/DagsHub | Run parameters, metrics, linked encoder IDs, and uploaded checkpoints |

The general `README.md` and parts of `PROJECT_GUIDE.md` describe earlier stages of the repository. For the current colorization setup, read the active YAML and training code alongside this history.
