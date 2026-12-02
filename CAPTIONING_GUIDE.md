# Image captioning structure and training flow

Companion to `PROJECT_GUIDE.md`. The classification pipeline is unchanged; this
adds a second task that reuses the same backbones, the same YAML-config style
and the same MLflow server.

## What goes where

| Location | Purpose |
| --- | --- |
| `configs/captioning_baseline.yaml` | Standard settings: fixed encoder, frozen; decoder only. |
| `configs/captioning_finetune.yaml` | Same, but the encoder is unfrozen and fine-tuned. |
| `src/captioning/cli.py` | Starting point: reads settings, runs training, test or diagnostics. |
| `src/captioning/dataset.py` | Loads CUB, splits by image, builds the vocabulary and DataLoaders. |
| `src/captioning/vocab.py` | Tokenizer and the word index, counted on training captions only. |
| `src/captioning/models.py` | Encoder (reuses `src/models/*`), LSTM decoder, combined model. |
| `src/captioning/trainer.py` | Epoch loop, teacher-forced loss, free-running generation, checkpoint selection. |
| `src/captioning/metrics.py` | BLEU, ROUGE-L, CIDEr and the collapse diagnostics. |

## Start training

From the repository root, with dependencies installed:

```bash
python -m src.captioning.cli train --config configs/captioning_baseline.yaml
```

The same command runs on Kaggle after cloning the repository; see
`notebooks/DL-ImageCaption.ipynb`.

## A new experiment is a new config

Copy a YAML file, change the settings, give it a new `run_name`, and run it.
Nothing in `src/` needs editing, and MLflow logs every config key as a run
parameter, so two runs can always be compared on the server.

## How the data is arranged

Each CUB row holds ten descriptions separated by newlines, written by ten
different annotators for that one photo. They are not alternatives to choose
between, and there is no single caption per species: two photos of the same bird
differ in pose, background and visible parts.

* The split is **by image**. Expanding to (image, caption) pairs first and then
  splitting would put the same photo in train and validation, which leaks.
* Training draws a **random one** of an image's ten captions each time the row
  is sampled. Over many epochs the model sees all ten.
* Validation and test take the **first** caption for the loss, and keep all ten
  as references for the metrics.

## Teacher forcing, and why validation reports two numbers

During training the decoder is handed the **true** previous word at every
position (`captions[:, :-1]` in, `captions[:, 1:]` as target). This is teacher
forcing. It is necessary because cross-entropy needs predictions aligned
position-by-position with targets, because feeding back the model's own early
mistakes would train every later position on contexts that never occur, because
the whole sequence can then run through the LSTM in one call, and because
`argmax` is not differentiable.

So validation measures two different things in one pass:

* **Loss** — teacher forced. The only number comparable to the training loss, so
  it shows overfitting. A good value does not mean good captions.
* **BLEU / ROUGE-L / CIDEr** — free-running generation from `<sos>`, which is
  what inference actually does.

The gap between them is exposure bias. It can be large: a run can show a
smoothly falling validation loss for sixty epochs while emitting one identical
caption for every image. Checkpoints are therefore selected on the generation
metric, never on the loss.

## Reading the metrics on this dataset

All three compare one generated caption against that image's ten references.

* **BLEU-n** — n-gram precision with a brevity penalty, counts clipped at the
  most occurrences in any single reference. BLEU-1 is roughly vocabulary,
  BLEU-4 roughly phrasing.
* **ROUGE-L** — longest common subsequence as an F-measure, so gaps are allowed
  and omissions are penalised too.
* **CIDEr** — TF-IDF weighted n-gram cosine similarity over n=1..4 and all ten
  references. Rare, image-specific phrases count; boilerplate earns almost
  nothing.

Captions are produced by greedy decoding: the most likely word at each step.

CUB references are heavily templated ("this bird has wings that are brown and
has a long bill"). A single constant caption therefore reaches BLEU-4 near 0.6
and ROUGE-L above 0.7 — higher than published COCO state of the art — while
describing nothing. **Treat a high BLEU-4 here as a warning, not a result.**
CIDEr resists this better but still scores about 0.38 for a constant string;
published CUB work sits around 0.5–0.7.

## The collapse diagnostics

Every standard metric scores one image at a time and then averages, so none of
them can see that the same sentence was produced for every image. These are
reported alongside, and are the only numbers that expose it:

* `distinct_captions` / `distinct_fraction` — how many different caption strings
  were produced.
* `top_caption_share` — the fraction of images given the single most common
  caption.
* `minimum_distinct_fraction` in the config — a checkpoint whose
  `distinct_fraction` falls below it is **not** saved, even when the selection
  metric is the best so far. Without this guard the metric rewards collapse: the
  most degenerate epochs score highest, because one template sentence matches
  templated references best. The final epoch is always saved separately as
  `<run_name>_last.pth` so a collapsed run still has weights to inspect.

To ask directly whether the model is looking at the image:

```bash
python -m src.captioning.cli diagnose --config configs/captioning_baseline.yaml --weights RUN_NAME_last.pth
```

This decodes one real batch, then the same batch replaced by random noise. If
the captions are identical and `feature_std_across_images` is near zero, the
decoder is ignoring the encoder entirely.

## Warm-starting the encoder

A from-scratch CNN learning 200-species discrimination from about 4,800 images,
with gradient arriving only through a captioning loss, does not get off the
ground. Worse, once the decoder has learned the caption prior it stops passing
useful gradient back, so the encoder never recovers. More epochs do not help.

Both configs are already pointed at run `6e6ca9d5dfd24a8399a690aa31c0dbdf`,
and the baseline freezes it:

```yaml
encoder_run_id: 6e6ca9d5dfd24a8399a690aa31c0dbdf
encoder_trainable: false
```

`encoder_trainable: false` stops gradient at the convolutional backbone and
holds its BatchNorm statistics still, so the features are identical in every
run. The `projection` and `norm` layers above it stay trainable, because they
have to learn to map classifier features into the decoder's space: roughly 3.4M
trainable parameters instead of 8.2M. `configs/captioning_finetune.yaml` is the
same file with `encoder_trainable: true`, for testing whether fine-tuning helps.

Before building the DataLoaders the CLI reads that run's own params from MLflow
and prints them, then:

* **refuses to start** if the run's `model` differs from `encoder` in the config.
  Nothing would load, and `strict=False` would report success anyway.
* **adopts the run's `image_size`**. The backbones end in global average
  pooling, so they accept any resolution without error — a mismatch would not
  raise, it would just feed the encoder images at a scale it never trained on.
  Set `encoder_align_image_size: false` to keep the config's own value.

The classification head is replaced by `nn.Identity`, so `fc.weight` and
`fc.bias` are reported as unexpected while every convolutional block loads
normally. Loading also raises if **no** parameter names match, and warns if
fewer than 80% do, so a near-miss architecture cannot quietly leave the encoder
random. `encoder_weights` takes a local `.pth` instead of a run id.

`encoder: resnet50` with `encoder_pretrained_imagenet: true` is the other
option, and `encoder_trainable: false` freezes the backbone for a first pass.

## Evaluate the official test split

```bash
python -m src.captioning.cli test --config configs/captioning_baseline.yaml --run-id TRAINING_RUN_ID
```

The selected weights are downloaded from that run's `weights/` folder into
`outputs/downloaded_weights/`. Settings that must match the trained model
(encoder, sizes, tokenizer, seed, split fraction) are taken from the
checkpoint's stored config and override the YAML, and the rebuilt vocabulary is
checked against the one saved in the checkpoint — a mismatch raises rather than
silently decoding with the wrong word index. Results go to a separate MLflow run
named `test_<source-id-prefix>` tagged with `source_run_id`, plus
`test_metrics.json` and `test_predictions.csv`.

Select your model on validation before running this.

## What MLflow records

DagsHub accepts an access token as the MLflow **username**, with no password,
so one secret is enough:

```bash
export DAGSHUB_TOKEN=<your DagsHub access token>
```

`configure_mlflow` copies it into `MLFLOW_TRACKING_USERNAME` (and
`MLFLOW_TRACKING_PASSWORD`, which DagsHub then ignores). If
`MLFLOW_TRACKING_USERNAME` is already set it is left alone, so this stays
compatible with however `src/cli.py` is being run. Get the token from DagsHub
under Settings -> Tokens; it must belong to an account with write access to the
DagsHub repository behind `mlflow_tracking_uri`.

* **Params** — every config key, plus device, vocabulary size, the validation
  `<unk>` rate and parameter counts.
* **Metrics per epoch** — `train_loss`, `learning_rate`, and every validation
  metric including the collapse diagnostics.
* **Artifacts** — selected weights under `weights/`, final-epoch weights under
  `weights_last/`, and the full epoch history under `history/`.
* **Tags** — `task`, `encoder`, `decoder`, `warm_started`, and `collapsed` when
  no checkpoint passed the diversity guard.
