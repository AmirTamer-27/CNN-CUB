# From Pixels to Language

CSE 485 / CSE 488 Deep Learning final project. One dataset, CUB-200-2011 (200 bird
species), and three tasks:

| Task | Selected model | Test result (5,794 images) |
| --- | --- | --- |
| Classification, from scratch | CNN with delayed pooling, bounding-box input | 61.81% accuracy |
| Classification, fine-tuned | ResNeXt-101, bounding-box input, label smoothing | 77.49% accuracy (68.52% on full images) |
| Colorization | U-Net with global fusion on the from-scratch encoder, YCbCr | 23.10 dB PSNR |
| Captioning | Transformer decoder on the from-scratch encoder | 0.680 CIDEr |

- Trained models: [Google Drive](https://drive.google.com/drive/folders/1v1cPXku5i6mxCxkgokoTXE2O1G8TFFZI?usp=share_link)
- Experiment tracking: [MLflow on DagsHub](https://dagshub.com/AmirTamer-27/CNN-CUD.mlflow)
- Exploratory data analysis: [basemw0/EDA](https://github.com/basemw0/EDA)

## Setup

Tested with Python 3.13. Run every command from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The images and captions download from Hugging Face on first use
(`Multimodal-Fatima/CUB_train` and `CUB_test`). The bounding-box files are already in
`src/data/CUB_200_2011/`. Training needs a GPU for reasonable run times.

Training runs are logged to the team's DagsHub MLflow server. Set your credentials first:

```bash
export MLFLOW_TRACKING_USERNAME=your_username
export MLFLOW_TRACKING_PASSWORD=your_token
```

Every training set is split 80/20 into training and validation, stratified by species with
seed 42. The official test set is only used by the evaluation commands.

## Inference

A web UI (drop in a photo, pick a task, press Run), then open http://127.0.0.1:7860:

```bash
python -m src.inference.app
```

Or from the command line:

```bash
python -m src.inference.classify --run-id 6e6ca9d5dfd24a8399a690aa31c0dbdf --image bird.jpg
python -m src.inference.colorize --run-id 6c24ee822de240968acd7218559f0190 --image bird.jpg --output colored.png
python -m src.inference.caption --run-id ddcf3e1f0c19415e8598e369edf73932 --image bird.jpg
```

Weights are downloaded from the MLflow run into `model_weights/<run_id>/` the first time.
The pipelines only resize, pad and scale the photo. They do not crop to the bird, so photos
where the bird is small give weaker results than the test scores above.

## Training and evaluation

### 1. Classification from scratch

This model is also the encoder for colorization and captioning.

```bash
python -m src.cli train --config configs/classification_scratch_segmentation.yaml
python -m src.cli test --config configs/classification_scratch_segmentation.yaml --run-id 6e6ca9d5dfd24a8399a690aa31c0dbdf
```

The selected model (run `6e6ca9d5...`) used that config with four changes: `use_bounding_boxes: true`,
`use_segmentation: false`, and no `early_stopping_*` or `save_best_weights` lines.

Hyperparameter search (two GPUs by default; add `--dry-run` to preview):

```bash
python -m src.cli random-search --config configs/classification_scratch_segmentation.yaml
python -m src.cli grid-search --config configs/classification_scratch_segmentation.yaml
```

### 2. Fine-tuned classification (ResNeXt-101)

```bash
python -m src.cli train --config configs/resnext101_bbox_smoothed.yaml
python -m src.cli evaluate-test --config configs/resnext101_bbox_smoothed.yaml --weights PATH_TO_WEIGHTS.pth
```

### 3. Colorization

Training takes the run id of the classifier whose weights become the encoder:

```bash
python -m src.training.colorization.train --config configs/colorization_global_fusion_plateau_psnr.yaml --run-id 6e6ca9d5dfd24a8399a690aa31c0dbdf
python -m src.training.colorization.analyzeValidation --config configs/colorization_global_fusion_plateau_psnr.yaml --run-id 6c24ee822de240968acd7218559f0190 --split test
```

The second command prints MAE, MSE and PSNR and saves sample images under
`outputs/test_analysis/`. Use `--split validation` for the validation set.

### 4. Captioning

```bash
python -m src.captioning.cli train --config configs/captioning_transformer.yaml
python -m src.captioning.cli test --config configs/captioning_transformer.yaml --run-id ddcf3e1f0c19415e8598e369edf73932
```

The selected model (run `ddcf3e1f...`) used that config with three changes: `encoder_spatial_size: 7`,
`lr_scheduler: cosine`, and an added `region_dropout: 0.2`.

Decoding is greedy by default. Beam search with an image-contrastive score (beam 5, λ 0.35,
chosen on validation) raises test CIDEr from 0.680 to 0.709 with the same weights; plain
beam search scores higher still but collapses to 69 distinct captions. Read the captions
section before quoting the gain: much of it is a switch to another common template.
Details, tables and commands: [`CAPTIONING_DECODING.md`](CAPTIONING_DECODING.md).

```bash
python -m src.captioning.decode_eval --weights PATH.pth --split validation \
    --beam-sizes 1 3 5 --length-penalties 0 --contrast-weights 0 0.35 --noise-check
```

## Grad-CAM

Saves the highest-loss and random validation predictions of a from-scratch classifier with
Grad-CAM overlays in `outputs/validation_analysis/`:

```bash
python -m src.cli analyze-validation --config configs/classification_scratch_segmentation.yaml --run-id 6e6ca9d5dfd24a8399a690aa31c0dbdf
```

## Project layout

| Path | Contents |
| --- | --- |
| `configs/` | One YAML file per experiment |
| `src/data/` | Loading, splits, bounding boxes, transforms |
| `src/models/` | CNN classifiers, ResNeXt, colorization U-Net |
| `src/training/` | Classification, fine-tuning, search and colorization training |
| `src/captioning/` | Vocabulary, decoders, metrics and the captioning CLI |
| `src/evaluation/` | Classification and colorization metrics, Grad-CAM analysis |
| `src/inference/` | The three inference pipelines and the web UI |
| `src/cli.py` | Command line for classification |
| `notebooks/` | Experiments only |
| `tests/` | Unit tests: `python -m unittest tests/test_*.py` |
