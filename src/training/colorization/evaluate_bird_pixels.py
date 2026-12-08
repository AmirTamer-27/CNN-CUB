"""Score a trained colorization run on bird pixels only, next to a gray-input baseline.

Full-image PSNR is inflated by easy background (especially for segmentation runs, where
the background is flat gray in both input and target). This reports PSNR on the bird,
on the background, and on the full image, so two runs can be compared fairly.
"""
import argparse

import mlflow
from mlflow.tracking import MlflowClient
import torch
import yaml

from src.data.dataset import make_masked_validation_loader
from src.evaluation.colorization_metrics import (
    check_encoder_match, checkpoint_epoch_psnr, evaluate_bird_pixels,
)
from src.evaluation.test_evaluation import TRACKING_URI
from src.training.colorization.analyzeValidation import build_model, restore_image_source


def run_settings(config, params):
    """Use the settings the colorization run trained with, not whatever the YAML says now."""
    if params.get("color_space", "rgb") not in ("rgb", "ycbcr"):
        raise ValueError("Bird-pixel evaluation supports rgb and ycbcr runs only.")
    settings = dict(config)
    settings["image_size"] = int(params["image_size"])
    settings["seed"] = int(params["seed"])
    return restore_image_source(settings, params)


def print_table(results):
    print(f"\nValidation images: {results['images']}")
    print(f"{'':16s}{'full PSNR':>12s}{'bird PSNR':>12s}{'background PSNR':>18s}")
    for name in ("model", "gray_baseline"):
        row = results[name]
        print(f"{name:16s}{row['full']['psnr']:12.2f}{row['bird']['psnr']:12.2f}"
              f"{row['background']['psnr']:18.2f}")
    gain = results["model"]["bird"]["psnr"] - results["gray_baseline"]["bird"]["psnr"]
    print(f"\nBird-pixel gain over gray input: {gain:+.2f} dB")


def sanity_check(client, run_id, params, results):
    """The full-image PSNR should reproduce what training logged for the saved epoch."""
    loss = params.get("loss", "mae")
    try:
        found = checkpoint_epoch_psnr(
            loss,
            [(m.step, m.value) for m in client.get_metric_history(run_id, f"validation_{loss}")],
            [(m.step, m.value) for m in client.get_metric_history(run_id, "validation_psnr")],
            params.get("checkpoint_metric", "loss"),
        )
    except Exception as error:  # metric names can differ in old runs; never block the report
        print(f"Sanity check skipped: {error}")
        return None
    if found is None:
        print("Sanity check skipped: no matching logged metrics.")
        return None
    step, logged = found
    # Runs trained with validation_region: bird logged bird-pixel PSNR as validation_psnr.
    region = params.get("validation_region", "full")
    measured = results["model"][region]["psnr"]
    status = "OK" if abs(measured - logged) < 0.05 else "MISMATCH - check weights/split/image mode"
    print(f"Sanity check: {region} PSNR {measured:.2f} dB vs {logged:.2f} dB logged at "
          f"epoch {step} -> {status}")
    return logged


def cross_check(model, settings, masked_loader, device, batches=3):
    """Pinpoint why a reproduced PSNR differs from the logged one.

    Scores the same weights with the exact training validate() on (a) the training
    pipeline's validation loader and (b) this tool's masked loader, and compares their
    first batches pixel for pixel.
    """
    import datasets
    import PIL
    from src.data.dataset import make_loaders
    from src.training.colorization.train import validate

    print(f"\nVersions: torch {torch.__version__} | datasets {datasets.__version__} | "
          f"Pillow {PIL.__version__}")
    print(f"validation_fraction {settings['validation_fraction']} | seed {settings['seed']} "
          f"| batch_size {settings['batch_size']}")
    _, training_loader, _ = make_loaders(settings)
    psnr_training = validate(model, training_loader, device)[2]
    psnr_masked = validate(model, masked_loader, device)[2]
    print(f"Training validate() on training loader: {psnr_training:.4f} dB")
    print(f"Training validate() on masked loader:   {psnr_masked:.4f} dB")
    identical = True
    for index, (a, b) in enumerate(zip(training_loader, masked_loader)):
        if index == batches:
            break
        same = torch.equal(a["image"], b["image"])
        identical &= same
        print(f"Batch {index}: images identical = {same}"
              + ("" if same else f" (max abs diff {(a['image'] - b['image']).abs().max():.4f})"))
    if not identical:
        print("-> The two data pipelines produce different validation images.")
    elif abs(psnr_training - psnr_masked) < 1e-6:
        print("-> Same images, same PSNR: the weights or environment differ from training time, "
              "not the data pipeline.")


def log_results(run, args, results, logged_psnr):
    mlflow.set_tracking_uri(TRACKING_URI)
    with mlflow.start_run(experiment_id=run.info.experiment_id,
                          run_name=f"bird_pixel_eval_{args.colorization_run_id[:8]}"):
        mlflow.set_tags({"evaluation": "bird_pixels",
                         "source_run_id": args.colorization_run_id})
        mlflow.log_params({"colorization_run_id": args.colorization_run_id,
                           "encoder_run_id": args.encoder_run_id,
                           "validation_images": results["images"]})
        metrics = {}
        for name in ("model", "gray_baseline"):
            for region, values in results[name].items():
                for key, value in values.items():
                    metrics[f"{name}_{region}_{key}"] = value
        metrics["bird_gain_over_gray_psnr"] = (
            results["model"]["bird"]["psnr"] - results["gray_baseline"]["bird"]["psnr"])
        if logged_psnr is not None:
            metrics["logged_checkpoint_psnr"] = logged_psnr
        mlflow.log_metrics(metrics)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a colorization run on bird pixels")
    parser.add_argument("--config", required=True)
    parser.add_argument("--colorization-run-id", required=True,
                        help="MLflow run with the decoder and unfrozen encoder blocks")
    parser.add_argument("--encoder-run-id", required=True,
                        help="MLflow classification run with the original encoder weights")
    parser.add_argument("--no-log", action="store_true", help="Print only; skip MLflow")
    parser.add_argument("--cross-check", action="store_true",
                        help="Diagnose a PSNR mismatch: compare with the training pipeline")
    args = parser.parse_args()

    with open(args.config) as file:
        config = yaml.safe_load(file)

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    run = client.get_run(args.colorization_run_id)
    check_encoder_match(run.data.params, args.encoder_run_id)
    settings = run_settings(config, run.data.params)
    print(f"Colorization run: {run.info.run_name} | image_size {settings['image_size']} | "
          f"bounding boxes: {settings['use_bounding_boxes']} | "
          f"segmentation: {settings['use_segmentation']}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    model = build_model(settings, args.colorization_run_id, device)
    loader = make_masked_validation_loader(settings)
    results = evaluate_bird_pixels(model, loader, device)
    print_table(results)
    logged_psnr = sanity_check(client, args.colorization_run_id, run.data.params, results)
    if args.cross_check:
        cross_check(model, settings, loader, device)
    if not args.no_log:
        log_results(run, args, results, logged_psnr)


if __name__ == "__main__":
    main()
