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
    if params.get("color_space", "rgb") != "rgb":
        raise ValueError("Bird-pixel evaluation supports RGB colorization runs only.")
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
        )
    except Exception as error:  # metric names can differ in old runs; never block the report
        print(f"Sanity check skipped: {error}")
        return None
    if found is None:
        print("Sanity check skipped: no matching logged metrics.")
        return None
    step, logged = found
    measured = results["model"]["full"]["psnr"]
    status = "OK" if abs(measured - logged) < 0.05 else "MISMATCH - check weights/split/image mode"
    print(f"Sanity check: full PSNR {measured:.2f} dB vs {logged:.2f} dB logged at "
          f"epoch {step} -> {status}")
    return logged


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
    if not args.no_log:
        log_results(run, args, results, logged_psnr)


if __name__ == "__main__":
    main()
