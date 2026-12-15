"""Train an RGB or YCbCr (luma-preserving) U-Net using a Phase 1 encoder from MLflow."""

import argparse
import math
from pathlib import Path

import mlflow
import torch
from torch import nn
from torchvision.transforms.functional import rgb_to_grayscale
from tqdm.auto import tqdm
import yaml

from src.data.dataset import check_image_source, make_loaders, make_masked_validation_loader
from src.evaluation.colorization_metrics import MaskedErrorAccumulator
from src.evaluation.test_evaluation import TRACKING_URI, download_run_weights
from src.models.bird_cnn_delayed_pooling import BirdCNNDelayedPooling
from src.models.colorization_global_fusion_unet import (
    BirdGlobalFusionUNet, BirdGlobalFusionYCbCrUNet,
)
from src.models.colorization_resnext_unet import (
    ResNeXtColorizationUNet, ResNeXtGlobalFusionUNet,
    ResNeXtGlobalFusionYCbCrUNet, ResNeXtYCbCrUNet,
)
from src.models.colorization_unet import BirdColorizationUNet, BirdYCbCrUNet
from src.training.colorization.resnext_encoder import RESNEXT_MODEL, load_resnext_encoder
from src.training.colorization.monitor import (
    CHECKPOINT_METRICS, ProgressMonitor, build_lr_scheduler,
)

COLOR_SPACES = {"rgb": BirdColorizationUNet, "ycbcr": BirdYCbCrUNet}
MODEL_CLASSES = {
    ("unet", "rgb"): BirdColorizationUNet,
    ("unet", "ycbcr"): BirdYCbCrUNet,
    ("global_fusion", "rgb"): BirdGlobalFusionUNet,
    ("global_fusion", "ycbcr"): BirdGlobalFusionYCbCrUNet,
}
RESNEXT_MODEL_CLASSES = {
    ("unet", "rgb"): ResNeXtColorizationUNet,
    ("unet", "ycbcr"): ResNeXtYCbCrUNet,
    ("global_fusion", "rgb"): ResNeXtGlobalFusionUNet,
    ("global_fusion", "ycbcr"): ResNeXtGlobalFusionYCbCrUNet,
}
ARCHITECTURES = ("unet", "global_fusion")
SCRATCH_ENCODER = "bird_cnn_delayed_pooling"
ENCODERS = (SCRATCH_ENCODER, RESNEXT_MODEL)


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """One pass over the training set. With a GradScaler, the forward pass runs in float16."""
    model.train()
    total_loss = 0.0
    total_images = 0

    for batch in tqdm(loader, desc="Colorization training"):
        target_rgb = batch["image"].to(
            device, non_blocking=device.type == "cuda"
        )
        encoder_input = rgb_to_grayscale(target_rgb, num_output_channels=3)

        optimizer.zero_grad()
        if scaler is None:
            prediction = model(encoder_input)  # RGB in both modes; loss stays in RGB
            loss = criterion(prediction, target_rgb)
            loss.backward()
            optimizer.step()
        else:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                prediction = model(encoder_input)
            loss = criterion(prediction.float(), target_rgb)  # loss in float32
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        batch_size = target_rgb.size(0)
        total_loss += loss.item() * batch_size
        total_images += batch_size

    return total_loss / total_images


def predict_rgb(model, target_rgb):
    """Run the model on the gray version of `target_rgb`; returns (prediction, target) in RGB."""
    grayscale = rgb_to_grayscale(target_rgb, num_output_channels=3)
    return model(grayscale), target_rgb


def validate(model, loader, device):
    """Full-image validation MAE, MSE and PSNR (every pixel counts equally)."""
    model.eval()
    total_mae = 0.0
    total_images = 0
    total_squared_error = 0.0
    total_values = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Colorization validation"):
            target_rgb = batch["image"].to(
                device, non_blocking=device.type == "cuda"
            )
            predicted_rgb, target_rgb = predict_rgb(model, target_rgb)
            mae = torch.mean(torch.abs(predicted_rgb - target_rgb))

            batch_size = target_rgb.size(0)
            total_mae += mae.item() * batch_size
            total_images += batch_size
            total_squared_error += torch.sum(
                (predicted_rgb - target_rgb) ** 2
            ).item()
            total_values += target_rgb.numel()

    validation_mae = total_mae / total_images
    validation_mse = total_squared_error / total_values

    if validation_mse == 0:
        validation_psnr = float("inf")
    else:
        validation_psnr = 10 * math.log10(1.0 / validation_mse)

    return validation_mae, validation_mse, validation_psnr


def validate_regions(model, loader, device):
    """Validation error split into full, bird and background pixels.

    The loader must supply a soft bird `mask` per image (make_masked_validation_loader).
    Returns {"full"|"bird"|"background": {"mae", "mse", "psnr"}}.
    """
    model.eval()
    accumulator = MaskedErrorAccumulator()

    with torch.no_grad():
        for batch in tqdm(loader, desc="Colorization validation"):
            if "mask" not in batch:
                raise ValueError(
                    "Bird-pixel validation needs masks; use make_masked_validation_loader."
                )
            target_rgb = batch["image"].to(device, non_blocking=device.type == "cuda")
            alpha = batch["mask"].to(device, non_blocking=device.type == "cuda")
            predicted_rgb, target_rgb = predict_rgb(model, target_rgb)
            accumulator.update(predicted_rgb, target_rgb, alpha)

    return accumulator.results()


def save_colorization_weights(model, checkpoint_path):
    """Save the decoder and any encoder blocks fine-tuned for colorization."""
    colorization_weights = {}
    if hasattr(model, "trainable_encoder_prefixes"):  # ResNeXt stages span several modules
        trainable_encoder_prefixes = model.trainable_encoder_prefixes()
    else:
        trainable_encoder_prefixes = [
            f"encoder.{block_name}."
            for block_name in model.trainable_encoder_blocks
        ]

    for name, weights in model.state_dict().items():
        is_decoder_weight = not name.startswith("encoder.")
        is_trainable_encoder_weight = any(
            name.startswith(prefix) for prefix in trainable_encoder_prefixes
        )
        if is_decoder_weight or is_trainable_encoder_weight:
            colorization_weights[name] = weights

    torch.save(colorization_weights, checkpoint_path)


def main():
    parser = argparse.ArgumentParser(description="Train the bird colorization U-Net")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--artifact-path")
    args = parser.parse_args()

    with open(args.config) as file:
        config = yaml.safe_load(file)
    color_space = config.get("color_space", "rgb")
    if color_space not in COLOR_SPACES:
        raise ValueError("color_space must be 'rgb' or 'ycbcr'.")
    architecture = config.get("architecture", "unet")
    if architecture not in ARCHITECTURES:
        raise ValueError("architecture must be 'unet' or 'global_fusion'.")

    loss_name = str(config.get("loss_function", "MAE")).upper()
    if loss_name not in ("MAE", "MSE"):
        raise ValueError("loss_function must be MAE or MSE.")
    check_image_source(config)  # fail before downloading weights or data
    checkpoint_metric = config.get("checkpoint_metric", "loss")
    if checkpoint_metric not in CHECKPOINT_METRICS:
        raise ValueError("checkpoint_metric must be 'loss' or 'psnr'.")
    validation_region = config.get("validation_region", "full")
    if validation_region not in ("full", "bird"):
        raise ValueError("validation_region must be 'full' or 'bird'.")
    encoder_name = config.get("encoder", SCRATCH_ENCODER)
    if encoder_name not in ENCODERS:
        raise ValueError(f"encoder must be one of {ENCODERS}.")
    mixed_precision = bool(config.get("mixed_precision", False))

    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if encoder_name == RESNEXT_MODEL:
        # Pretrained ResNeXt-101 fine-tuned on CUB; the decoder matches its stage widths.
        encoder, source_artifact = load_resnext_encoder(config, args.run_id, args.artifact_path)
        model_class = RESNEXT_MODEL_CLASSES[(architecture, color_space)]
    else:
        source_config, weights_path, _, source_artifact = download_run_weights(
            config,
            args.run_id,
            args.artifact_path,
        )
        if source_config["model"] != SCRATCH_ENCODER:
            raise ValueError(
                "This run is not a delayed-pooling CNN. For a ResNeXt run set "
                "'encoder: resnext101' in the config."
            )

        encoder = BirdCNNDelayedPooling(
            num_classes=source_config["num_classes"],
            dropout=source_config.get("dropout", 0.0),
            dropout2d=source_config.get("dropout2d", 0.0),
        )
        encoder.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True)
        )
        model_class = MODEL_CLASSES[(architecture, color_space)]

    model = model_class(
        encoder=encoder,
        trainable_encoder_blocks=config.get("trainable_encoder_blocks", []),
        adapt_trainable_batch_norm=config.get(
            "adapt_trainable_batch_norm",
            False,
        ),
    ).to(device)
    print(
        "Trainable encoder blocks: "
        f"{model.trainable_encoder_blocks or 'none'}"
    )
    print(
        "Adapt BatchNorm in trainable blocks: "
        f"{model.adapt_trainable_batch_norm}"
    )

    train_loader, validation_loader, _ = make_loaders(config)
    if validation_region == "bird":
        # Same validation images, plus an aligned bird mask for each.
        validation_loader = make_masked_validation_loader(config)
    criterion = nn.MSELoss() if loss_name == "MSE" else nn.L1Loss()

    decoder_parameters = []
    encoder_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("encoder."):
            encoder_parameters.append(parameter)
        else:
            decoder_parameters.append(parameter)

    decoder_learning_rate = config["decoder_learning_rate"]
    encoder_learning_rate = config["encoder_learning_rate"]
    if decoder_learning_rate <= 0 or encoder_learning_rate <= 0:
        raise ValueError("Encoder and decoder learning rates must be positive.")

    parameter_groups = [
        {
            "params": decoder_parameters,
            "lr": decoder_learning_rate,
        }
    ]
    if encoder_parameters:
        parameter_groups.append({
            "params": encoder_parameters,
            "lr": encoder_learning_rate,
        })

    optimizer = torch.optim.Adam(
        parameter_groups,
        weight_decay=config.get("weight_decay", 0.0),
    )

    checkpoint_path = Path(config["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_mae = float("inf")
    best_validation_psnr = 0.0
    best_validation_loss = float("inf")
    best_validation_mse = float("inf")
    checkpoint_scores = {}
    early_stopping_patience = config["early_stopping_patience"]
    early_stopping_min_delta = config["early_stopping_min_delta"]
    # With checkpoint_metric: psnr the min_delta is in dB; with loss it is in loss units.
    monitor = ProgressMonitor(
        checkpoint_metric, early_stopping_min_delta, early_stopping_patience
    )
    scheduler = build_lr_scheduler(optimizer, config, early_stopping_min_delta)
    scaler = None
    if mixed_precision:
        if device.type != "cuda":
            raise ValueError("mixed_precision needs a CUDA GPU.")
        scaler = torch.amp.GradScaler("cuda")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("bird-colorization")

    with mlflow.start_run(run_name=config["run_name"]):
        mlflow.log_params({
            "encoder": encoder_name,
            "encoder_run_id": args.run_id,
            "mixed_precision": mixed_precision,
            "encoder_artifact": source_artifact,
            "trainable_encoder_blocks": ",".join(
                model.trainable_encoder_blocks
            ) or "none",
            "adapt_trainable_batch_norm": model.adapt_trainable_batch_norm,
            "image_size": config["image_size"],
            "batch_size": config["batch_size"],
            "epochs": config["epochs"],
            "decoder_learning_rate": decoder_learning_rate,
            "encoder_learning_rate": encoder_learning_rate,
            "weight_decay": config.get("weight_decay", 0.0),
            "loss": loss_name.lower(),
            "color_space": color_space,
            "architecture": architecture,
            "use_bounding_boxes": config.get("use_bounding_boxes", False),
            "use_segmentation": config.get("use_segmentation", False),
            "segmentation_dir": config.get("segmentation_dir", "not_used"),
            "segmentation_fill": str(config.get("segmentation_fill", "not_used")),
            "seed": config["seed"],
            "validation_region": validation_region,
            "checkpoint_metric": checkpoint_metric,
            "early_stopping_metric": (
                "validation_psnr" if checkpoint_metric == "psnr"
                else f"validation_{loss_name.lower()}"
            ),
            "lr_scheduler": config.get("lr_scheduler", "none"),
            "lr_scheduler_factor": config.get("lr_scheduler_factor", "not_used"),
            "lr_scheduler_patience": config.get("lr_scheduler_patience", "not_used"),
            "early_stopping_patience": early_stopping_patience,
            "early_stopping_min_delta": early_stopping_min_delta,
        })

        for epoch in range(config["epochs"]):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, scaler
            )
            region_metrics = {}
            if validation_region == "bird":
                regions = validate_regions(model, validation_loader, device)
                selected = regions["bird"]
                validation_mae, validation_mse, validation_psnr = (
                    selected["mae"], selected["mse"], selected["psnr"])
                region_metrics = {
                    "validation_full_psnr": regions["full"]["psnr"],
                    "validation_bird_psnr": regions["bird"]["psnr"],
                    "validation_background_psnr": regions["background"]["psnr"],
                }
            else:
                validation_mae, validation_mse, validation_psnr = validate(
                    model, validation_loader, device
                )

            # Checkpointing, early stopping and the LR scheduler all follow the same
            # score (checkpoint_metric) in the chosen validation region.
            validation_loss = validation_mse if loss_name == "MSE" else validation_mae

            print(
                f"Epoch {epoch + 1}/{config['epochs']} | "
                f"Train RGB {loss_name}: {train_loss:.4f} | "
                f"Validation {validation_region} RGB MAE: {validation_mae:.4f} | "
                f"Validation {validation_region} RGB MSE: {validation_mse:.6f} | "
                f"Validation {validation_region} PSNR: {validation_psnr:.2f} dB"
                + (f" (full image {region_metrics['validation_full_psnr']:.2f} dB)"
                   if region_metrics else "")
            )
            mlflow.log_metrics(
                {
                    f"train_{loss_name.lower()}": train_loss,
                    "validation_mae": validation_mae,
                    "validation_mse": validation_mse,
                    "validation_psnr": validation_psnr,
                    "decoder_lr": optimizer.param_groups[0]["lr"],
                    **({"encoder_lr": optimizer.param_groups[1]["lr"]}
                       if len(optimizer.param_groups) > 1 else {}),
                    **region_metrics,
                },
                step=epoch + 1,
            )

            decision = monitor.update(epoch + 1, validation_loss, validation_psnr)
            if decision["save"]:
                best_validation_loss = validation_loss
                checkpoint_scores = {
                    "checkpoint_validation_mae": validation_mae,
                    "checkpoint_validation_mse": validation_mse,
                    "checkpoint_validation_psnr": validation_psnr,
                }
                save_colorization_weights(model, checkpoint_path)
                print(f"Best colorization checkpoint saved: {checkpoint_path}")

            best_validation_mae = min(best_validation_mae, validation_mae)
            best_validation_mse = min(best_validation_mse, validation_mse)
            best_validation_psnr = max(best_validation_psnr, validation_psnr)

            if scheduler is not None:
                learning_rates_before = [g["lr"] for g in optimizer.param_groups]
                scheduler.step(decision["score"])
                learning_rates_after = [g["lr"] for g in optimizer.param_groups]
                if learning_rates_after != learning_rates_before:
                    print(
                        "Learning rates halved: "
                        + ", ".join(f"{lr:.2e}" for lr in learning_rates_after)
                    )

            if not decision["improved"]:
                print(
                    "Epochs without sufficient improvement: "
                    f"{monitor.epochs_without_improvement}/{early_stopping_patience}"
                )
                if decision["stop"]:
                    print("Early stopping triggered.")
                    break

        mlflow.log_metric("best_validation_loss", best_validation_loss)
        mlflow.log_metric("best_validation_mse", best_validation_mse)
        mlflow.log_metric("best_validation_mae", best_validation_mae)
        mlflow.log_metric("best_validation_psnr", best_validation_psnr)
        # Scores of the epoch whose weights were actually saved.
        mlflow.log_metric("best_epoch", monitor.best_epoch)
        mlflow.log_metrics(checkpoint_scores)
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")


if __name__ == "__main__":
    main()
