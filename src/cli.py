"""Start training from the project root with:
python -m src.cli train --config PATH

Evaluate a saved ResNeXt checkpoint on the test set:
python -m src.cli evaluate-test --config PATH --weights PATH

Analyze validation (local weights file, or weights from an MLflow run):
python -m src.cli analyze-validation --config PATH --weights PATH
python -m src.cli analyze-validation --config PATH --run-id RUN_ID [--artifact-path weights/FILE.pth]
"""

import argparse
import math

import torch
from torch import nn
import yaml
import mlflow

# Existing project imports
from src.data.dataset import check_image_source, make_loaders
from src.models.bird_cnn import BirdCNN
from src.models.bird_cnn_delayed_pooling import BirdCNNDelayedPooling
from src.models.bird_cnn_multidepth import BirdCNNMultiDepth
from src.models.bird_cnn_residual import BirdResidualCNN
from src.models.bird_resnet18 import BirdResNet18
from src.training.trainer import fit

# ResNeXt imports
from src.data.transfer_dataset import make_transfer_loaders, make_test_loader as make_transfer_test_loader
from src.models.transfer import create_resnext_classifier
from src.training.transfer_trainer import fit_transfer
from src.training.trainer import validate


def main():
    parser = argparse.ArgumentParser(description="Train a bird classifier")
    commands = parser.add_subparsers(dest="command", required=True)

    train_command = commands.add_parser("train")
    train_command.add_argument("--config", required=True)

    transfer_command = commands.add_parser(
        "evaluate-test",
        help="Evaluate a saved ResNeXt checkpoint on the official test set",
    )
    transfer_command.add_argument("--config", required=True)
    transfer_command.add_argument("--weights", required=True)

    analysis_command = commands.add_parser(
        "analyze-validation",
        help="Inspect a saved model on the validation split",
    )
    analysis_command.add_argument("--config", required=True)
    analysis_command.add_argument("--weights", help="Local .pth state dict")
    analysis_command.add_argument("--run-id", help="MLflow training run containing weights")
    analysis_command.add_argument("--artifact-path", help="Optional exact weights/filename.pth (with --run-id)")

    test_command = commands.add_parser("test", help="Evaluate official test images using MLflow weights")
    test_command.add_argument("--config", required=True)
    test_command.add_argument("--run-id", required=True, help="MLflow training run containing weights")
    test_command.add_argument("--artifact-path", help="Optional exact weights/filename.pth")

    grid_command = commands.add_parser("grid-search", help="Run independent trials on separate GPUs")
    grid_command.add_argument("--config", required=True)
    grid_command.add_argument("--epochs", type=int, default=120)
    grid_command.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    grid_command.add_argument("--learning-rates", nargs="+", type=float, default=[0.0005, 0.001])
    grid_command.add_argument("--dropout2d-values", nargs="+", type=float, default=[0.05, 0.10])
    grid_command.add_argument("--dry-run", action="store_true", help="Preview without training")

    random_command = commands.add_parser("random-search", help="Sample trial settings from ranges")
    random_command.add_argument("--config", required=True)
    random_command.add_argument("--epochs", type=int, default=120)
    random_command.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    random_command.add_argument("--trials", type=int, default=4)
    random_command.add_argument("--lr-range", nargs=2, type=float, default=[0.0005, 0.001], metavar=("MIN", "MAX"))
    random_command.add_argument("--dropout2d-range", nargs=2, type=float, default=[0.05, 0.10], metavar=("MIN", "MAX"))
    random_command.add_argument("--search-seed", type=int, default=42)
    random_command.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    with open(args.config) as file:
        config = yaml.safe_load(file)

    if args.command == "grid-search":
        from src.training.grid_search import run_grid_search
        run_grid_search(config, args.gpus, args.epochs, args.learning_rates,
                        args.dropout2d_values, dry_run=args.dry_run)
        return

    if args.command == "random-search":
        from src.training.random_search import run_random_search
        run_random_search(config, args.gpus, args.epochs, args.trials,
                          args.lr_range, args.dropout2d_range, args.search_seed,
                          dry_run=args.dry_run)
        return

    analysis_weights = None
    if args.command == "analyze-validation":
        if bool(args.weights) == bool(args.run_id):
            parser.error("analyze-validation needs exactly one of --weights or --run-id")
        if args.artifact_path and not args.run_id:
            parser.error("--artifact-path can only be used with --run-id")
        analysis_weights = args.weights
        if args.run_id:
            # Restores the run's model, image size and bird-input settings onto the
            # base config, then downloads its weights from MLflow.
            from src.evaluation.test_evaluation import download_run_weights
            config, analysis_weights, _, _ = download_run_weights(
                config, args.run_id, args.artifact_path,
            )

    if args.command == "test":
        from src.evaluation.test_evaluation import download_run_weights
        config, test_weights, source_experiment, source_artifact = download_run_weights(
            config, args.run_id, args.artifact_path,
        )

        if config["model"] == "resnext101":
            parser.error("use evaluate-test --config PATH --weights PATH for ResNeXt models")

    # 1. Validate the selected model.
    supported_models = (
        "bird_cnn",
        "bird_cnn_delayed_pooling",
        "bird_cnn_multidepth",
        "bird_cnn_residual",
        "bird_resnet18",
        "resnext101",
    )

    if config["model"] not in supported_models:
        raise ValueError(
            f"Unsupported model. Choose one of: {supported_models}"
        )

    check_image_source(config)  # bounding boxes and segmentation are mutually exclusive

    dropout2d = config.get("dropout2d", 0.0)
    if not math.isfinite(dropout2d) or not 0 <= dropout2d <= 1:
        raise ValueError("dropout2d must be between 0 and 1.")
    if dropout2d > 0 and config["model"] != "bird_cnn_delayed_pooling":
        raise ValueError("dropout2d is supported only for bird_cnn_delayed_pooling.")

    # Validate optimizer and scheduler only when training scratch models.
    if args.command == "train" and config["model"] != "resnext101":
        if config["optimizer"] not in ("adam", "adamw", "sgd"):
            raise ValueError("Choose optimizer: adam, adamw, or sgd.")

        if config.get("lr_scheduler", "none") not in (
            "none", "step", "plateau", "cosine"
        ):
            raise ValueError(
                "Choose lr_scheduler: none, step, plateau, or cosine."
            )
        if config.get("lr_scheduler") == "cosine":
            t_max = config.get("lr_cosine_t_max", config["epochs"])
            if not isinstance(t_max, int) or t_max < max(1, config["epochs"]):
                raise ValueError("lr_cosine_t_max must be an integer >= epochs to avoid an LR upswing.")
            min_lr = config.get("lr_cosine_min_lr", 0.000001)
            if not math.isfinite(min_lr) or not 0 <= min_lr <= config["learning_rate"]:
                raise ValueError("lr_cosine_min_lr must be between 0 and learning_rate.")

        if config.get("loss", "cross_entropy") not in ("cross_entropy", "combined"):
            raise ValueError("Choose loss: cross_entropy or combined.")
        cosine_weight = config.get("cosine_weight", 1.0)
        if not math.isfinite(cosine_weight) or cosine_weight < 0:
            raise ValueError("cosine_weight must be finite and nonnegative.")

        patience = config.get("early_stopping_patience")
        if patience is not None and (
            isinstance(patience, bool) or not isinstance(patience, int) or patience < 1
        ):
            raise ValueError("early_stopping_patience must be an integer >= 1.")
        min_delta = config.get("early_stopping_min_delta", 0.0)
        if isinstance(min_delta, bool) or not isinstance(min_delta, (int, float)) \
                or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("early_stopping_min_delta must be a finite number >= 0.")
        if not isinstance(config.get("save_best_weights", False), bool):
            raise ValueError("save_best_weights must be true or false.")

    # 2. Set the PyTorch seed and select the device.
    torch.manual_seed(config["seed"])

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # 3. Create the selected model.
    if config["model"] == "resnext101":
        model = create_resnext_classifier(
            num_classes=config["num_classes"],
            dropout=config["dropout"],
        ).to(device)

    else:
        model_classes = {
            "bird_cnn": BirdCNN,
            "bird_cnn_delayed_pooling": BirdCNNDelayedPooling,
            "bird_cnn_multidepth": BirdCNNMultiDepth,
            "bird_cnn_residual": BirdResidualCNN,
            "bird_resnet18": BirdResNet18,
        }

        model_class = model_classes[config["model"]]

        model_options = {}
        if config["model"] == "bird_cnn_delayed_pooling":
            model_options["dropout2d"] = dropout2d
        model = model_class(
            num_classes=config["num_classes"],
            dropout=config.get("dropout", 0.0),
            **model_options,
        ).to(device)

    if args.command == "test":
        from src.data.dataset import make_test_loader
        from src.evaluation.test_evaluation import evaluate_test, log_test_results

        # Load onto CPU first; this also works with GPU-saved weights on a Mac.
        model.load_state_dict(torch.load(test_weights, map_location="cpu", weights_only=True))
        test_loader, class_names = make_test_loader(config)
        if len(class_names) != config["num_classes"]:
            raise ValueError("Test classes must match num_classes.")
        print(f"Model: {config['model']} | Device: {device}")
        metrics, report, count = evaluate_test(model, test_loader, class_names, device)
        log_test_results(metrics, report, count, config, args.run_id,
                         source_experiment, source_artifact)
        return

    # 4. Prepare the appropriate data loaders.
    if config["model"] == "resnext101":
        train_loader, validation_loader, class_names = (
            make_transfer_loaders(config)
        )
    else:
        train_loader, validation_loader, class_names = make_loaders(config)

    if len(class_names) != config["num_classes"]:
        raise ValueError(
            "num_classes must match the number of dataset classes."
        )

    print(f"Model: {config['model']}")
    print(f"Device: {device}")

    # 5. Handle standalone test set evaluation.
    if args.command == "evaluate-test":
        if config["model"] != "resnext101":
            raise NotImplementedError("evaluate-test currently supports ResNeXt checkpoints.")

        print("\nEvaluating saved checkpoint on the official test set...")
        test_loader = make_transfer_test_loader(config)
        criterion = nn.CrossEntropyLoss()

        checkpoint_state = torch.load(args.weights, map_location=device)
        if isinstance(checkpoint_state, dict) and "model_state_dict" in checkpoint_state:
            model.load_state_dict(checkpoint_state["model_state_dict"])
        else:
            model.load_state_dict(checkpoint_state)

        model.eval()
        test_metrics = validate(
            model,
            test_loader,
            criterion,
            device,
            config["num_classes"],
        )

        print("\n" + "="*30)
        print(" OFFICIAL TEST SET RESULTS ")
        print("="*30)
        print(f"Test Loss: {test_metrics['loss']:.4f}")
        print(f"Test Accuracy: {test_metrics['accuracy']:.2f}%")
        print(f"Test Macro Recall: {test_metrics['macro_recall']:.2f}%")
        print("="*30 + "\n")
        return

    # 6. Handle validation analysis.
    if args.command == "analyze-validation":
        if config["model"] == "resnext101":
            raise NotImplementedError(
                "analyze-validation currently supports the five "
                "existing scratch models, not ResNeXt checkpoints."
            )

        # Load onto CPU first so GPU-saved weights work on other devices.
        state = torch.load(
            analysis_weights,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state)

        from src.evaluation.validation_analysis import analyze_validation

        analyze_validation(
            model,
            validation_loader,
            class_names,
            device,
        )
        return

    # 7. Configure MLflow.
    mlflow.set_tracking_uri(
        "https://dagshub.com/AmirTamer-27/CNN-CUD.mlflow"
    )
    mlflow.set_experiment("bird-classification")

    with mlflow.start_run(run_name=config["run_name"]):
        if "search_id" in config:
            mlflow.set_tags({key: config[key] for key in
                             ("search_id", "search_method", "search_trial", "search_seed")
                             if key in config})
        if "grid_search_id" in config:
            mlflow.set_tags({"grid_search_id": config["grid_search_id"],
                             "grid_trial": config["grid_trial"]})

        # -------------------------------------------------
        # Existing scratch-model training pipeline
        # -------------------------------------------------
        if config["model"] != "resnext101":

            criterion = nn.CrossEntropyLoss()

            if config["optimizer"] == "adam":
                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr=config["learning_rate"],
                    weight_decay=config.get("weight_decay", 0.0),
                )
            elif config["optimizer"] == "adamw":
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=config["learning_rate"],
                    weight_decay=config.get("weight_decay", 0.0),
                )
            else:
                optimizer = torch.optim.SGD(
                    model.parameters(),
                    lr=config["learning_rate"],
                    momentum=config.get("momentum", 0.9),
                    weight_decay=config.get("weight_decay", 0.0),
                )

            # Existing teammate parameter logging.
            mlflow.log_params({
                "model": config["model"],
                "dropout": config.get("dropout", 0.0),
                "dropout2d": dropout2d,
                "image_size": config["image_size"],
                "horizontal_flip_probability": config.get(
                    "horizontal_flip_probability", 0.0
                ),
                "contrast_change_probability": config.get(
                    "contrast_change_probability", 0.0
                ),
                "contrast_strength": config.get(
                    "contrast_strength", 0.2
                ),
                "brightness_change_probability": config.get(
                    "brightness_change_probability", 0.0
                ),
                "brightness_strength": config.get(
                    "brightness_strength", 0.2
                ),
                "cutout_probability": config.get(
                    "cutout_probability", 0.0
                ),
                "cutout_min_fraction": config.get(
                    "cutout_min_fraction", 0.25
                ),
                "cutout_max_fraction": config.get(
                    "cutout_max_fraction", 0.30
                ),
                "cutout_fill": 128 / 255,
                "batch_size": config["batch_size"],
                "epochs": config["epochs"],
                "optimizer": config["optimizer"],
                "loss": config.get("loss", "cross_entropy"),
                "cosine_weight": (
                    config.get("cosine_weight", 1.0)
                    if config.get("loss", "cross_entropy") == "combined" else 0.0
                ),
                "momentum": config.get("momentum", 0.0),
                "pretrained": False,
                "lr_scheduler": config.get("lr_scheduler", "none"),
                "lr_cosine_t_max": config.get("lr_cosine_t_max", config["epochs"]),
                "lr_cosine_min_lr": config.get("lr_cosine_min_lr", 0.000001),
                "lr_step_size": config.get("lr_step_size", 30),
                "lr_gamma": config.get("lr_gamma", 0.1),
                "lr_plateau_monitor": "val_loss",
                "lr_plateau_factor": config.get(
                    "lr_plateau_factor", 0.5
                ),
                "lr_plateau_patience": config.get(
                    "lr_plateau_patience", 5
                ),
                "lr_plateau_threshold": config.get(
                    "lr_plateau_threshold", 0.001
                ),
                "lr_plateau_threshold_mode": "abs",
                "lr_plateau_min_lr": config.get(
                    "lr_plateau_min_lr", 0.000001
                ),
                "learning_rate": config["learning_rate"],
                "weight_decay": config.get("weight_decay", 0.0),
                "seed": config["seed"],
                "validation_fraction": config["validation_fraction"],
                "train_dataset": config["train_dataset"],
                "use_bounding_boxes": config.get("use_bounding_boxes", False),
                "random_crop_probability": config.get("random_crop_probability", 0.0),
                "random_crop_scale": str(config.get("random_crop_scale", [0.6, 1.0])),
                "bbox_annotation_dir": config.get("bbox_annotation_dir", "data/CUB_200_2011"),
                "use_segmentation": config.get("use_segmentation", False),
                "segmentation_dir": config.get("segmentation_dir", "not_used"),
                "segmentation_fill": str(config.get("segmentation_fill", "not_used")),
                "early_stopping_patience": config.get("early_stopping_patience", "off"),
                "early_stopping_min_delta": config.get("early_stopping_min_delta", "off"),
                "save_best_weights": config.get("save_best_weights", False),
            })

            fit_result = {}
            history = fit(
                model,
                train_loader,
                validation_loader,
                criterion,
                optimizer,
                device,
                config,
                result=fit_result,
            )

            mlflow.log_metrics({
                "best_val_accuracy": max(row["validation"]["accuracy"] for row in history),
                "best_val_loss": min(row["validation"]["loss"] for row in history),
            })

            mlflow.log_metrics({
                "best_epoch": fit_result["best_epoch"],
                "stopped_epoch": fit_result["stopped_epoch"],
                "stopped_early": int(fit_result["stopped_early"]),
            })

            if fit_result["best_checkpoint"] is not None:
                # Upload only the best-validation-accuracy weights saved during training.
                mlflow.log_artifact(fit_result["best_checkpoint"], artifact_path="weights")
            else:
                # Existing behaviour: upload the final-epoch weights.
                weights_path = f"{config['run_name']}.pth"
                torch.save(model.state_dict(), weights_path)
                mlflow.log_artifact(weights_path, artifact_path="weights")

            # Existing teammate metric logging.
            for result in history:
                # Preserve CE metrics and record combined-loss components separately.
                component_metrics = {}
                for split, prefix in (("train", "train"), ("validation", "val")):
                    for name in ("cosine_loss", "total_loss"):
                        if name in result[split]:
                            component_metrics[f"{prefix}_{name}"] = result[split][name]
                mlflow.log_metrics(
                    {
                        **component_metrics,
                        "train_loss": result["train"]["loss"],
                        "train_accuracy": result["train"]["accuracy"],
                        "train_macro_recall": result["train"]["macro_recall"],
                        "val_loss": result["validation"]["loss"],
                        "val_accuracy": result["validation"]["accuracy"],
                        "val_macro_recall": result["validation"]["macro_recall"],
                        "learning_rate": result.get(
                            "learning_rate", config["learning_rate"]
                        ),
                    },
                    step=result["epoch"],
                )

        # -------------------------------------------------
        # Your ResNeXt transfer-learning pipeline
        # -------------------------------------------------
        else:

            mlflow.log_params({
                key: value
                for key, value in config.items()
                if isinstance(value, (str, int, float, bool))
            })

            mlflow.log_param("device", str(device))
            mlflow.log_param("optimizer", "AdamW")

            model, history, checkpoint_path = fit_transfer(
                model,
                train_loader,
                validation_loader,
                device,
                config,
                class_names,
            )

            for step, result in enumerate(history, start=1):
                mlflow.log_metrics(
                    {
                        "train_loss": result["train"]["loss"],
                        "train_accuracy": result["train"]["accuracy"],
                        "train_macro_recall": result["train"]["macro_recall"],
                        "val_loss": result["validation"]["loss"],
                        "val_accuracy": result["validation"]["accuracy"],
                        "val_macro_recall": result["validation"]["macro_recall"],
                    },
                    step=step,
                )

            mlflow.log_artifact(
                checkpoint_path,
                artifact_path="checkpoints",
            )


if __name__ == "__main__":
    main()
