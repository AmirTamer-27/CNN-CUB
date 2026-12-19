"""Image captioning entry point. Run from the repository root.

Train:
    python -m src.captioning.cli train --config configs/captioning_baseline.yaml

Evaluate the official test split using weights stored in an MLflow run:
    python -m src.captioning.cli test --config configs/captioning_baseline.yaml --run-id RUN_ID

Check whether the model is actually looking at the images:
    python -m src.captioning.cli diagnose --config configs/captioning_baseline.yaml --weights PATH

Every setting lives in the YAML file, so a new experiment is a new config
rather than an edited notebook. MLflow credentials come from the environment
(MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD), matching src/cli.py.
"""
import argparse
import json
import os

import mlflow
import torch
import yaml
from torch import nn

from src.captioning.dataset import make_caption_loaders
from src.captioning.metrics import (
    METRIC_KEYS,
    evaluate_predictions_summary,
    image_dependence_check,
    most_common_captions,
)
from src.captioning.models import create_caption_model
from src.captioning.trainer import evaluate, fit

DEFAULT_TRACKING_URI = "https://dagshub.com/AmirTamer-27/CNN-CUD.mlflow"
DEFAULT_EXPERIMENT = "bird-captioning"


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_mlflow(config):
    """Point MLflow at the DagsHub server and make sure credentials are present.

    DagsHub accepts an access token as the MLflow username, with no password, so
    a single DAGSHUB_TOKEN is enough. MLFLOW_TRACKING_USERNAME and
    MLFLOW_TRACKING_PASSWORD are still honoured if they are already set, which
    keeps this compatible with however src/cli.py is being run.
    """
    token = os.environ.get("DAGSHUB_TOKEN")
    if token and not os.environ.get("MLFLOW_TRACKING_USERNAME"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = token
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", token)

    uri = config.get("mlflow_tracking_uri", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config.get("mlflow_experiment", DEFAULT_EXPERIMENT))

    has_credentials = bool(os.environ.get("MLFLOW_TRACKING_USERNAME")
                           or os.environ.get("MLFLOW_TRACKING_TOKEN"))
    print(f"MLflow tracking: {uri}")
    if not has_credentials:
        print(
            "WARNING: no MLflow credentials in the environment. Set DAGSHUB_TOKEN "
            "(or MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD) or logging "
            "will fail with 401."
        )
    return uri


def loggable_params(config):
    """MLflow params must be scalars, so lists become strings."""
    params = {}
    for key, value in config.items():
        if isinstance(value, (list, tuple, dict)):
            params[key] = str(value)
        elif value is None:
            params[key] = "none"
        else:
            params[key] = value
    return params


def flat_metrics(prefix, metrics):
    return {
        f"{prefix}_{key.replace('-', '').lower()}": float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    }


def list_run_artifacts(run_id, path="", depth=0):
    """Artifact paths in a run, one level deep per call. For error messages."""
    from mlflow.tracking import MlflowClient

    found = []
    try:
        for item in MlflowClient().list_artifacts(run_id, path):
            found.append(item.path + ("/" if item.is_dir else ""))
            if item.is_dir and depth < 1:
                found.extend(list_run_artifacts(run_id, item.path, depth + 1))
    except Exception:
        pass
    return found


def download_run_checkpoint(run_id, artifact_path, label="weights"):
    """Fetch a single .pth/.pt from a run, and say what exists when it is absent.

    MLflow's own message for a missing path is just "please ensure that the path
    is correct", which does not say which paths there are. A training run that
    hit the diversity guard has no `weights/` at all -- only `weights_last/`.
    """
    print(f"Downloading {label} from MLflow run {run_id} (artifact path: {artifact_path})")
    try:
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=artifact_path,
            dst_path=f"outputs/downloaded_weights/{run_id}",
        )
    except Exception as error:
        available = list_run_artifacts(run_id)
        message = [f"Could not download '{artifact_path}' from run {run_id}: {error}"]
        if available:
            message.append("Artifacts actually in this run:")
            message.extend(f"  {path}" for path in available)
            if any(path.startswith("weights_last") for path in available) \
                    and not any(path.startswith("weights/") for path in available):
                message.append(
                    "This run has only weights_last/, which means no checkpoint "
                    "passed the diversity guard. Pass --artifact-path weights_last."
                )
        else:
            message.append("This run has no artifacts at all.")
        raise FileNotFoundError("\n".join(message)) from error

    if os.path.isdir(local):
        candidates = [name for name in os.listdir(local) if name.endswith((".pth", ".pt"))]
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one checkpoint under {local}, found {candidates}. "
                f"Point --artifact-path (or encoder_artifact_path) at the exact file."
            )
        local = os.path.join(local, candidates[0])
    return local


def align_with_classification_run(config):
    """Read the warm-start run's own params and make this run consistent with it.

    Called before the DataLoaders are built, because `image_size` has to match
    the classification run: the backbones are resolution-agnostic thanks to
    global pooling, so a mismatch does not raise, it just quietly feeds the
    encoder images at a scale it never trained on.
    """
    run_id = config.get("encoder_run_id")
    if not run_id or config.get("encoder_weights"):
        return config

    try:
        source = mlflow.get_run(run_id).data.params
    except Exception as error:
        print(f"Could not read params of run {run_id}: {error}")
        print("Continuing; the weight-loading guard will still catch a mismatch.")
        return config

    print(f"Warm-start run {run_id}")
    for key in ("run_name", "model", "image_size", "num_classes", "dropout", "epochs"):
        if key in source:
            print(f"  {key:16s} {source[key]}")

    source_model = source.get("model")
    if source_model and source_model != config.get("encoder"):
        raise ValueError(
            f"Run {run_id} trained '{source_model}' but this config sets "
            f"encoder: {config.get('encoder')}. Set encoder: {source_model} "
            f"(or pick a different run) -- otherwise no weights would load."
        )

    if config.get("encoder_align_image_size", True) and "image_size" in source:
        source_size = int(source["image_size"])
        if source_size != config.get("image_size"):
            print(
                f"  image_size {config.get('image_size')} -> {source_size} "
                f"to match the classification run "
                f"(set encoder_align_image_size: false to keep "
                f"{config.get('image_size')})"
            )
            config["image_size"] = source_size
            config["resize_before_crop"] = max(
                config.get("resize_before_crop", 0), int(source_size * 1.15),
            )

    if "num_classes" in source:
        config["num_classes"] = int(source["num_classes"])
    # The head is discarded, but dropout shapes nothing, so leave encoder_dropout
    # under this config's control.
    return config


def warm_start_encoder(model, config, device):
    """Load a classification checkpoint into the encoder backbone, if asked."""
    weights_path = config.get("encoder_weights")
    run_id = config.get("encoder_run_id")

    if run_id and not weights_path:
        weights_path = download_run_checkpoint(
            run_id, config.get("encoder_artifact_path", "weights"),
            label="encoder weights",
        )

    if not weights_path:
        print("Encoder: random initialisation (no encoder_weights / encoder_run_id set)")
        return False

    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.encoder.load_classifier_weights(state, strict=False)
    print(f"Encoder warm started from {weights_path}")
    return True


#: Settings that must match the trained model, so they come from the checkpoint
#: rather than from whatever YAML is being passed in now. image_size matters
#: most: the backbones accept any resolution through global pooling, so a
#: mismatch silently evaluates the model at a scale it never trained on.
CHECKPOINT_BOUND_KEYS = (
    "encoder", "feature_size", "embedding_size", "hidden_size", "lstm_layers",
    "image_size", "resize_before_crop", "max_caption_length",
    "min_word_frequency", "tokenizer", "remove_stop_words",
    "validation_fraction", "seed", "num_classes",
    # architecture choices: rebuilding with different values would not load
    "encoder_head", "encoder_spatial_size", "decoder",
    "transformer_layers", "transformer_heads", "transformer_feedforward",
)


def apply_checkpoint_config(config, checkpoint):
    """Override config with the settings the checkpoint was trained under."""
    stored = checkpoint.get("config", {})
    if not stored:
        print("Checkpoint carries no config; using the YAML as given.")
        return config
    changed = {}
    for key in CHECKPOINT_BOUND_KEYS:
        if key in stored and stored[key] != config.get(key):
            changed[key] = (config.get(key), stored[key])
        if key in stored:
            config[key] = stored[key]
    for key, (before, after) in changed.items():
        print(f"  {key}: {before} -> {after} (from the checkpoint)")
    return config


def run_training(config):
    set_seed(config["seed"])
    device = pick_device()
    print(f"Device: {device}")

    # MLflow first: the warm-start run's params may change image_size, and the
    # DataLoaders have to be built with the final value.
    configure_mlflow(config)
    config = align_with_classification_run(config)

    data = make_caption_loaders(config)
    vocabulary = data["vocabulary"]
    model = create_caption_model(config, vocabulary).to(device)

    parameter_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {parameter_count / 1e6:.2f}M ({trainable_count / 1e6:.2f}M trainable)")

    with mlflow.start_run(run_name=config["run_name"]) as run:
        mlflow.set_tags({
            "task": "captioning",
            "encoder": config.get("encoder", "bird_cnn_delayed_pooling"),
            "decoder": config.get("decoder", "lstm"),
            "warm_started": bool(config.get("encoder_weights") or config.get("encoder_run_id")),
        })
        mlflow.log_params(loggable_params(config))
        mlflow.log_params({
            "device": str(device),
            "vocabulary_size": len(vocabulary),
            "validation_unknown_rate": round(data["unknown_rate"], 5),
            "parameters_total": parameter_count,
            "parameters_trainable": trainable_count,
        })

        warmed = warm_start_encoder(model, config, device)
        mlflow.set_tag("warm_started", warmed)

        criterion = nn.CrossEntropyLoss(
            ignore_index=vocabulary.pad_id,
            label_smoothing=config.get("label_smoothing", 0.0),
        )
        optimizer_name = config.get("optimizer", "adam").lower()
        if optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config["learning_rate"],
                weight_decay=config.get("weight_decay", 0.0),
            )
        elif optimizer_name == "sgd":
            optimizer = torch.optim.SGD(
                model.parameters(), lr=config["learning_rate"],
                momentum=config.get("momentum", 0.9),
                weight_decay=config.get("weight_decay", 0.0),
            )
        else:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=config["learning_rate"],
                weight_decay=config.get("weight_decay", 0.0),
            )

        def log_epoch(epoch, train_metrics, validation_metrics):
            payload = {"train_loss": train_metrics["loss"],
                       "learning_rate": optimizer.param_groups[0]["lr"]}
            payload.update(flat_metrics("val", validation_metrics))
            mlflow.log_metrics(payload, step=epoch + 1)

        checkpoint_path = f"{config['run_name']}.pth"
        last_checkpoint_path = f"{config['run_name']}_last.pth"
        history, best_epoch, best_score = fit(
            model, data["loaders"], data["datasets"], criterion, optimizer,
            device, vocabulary, config,
            checkpoint_path=checkpoint_path,
            last_checkpoint_path=last_checkpoint_path,
            on_epoch_end=log_epoch,
        )

        select_metric = config.get("select_metric", "CIDEr")
        if best_epoch is not None:
            mlflow.log_metrics({
                f"best_val_{select_metric.replace('-', '').lower()}": best_score,
                "best_epoch": best_epoch,
            })
            # Selected weights go under weights/ so `test --run-id` finds one file.
            mlflow.log_artifact(checkpoint_path, artifact_path="weights")
            mlflow.log_artifact(last_checkpoint_path, artifact_path="weights_last")
        else:
            mlflow.set_tag("collapsed", True)
            # Nothing passed the guard, so the final epoch is all there is.
            mlflow.log_artifact(last_checkpoint_path, artifact_path="weights_last")

        mlflow.log_metrics({
            "best_val_loss": min(row["validation"]["loss"] for row in history),
        })

        with open("caption_history.json", "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
        mlflow.log_artifact("caption_history.json", artifact_path="history")

        # Does the decoder read the encoder at all?
        report = image_dependence_check(
            model, data["loaders"]["validation"], vocabulary, device,
            max_len=config["max_caption_length"],
        )
        mlflow.log_metrics({f"diag_{k}": float(v) for k, v in report.items()})

        print(f"\nMLflow run id: {run.info.run_id}")
        print(f"Best epoch: {best_epoch} | best val {select_metric}: {best_score}")
        return run.info.run_id


def run_test(config, run_id, artifact_path=None, beam_size=1, length_penalty=0.0):
    set_seed(config["seed"])
    device = pick_device()
    configure_mlflow(config)

    local = download_run_checkpoint(
        run_id, artifact_path or "weights", label="captioning weights",
    )
    checkpoint = torch.load(local, map_location="cpu")
    config = apply_checkpoint_config(config, checkpoint)

    data = make_caption_loaders(config, select_captions=False)
    vocabulary = data["vocabulary"]
    if "vocabulary" in checkpoint and list(checkpoint["vocabulary"]) != vocabulary.itos:
        raise ValueError(
            "Rebuilt vocabulary differs from the one saved in the checkpoint. "
            "Check seed, validation_fraction, tokenizer and min_word_frequency."
        )

    model = create_caption_model(config, vocabulary).to(device)
    model.load_state_dict(checkpoint["model"])
    criterion = nn.CrossEntropyLoss(ignore_index=vocabulary.pad_id)

    metrics, predictions = evaluate(
        model, data["loaders"]["test"], data["datasets"]["test"], criterion,
        device, vocabulary,
        max_len=config["max_caption_length"],
        description="Test",
        beam_size=beam_size,
        length_penalty=length_penalty,
    )

    decoding = "greedy" if beam_size == 1 else (
        f"beam {beam_size}, length penalty {length_penalty:g}"
    )
    print(f"\nDecoding: {decoding}")
    print(f"TEST loss {metrics['loss']:.4f}")
    for key in METRIC_KEYS:
        print(f"  {key:8s} {metrics[key]:.4f}")
    print(f"  distinct captions {metrics['distinct_captions']}/{metrics['images']}"
          f" ({metrics['distinct_fraction']:.1%})")
    print(f"  most common caption covers {metrics['top_caption_share']:.1%} of images")
    print("\nMost reused captions:")
    for caption, count in most_common_captions(predictions, 5):
        print(f"  {count:5d}  {caption}")

    summary = evaluate_predictions_summary(
        predictions, data["datasets"]["test"].references,
    )
    with open("test_predictions.csv", "w", encoding="utf-8") as handle:
        handle.write(summary)
    with open("test_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    # One self-contained artifact: the evaluated weights, the vocabulary they
    # were trained with, the config, and the test scores. Token ids are
    # meaningless without the exact word index, and rebuilding that index
    # depends on the seed, the split fraction and min_word_frequency -- so the
    # weights alone are not a usable deliverable.
    final_name = f"{config.get('run_name', 'caption')}_final.pth"
    torch.save({
        "model": model.state_dict(),
        "vocabulary": vocabulary.itos,
        "config": config,
        "source_run_id": run_id,
        "source_artifact_path": artifact_path or "weights",
        "trained_epoch": checkpoint.get("epoch"),
        "test_metrics": metrics,
    }, final_name)

    with mlflow.start_run(run_name=f"test_{run_id[:8]}"):
        mlflow.set_tags({
            "task": "captioning",
            "source_run_id": run_id,
            "source_artifact_path": artifact_path or "weights",
            "decoding": decoding,
        })
        mlflow.log_params({"beam_size": beam_size, "length_penalty": length_penalty})
        mlflow.log_metrics(flat_metrics("test", metrics))
        mlflow.log_artifact("test_metrics.json", artifact_path="test")
        mlflow.log_artifact("test_predictions.csv", artifact_path="test")
        mlflow.log_artifact(final_name, artifact_path="final_model")
        print(f"\nLogged {final_name} to this run under final_model/")
    return metrics


def run_diagnose(config, weights_path):
    set_seed(config["seed"])
    device = pick_device()

    # Load the checkpoint FIRST: it decides image_size and the vocabulary
    # settings, and the loaders have to be built with those.
    checkpoint = torch.load(weights_path, map_location="cpu")
    config = apply_checkpoint_config(config, checkpoint)

    data = make_caption_loaders(config, select_captions=False)
    vocabulary = data["vocabulary"]
    if "vocabulary" in checkpoint and list(checkpoint["vocabulary"]) != vocabulary.itos:
        raise ValueError(
            "Rebuilt vocabulary differs from the one in the checkpoint. "
            "Check seed, validation_fraction, tokenizer and min_word_frequency."
        )

    model = create_caption_model(config, vocabulary).to(device)
    model.load_state_dict(checkpoint.get("model", checkpoint))
    image_dependence_check(
        model, data["loaders"]["validation"], vocabulary, device,
        max_len=config["max_caption_length"],
    )


def run_consensus_check(config):
    """Print the style mix of all captions vs the consensus-selected ones.

    Builds the data only (no encoder, no training), so it takes a few minutes
    and tells you what option A will teach before you spend a full run on it.
    """
    config = dict(config)
    config["caption_selection"] = "consensus"
    make_caption_loaders(config)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate CUB captioning models")
    commands = parser.add_subparsers(dest="command", required=True)

    train_command = commands.add_parser("train")
    train_command.add_argument("--config", required=True)

    test_command = commands.add_parser("test", help="Official test split using MLflow weights")
    test_command.add_argument("--config", required=True)
    test_command.add_argument("--run-id", required=True)
    test_command.add_argument("--artifact-path", help="Optional exact weights/filename.pth")
    test_command.add_argument("--beam-size", type=int, default=1,
                              help="1 = greedy (default); >1 = beam search")
    test_command.add_argument("--length-penalty", type=float, default=0.0,
                              help="beam search only: score / length ** this")

    diagnose_command = commands.add_parser(
        "diagnose", help="Check whether captions depend on the image at all",
    )
    diagnose_command.add_argument("--config", required=True)
    diagnose_command.add_argument("--weights", required=True)

    check_command = commands.add_parser(
        "consensus-check",
        help="Show which caption styles consensus selection keeps (no training)",
    )
    check_command.add_argument("--config", required=True)

    arguments = parser.parse_args()
    config = load_config(arguments.config)

    if arguments.command == "train":
        run_training(config)
    elif arguments.command == "test":
        run_test(config, arguments.run_id, arguments.artifact_path,
                 arguments.beam_size, arguments.length_penalty)
    elif arguments.command == "consensus-check":
        run_consensus_check(config)
    else:
        run_diagnose(config, arguments.weights)


if __name__ == "__main__":
    main()