"""Load the fine-tuned ResNeXt-101 classifier from an MLflow run, for use as an encoder."""

import mlflow
import torch
from mlflow.tracking import MlflowClient

from src.evaluation.test_evaluation import TRACKING_URI
from src.models.colorization_resnext_unet import build_resnext_backbone

RESNEXT_MODEL = "resnext101"


def find_resnext_checkpoint(client, run_id):
    """The single .pth the transfer trainer logged under checkpoints/."""
    candidates = [entry.path for entry in client.list_artifacts(run_id, "checkpoints")
                  if not entry.is_dir and entry.path.endswith(".pth")]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one .pth file under checkpoints/, found {len(candidates)}. "
            "Use --artifact-path checkpoints/EXACT_FILENAME.pth to select one.")
    return candidates[0]


def check_source_run(params, config):
    """The encoder must come from a ResNeXt run whose input matches the colorization data."""
    if params.get("model") != RESNEXT_MODEL:
        raise ValueError(
            f"encoder: resnext101 needs a ResNeXt run; this run's model is {params.get('model')!r}.")
    checks = {
        "image_size": (int(params.get("image_size", -1)), int(config["image_size"])),
        "use_bounding_boxes": (params.get("use_bounding_boxes", "False").lower() == "true",
                               bool(config.get("use_bounding_boxes", False))),
        "seed": (int(params.get("seed", -1)), int(config["seed"])),
        "validation_fraction": (float(params.get("validation_fraction", -1)),
                                float(config["validation_fraction"])),
        "train_dataset": (params.get("train_dataset"), config["train_dataset"]),
    }
    mismatched = {key: pair for key, pair in checks.items() if pair[0] != pair[1]}
    if mismatched:
        details = ", ".join(f"{key}: run={run} config={ours}"
                            for key, (run, ours) in mismatched.items())
        # Different split settings would put the encoder's training images into our
        # validation set; a different size or crop would feed it unfamiliar inputs.
        raise ValueError(f"Colorization config does not match the encoder run ({details}).")


def load_classifier_state(path):
    """Return the model weights from a transfer-trainer checkpoint (or a bare state dict)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def load_resnext_encoder(config, run_id, artifact_path=None):
    """Download a ResNeXt classification run and return (encoder, artifact_path).

    The classifier head (fc) is dropped: the encoder ends at layer4.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    params = client.get_run(run_id).data.params
    check_source_run(params, config)

    artifact_path = artifact_path or find_resnext_checkpoint(client, run_id)
    local_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=artifact_path)
    state = load_classifier_state(local_path)

    encoder = build_resnext_backbone()
    backbone_state = {key: value for key, value in state.items() if not key.startswith("fc.")}
    if len(backbone_state) == len(state):
        raise ValueError("Checkpoint has no fc.* weights; is it really a ResNeXt classifier?")
    encoder.load_state_dict(backbone_state, strict=True)
    return encoder, artifact_path
