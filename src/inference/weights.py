"""Model weights cached in model_weights/, downloaded from MLflow only when missing.

model_weights/<run_id>/ holds the run's settings (params.json) and its weights file,
so a run that was used once works again without a connection.
"""
import json
from pathlib import Path
import tempfile

import mlflow
from mlflow.tracking import MlflowClient
import torch

from src.evaluation.test_evaluation import TRACKING_URI

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "model_weights"


def client():
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient()


def run_params(run_id):
    """The run's logged settings, saved next to its weights after the first call."""
    cached = WEIGHTS_DIR / run_id / "params.json"
    if cached.is_file():
        return json.loads(cached.read_text())
    params = dict(client().get_run(run_id).data.params)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(params, indent=1))
    return params


def run_weights(run_id, folder="weights", artifact_path=None):
    """Path of the run's .pth file, downloading it only if it is not there yet.

    Give artifact_path for an exact file; otherwise folder must hold exactly one .pth.
    """
    run_dir = WEIGHTS_DIR / run_id
    if artifact_path:
        present = [run_dir / artifact_path] if (run_dir / artifact_path).is_file() else []
    else:
        present = list((run_dir / folder).glob("*.pth"))
    if len(present) == 1:
        return present[0]

    if artifact_path is None:
        candidates = [entry.path for entry in client().list_artifacts(run_id, folder)
                      if not entry.is_dir and entry.path.endswith(".pth")]
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one .pth file under {folder}/, found {len(candidates)}."
            )
        artifact_path = candidates[0]

    target = run_dir / artifact_path
    target.parent.mkdir(parents=True, exist_ok=True)
    client()  # point MLflow at the tracking server
    # Download elsewhere first, so an interrupted download is never taken as cached.
    with tempfile.TemporaryDirectory(dir=run_dir) as partial:
        downloaded = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=artifact_path, dst_path=partial,
        )
        Path(downloaded).replace(target)
    return target


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
