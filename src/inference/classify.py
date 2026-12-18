"""Predict the bird species in one photo with the from-scratch classifier.

python -m src.inference.classify --run-id RUN_ID --image bird.jpg
"""
import argparse
import json
from pathlib import Path

import torch

from src.inference.preprocessing import load_image, prepare_image
from src.inference.weights import pick_device, run_params, run_weights
from src.models.bird_cnn_delayed_pooling import BirdCNNDelayedPooling

CLASS_NAMES = Path(__file__).with_name("class_names.json")


def classify(run_id, image_path, top_k=5):
    """Return the top_k (species, probability) pairs."""
    image = load_image(image_path)
    params = run_params(run_id)
    if params.get("model") != "bird_cnn_delayed_pooling" or "encoder_run_id" in params:
        raise ValueError(
            "--run-id must be a delayed-pooling classification run, "
            "not a colorization, captioning or other model's run."
        )
    class_names = json.loads(CLASS_NAMES.read_text())
    device = pick_device()

    model = BirdCNNDelayedPooling(num_classes=len(class_names))
    model.load_state_dict(torch.load(run_weights(run_id), map_location="cpu", weights_only=True))
    model.to(device).eval()

    with torch.inference_mode():
        batch = prepare_image(image, int(params["image_size"])).to(device)
        probabilities = model(batch).softmax(dim=1)[0]

    scores, indices = probabilities.topk(top_k)
    return [(class_names[i], score) for i, score in zip(indices.tolist(), scores.tolist())]


def main():
    parser = argparse.ArgumentParser(description="Classify the bird in a photo")
    parser.add_argument("--run-id", required=True, help="MLflow classification training run")
    parser.add_argument("--image", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    for rank, (species, probability) in enumerate(
            classify(args.run_id, args.image, args.top_k), start=1):
        print(f"{rank}. {species}: {probability:.1%}")


if __name__ == "__main__":
    main()
