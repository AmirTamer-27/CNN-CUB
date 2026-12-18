"""Write a one-sentence caption for one bird photo.

python -m src.inference.caption --run-id RUN_ID --image bird.jpg
"""
import argparse

import torch

from src.captioning.models import create_caption_model
from src.captioning.vocab import Vocabulary
from src.inference.preprocessing import load_image, prepare_image
from src.inference.weights import pick_device, run_params, run_weights


def caption(run_id, image_path):
    image = load_image(image_path)
    params = run_params(run_id)
    if "decoder" not in params or "encoder_run_id" not in params:
        raise ValueError("--run-id must be a captioning training run.")
    device = pick_device()

    # weights/ holds the selected (best-epoch) checkpoint.
    checkpoint = torch.load(run_weights(run_id), map_location="cpu", weights_only=True)
    # The checkpoint carries its own settings, vocabulary and encoder weights.
    config = checkpoint["config"]
    vocabulary = Vocabulary(checkpoint["vocabulary"])
    model = create_caption_model(config, vocabulary)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    with torch.inference_mode():
        batch = prepare_image(image, config["image_size"]).to(device)
        tokens = model.generate(batch, max_len=config["max_caption_length"])[0]

    return vocabulary.decode(tokens)


def main():
    parser = argparse.ArgumentParser(description="Caption a bird photo")
    parser.add_argument("--run-id", required=True, help="MLflow captioning training run")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    print(caption(args.run_id, args.image))


if __name__ == "__main__":
    main()
