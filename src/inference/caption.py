"""Write a one-sentence caption for one bird photo.

python -m src.inference.caption --run-id RUN_ID --image bird.jpg
"""
import argparse

import torch

from src.captioning.models import create_caption_model
from src.captioning.vocab import Vocabulary
from src.inference.preprocessing import load_image, prepare_image
from src.inference.weights import pick_device, run_params, run_weights


def caption(run_id, image_path, beam_size=1, length_penalty=0.0,
            contrast_weight=0.0, generic_bird=None):
    """beam_size 1 is greedy decoding; larger values use beam search.

    contrast_weight > 0 needs `generic_bird`: the .pt file of mean training
    regions that `python -m src.captioning.decode_eval` saves for this model.
    """
    contrast_features = None
    if contrast_weight > 0:
        if not generic_bird:
            raise ValueError(
                "--contrast-weight needs --generic-bird: run "
                "`python -m src.captioning.decode_eval ... --contrast-weights 0.35` once "
                "to save outputs/decoding/generic_bird_<weights>.pt"
            )
        contrast_features = torch.load(generic_bird, map_location="cpu", weights_only=True)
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
        tokens = model.generate(
            batch, max_len=config["max_caption_length"],
            beam_size=beam_size, length_penalty=length_penalty,
            contrast_features=contrast_features, contrast_weight=contrast_weight,
        )[0]

    return vocabulary.decode(tokens)


def main():
    parser = argparse.ArgumentParser(description="Caption a bird photo")
    parser.add_argument("--run-id", required=True, help="MLflow captioning training run")
    parser.add_argument("--image", required=True)
    parser.add_argument("--beam-size", type=int, default=1,
                        help="1 = greedy (default); >1 = beam search")
    parser.add_argument("--length-penalty", type=float, default=0.0,
                        help="beam search only: score / length ** this")
    parser.add_argument("--contrast-weight", type=float, default=0.0,
                        help="image-contrastive score lambda (selected: 0.35 with --beam-size 5)")
    parser.add_argument("--generic-bird", help="generic_bird_<weights>.pt from decode_eval")
    args = parser.parse_args()
    print(caption(args.run_id, args.image, args.beam_size, args.length_penalty,
                  args.contrast_weight, args.generic_bird))


if __name__ == "__main__":
    main()
