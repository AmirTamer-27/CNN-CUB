"""Colorize one bird photo at its original size.

python -m src.inference.colorize --run-id RUN_ID --image bird.jpg --output colored.png
"""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import rgb_to_grayscale, to_pil_image, to_tensor

from src.inference.preprocessing import content_box, load_image, prepare_image
from src.inference.weights import pick_device, run_params, run_weights
from src.models.colorization_unet import LUMA_BLUE, LUMA_RED, ycbcr_to_rgb
from src.training.colorization.analyzeValidation import assemble_model


def restore_original_size(predicted_rgb, image, image_size):
    """Predicted color at 320px plus the original photo's brightness.

    predicted_rgb is [1, 3, image_size, image_size].
    """
    left, top, right, bottom = content_box(image, image_size)
    predicted = predicted_rgb[:, :, top:bottom, left:right]  # drop the padding

    # Split the prediction into Cb/Cr, the inverse of ycbcr_to_rgb.
    predicted_luma = rgb_to_grayscale(predicted)
    cr = (predicted[:, :1] - predicted_luma) / (2 * (1 - LUMA_RED))
    cb = (predicted[:, 2:] - predicted_luma) / (2 * (1 - LUMA_BLUE))
    chroma = F.interpolate(
        torch.cat([cb, cr], dim=1), size=(image.height, image.width),
        mode="bilinear", align_corners=False,
    )

    # Grayscale files have one channel, so read the photo the way resize_and_pad does.
    luma = rgb_to_grayscale(to_tensor(image.convert("RGB"))).unsqueeze(0)
    return ycbcr_to_rgb(luma, chroma[:, :1], chroma[:, 1:]).clamp(0.0, 1.0)


def colorize(run_id, image_path):
    """Return the colorized photo as a PIL image."""
    image = load_image(image_path)
    params = run_params(run_id)
    if params.get("color_space") == "lab":
        raise ValueError("Lab-space runs are not supported by this pipeline.")
    device = pick_device()

    encoder_run_id = params.get("encoder_run_id")
    encoder_artifact = params.get("encoder_artifact")
    if encoder_run_id is None or encoder_artifact is None:
        raise ValueError("--run-id must be a colorization training run.")

    encoder_params = run_params(encoder_run_id)
    model = assemble_model(
        {"model": encoder_params["model"], "num_classes": 200},
        run_weights(encoder_run_id, artifact_path=encoder_artifact),
        run_weights(run_id, folder="checkpoints"),
        params.get("architecture", "unet"),
        params.get("color_space", "rgb"),
        params.get("trainable_encoder_blocks", "none"),
        device,
    )
    model.eval()
    image_size = int(params["image_size"])

    with torch.inference_mode():
        batch = prepare_image(image, image_size)
        grayscale = rgb_to_grayscale(batch, num_output_channels=3)  # as in training
        predicted = model(grayscale.to(device)).cpu().clamp(0.0, 1.0)

    return to_pil_image(restore_original_size(predicted, image, image_size)[0])


def main():
    parser = argparse.ArgumentParser(description="Colorize a bird photo")
    parser.add_argument("--run-id", required=True, help="MLflow colorization training run")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="outputs/colorized.png")
    args = parser.parse_args()

    result = colorize(args.run_id, args.image)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
