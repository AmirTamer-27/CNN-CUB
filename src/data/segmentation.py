"""Replace CUB backgrounds with a neutral fill using the soft segmentation masks.

Each mask is a grayscale PNG the same size as its photo. 255 means certainly bird,
0 means certainly background, and values in between appear along feather edges.
We use the mask as an alpha channel: out = alpha * image + (1 - alpha) * fill.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.bounding_boxes import crop_to_bird, load_bounding_boxes


def load_segmentation_paths(annotation_dir, segmentation_dir):
    """Map each image filename to its mask PNG, using CUB's images.txt."""
    annotation_dir = Path(annotation_dir)
    segmentation_dir = Path(segmentation_dir)
    images = pd.read_csv(
        annotation_dir / "images.txt", sep=r"\s+", names=["image_id", "image_path"],
    )
    paths = {}
    for image_path in images["image_path"]:
        relative = Path(image_path)
        if relative.name in paths:
            raise ValueError(f"Duplicate filename in images.txt: {relative.name}")
        mask_path = segmentation_dir / relative.parent / f"{relative.stem}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing segmentation mask: {mask_path}")
        paths[relative.name] = mask_path
    return paths


def load_alpha(path):
    """Return the mask as a float array in [0, 1] with shape (height, width)."""
    with Image.open(path) as mask:
        return np.asarray(mask.convert("L"), dtype=np.float32) / 255.0


def parse_fill(fill):
    fill = tuple(int(value) for value in fill)
    if len(fill) != 3 or not all(0 <= value <= 255 for value in fill):
        raise ValueError("segmentation_fill must be three values between 0 and 255.")
    return fill


def blend_to_bird(image, alpha, fill=(128, 128, 128)):
    """Blend the photo with a flat fill color, weighted by the soft mask."""
    image = image.convert("RGB")
    if alpha.shape != (image.height, image.width):
        raise ValueError(
            f"Mask size {alpha.shape[::-1]} does not match image size {image.size}."
        )
    pixels = np.asarray(image, dtype=np.float32)
    background = np.asarray(parse_fill(fill), dtype=np.float32)
    blended = alpha[..., None] * pixels + (1.0 - alpha[..., None]) * background
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


def segment_sample(sample, masks, boxes, fill):
    """Blend the background away, then crop to the bird's box (same zoom as bbox runs)."""
    name = sample["file_name"]
    image = blend_to_bird(sample["image"], load_alpha(masks[name]), fill)
    return {"image": crop_to_bird(image, boxes[name])}


def mask_sample(sample, masks, boxes):
    """Crop the sample's mask with the same bounding box used for its image."""
    name = sample["file_name"]
    with Image.open(masks[name]) as mask:
        mask = mask.convert("L")
    if mask.size != sample["image"].size:
        raise ValueError(
            f"Mask size {mask.size} does not match image size {sample['image'].size} "
            f"for {name}."
        )
    return {"mask": crop_to_bird(mask, boxes[name])}


def add_bird_masks(dataset, annotation_dir, segmentation_dir):
    """Add a `mask` column: each soft mask cropped exactly like its bird crop.

    Call this on the raw dataset, before the bird crop or segmentation step replaces
    the image, so the mask and the original photo still share coordinates.
    """
    boxes = load_bounding_boxes(annotation_dir)
    masks = load_segmentation_paths(annotation_dir, segmentation_dir)
    missing = set(dataset["file_name"]) - set(masks)
    if missing:
        example = sorted(missing)[0]
        raise ValueError(f"Missing masks for {len(missing)} images, including {example}.")
    return dataset.map(
        mask_sample, fn_kwargs={"masks": masks, "boxes": boxes}, desc="Cropping masks",
    )


def segment_dataset(dataset, annotation_dir, segmentation_dir, fill=(128, 128, 128)):
    """Preserve rows, order and labels while replacing images with masked bird crops."""
    fill = parse_fill(fill)
    boxes = load_bounding_boxes(annotation_dir)
    masks = load_segmentation_paths(annotation_dir, segmentation_dir)
    missing = set(dataset["file_name"]) - set(masks)
    if missing:
        example = sorted(missing)[0]
        raise ValueError(f"Missing masks for {len(missing)} images, including {example}.")
    return dataset.map(
        segment_sample,
        fn_kwargs={"masks": masks, "boxes": boxes, "fill": fill},
        desc="Segmenting birds",
    )
