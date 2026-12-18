"""Image preparation for inference: resize with gray padding and scale to [0, 1].

No cropping and no augmentation. The preparation itself is the one validation uses.
"""
from PIL import Image, ImageOps

from src.data.transforms import prepare_images


def load_image(path):
    with Image.open(path) as image:
        image.load()
        return image


def prepare_image(image, image_size):
    """Return a [1, 3, image_size, image_size] batch."""
    # All augmentation probabilities default to zero; the label is unused.
    batch = prepare_images({"image": [image], "label": [0]}, image_size=image_size)
    return batch["image"][0].unsqueeze(0)


def content_box(image, image_size):
    """(left, top, right, bottom) of the photo inside its padded square.

    Matches the placement of ImageOps.pad, which resize_and_pad uses.
    """
    size = (image_size, image_size)
    resized = ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)
    left = round((image_size - resized.width) * 0.5)
    top = round((image_size - resized.height) * 0.5)
    return left, top, left + resized.width, top + resized.height
