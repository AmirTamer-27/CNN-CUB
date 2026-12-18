"""Load the training source and create a repeatable validation split."""
import torch
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_tensor
from src.data.transforms import prepare_images, resize_and_pad
from src.data.bounding_boxes import crop_dataset
from src.data.segmentation import add_bird_masks, segment_dataset

# The loaders prepare images in local functions, which only forked worker processes can
# receive. Where fork is not the default (macOS, Windows), load in the main process.
WORKERS = 2 if torch.multiprocessing.get_all_start_methods()[0] == "fork" else 0


def check_image_source(config):
    """Bounding-box crops and segmentation are alternative bird-only inputs."""
    if config.get("use_bounding_boxes", False) and config.get("use_segmentation", False):
        raise ValueError(
            "use_bounding_boxes and use_segmentation cannot both be true; choose one."
        )


def isolate_bird(dataset, config):
    """Apply the configured bird-only preprocessing; otherwise keep full images."""
    check_image_source(config)
    annotation_dir = config.get("bbox_annotation_dir", "data/CUB_200_2011")
    if config.get("use_segmentation", False):
        return segment_dataset(
            dataset, annotation_dir,
            config.get("segmentation_dir", f"{annotation_dir}/segmentations"),
            config.get("segmentation_fill", (128, 128, 128)),
        )
    if config.get("use_bounding_boxes", False):
        return crop_dataset(dataset, annotation_dir)
    return dataset


def split_train_validation(dataset, config):
    """The one stratified 80/20 split shared by every loader, so validation images match."""
    return dataset.train_test_split(
        test_size=config["validation_fraction"],
        stratify_by_column="label",
        seed=config["seed"],
    )


def make_masked_validation_loader(config):
    """Validation loader that also yields each image's bird mask, aligned pixel for pixel.

    Uses the same bird preprocessing and the same split as make_loaders, plus a `mask`
    tensor in [0, 1] (1 = bird) resized and padded like its image (padding = 0).
    """
    from datasets import load_dataset

    annotation_dir = config.get("bbox_annotation_dir", "data/CUB_200_2011")
    dataset = load_dataset(config["train_dataset"], split="train")
    dataset = add_bird_masks(
        dataset, annotation_dir,
        config.get("segmentation_dir", f"{annotation_dir}/segmentations"),
    )
    dataset = isolate_bird(dataset, config)
    validation = split_train_validation(dataset, config)["test"]

    def prepare_validation(batch):
        prepared = prepare_images(batch, image_size=config["image_size"])
        prepared["mask"] = [
            to_tensor(resize_and_pad(mask, size=config["image_size"], fill=0, mode="L"))
            for mask in batch["mask"]
        ]
        return prepared

    return DataLoader(
        validation.with_transform(prepare_validation),
        batch_size=config["batch_size"], shuffle=False, num_workers=WORKERS,
        pin_memory=torch.cuda.is_available(), persistent_workers=WORKERS > 0,
    )


def make_loaders(config):
    # Import here so loading CLI help never downloads or loads the dataset.
    from datasets import load_dataset

    full_train = isolate_bird(
        load_dataset(config["train_dataset"], split="train"), config,
    )
    split = split_train_validation(full_train, config)
    def prepare_train(batch):
        return prepare_images(
            batch,
            image_size=config["image_size"],
            flip_probability=config.get("horizontal_flip_probability", 0.0),
            contrast_probability=config.get("contrast_change_probability", 0.0),
            contrast_strength=config.get("contrast_strength", 0.2),
            brightness_probability=config.get("brightness_change_probability", 0.0),
            brightness_strength=config.get("brightness_strength", 0.2),
            cutout_probability=config.get("cutout_probability", 0.0),
            cutout_min_fraction=config.get("cutout_min_fraction", 0.25),
            cutout_max_fraction=config.get("cutout_max_fraction", 0.30),
            random_crop_probability=config.get("random_crop_probability", 0.0),
            random_crop_scale=config.get("random_crop_scale", (0.6, 1.0)),
        )

    def prepare_validation(batch):
        return prepare_images(batch, image_size=config["image_size"])

    train = split["train"].with_transform(prepare_train)
    validation = split["test"].with_transform(prepare_validation)
    generator = torch.Generator().manual_seed(config["seed"])
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train, 
        batch_size=config["batch_size"], 
        shuffle=True,
        num_workers=WORKERS,
        pin_memory=pin_memory,
        persistent_workers=WORKERS > 0,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation, 
        batch_size=config["batch_size"],
        shuffle=False, 
        num_workers=WORKERS,
        pin_memory=pin_memory,
        persistent_workers=WORKERS > 0,
    )
    class_names = full_train.features["label"].names
    return train_loader, validation_loader, class_names


def make_test_loader(config):
    """Official test split, with the same deterministic preparation as validation."""
    from datasets import load_dataset

    test = isolate_bird(load_dataset("Multimodal-Fatima/CUB_test", split="test"), config)
    class_names = test.features["label"].names

    def prepare_test(batch):
        # All augmentation probabilities default to zero.
        return prepare_images(batch, image_size=config["image_size"])

    test = test.with_transform(prepare_test)
    loader = DataLoader(
        test, batch_size=config["batch_size"], shuffle=False,
        num_workers=WORKERS, persistent_workers=WORKERS > 0,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, class_names
