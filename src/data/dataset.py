"""Load the training source and create a repeatable validation split."""
import torch
from torch.utils.data import DataLoader
from src.data.transforms import prepare_images
from src.data.bounding_boxes import crop_dataset
from src.data.segmentation import segment_dataset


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


def make_loaders(config):
    # Import here so loading CLI help never downloads or loads the dataset.
    from datasets import load_dataset

    full_train = isolate_bird(
        load_dataset(config["train_dataset"], split="train"), config,
    )
    split = full_train.train_test_split(
        test_size=config["validation_fraction"],
        stratify_by_column="label",
        seed=config["seed"],
    )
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
        num_workers=2,
        pin_memory=pin_memory,
        persistent_workers=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation, 
        batch_size=config["batch_size"],
        shuffle=False, 
        num_workers=2,
        pin_memory=pin_memory,
        persistent_workers=True,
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
        num_workers=2, persistent_workers=True,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, class_names
