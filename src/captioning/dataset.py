"""Caption data: splits, the Dataset, and the DataLoaders.

One row per image. Training samples a random one of the image's ten captions
each time the row is drawn, which acts as caption-level augmentation and lets
the model see all ten over many epochs. Validation and test always take the
first caption so the teacher-forced loss is deterministic; all ten stay
available as `references` for the generation metrics.

With `caption_selection: consensus` training samples only from each image's
top-k captions by leave-one-out CIDEr (see consensus.py) instead of all ten.
Evaluation is identical either way.

The split is by IMAGE, never by (image, caption) pair. Splitting by pair would
put the same photo in train and validation and leak.
"""
import io
import random
from functools import partial

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.captioning.vocab import Vocabulary, make_tokenizer, split_captions
from src.data.dataset import isolate_bird, split_train_validation
from src.data.transforms import prepare_images

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def image_to_bytes(value):
    """Hugging Face image columns arrive as {'bytes': ..., 'path': ...}."""
    if isinstance(value, dict) and value.get("bytes") is not None:
        return value["bytes"]
    return value


def build_transforms(config, training):
    """Match src.data.transforms.prepare_images so the frozen encoder sees identical inputs."""
    image_size = config["image_size"]
    if not training or not config.get("augment", True):
        def transform(image):
            return prepare_images(
                {"image": [image], "label": [0]},
                image_size=image_size,
            )["image"][0]

        return transform

    crop_scale = tuple(config.get("random_crop_scale", (0.6, 1.0)))

    def transform(image):
        return prepare_images(
            {"image": [image], "label": [0]},
            image_size=image_size,
            flip_probability=config.get("horizontal_flip_probability", 0.0),
            contrast_probability=config.get("contrast_change_probability", 0.0),
            contrast_strength=config.get("contrast_strength", 0.2),
            brightness_probability=config.get("brightness_change_probability", 0.0),
            brightness_strength=config.get("brightness_strength", 0.2),
            cutout_probability=config.get("cutout_probability", 0.0),
            cutout_min_fraction=config.get("cutout_min_fraction", 0.25),
            cutout_max_fraction=config.get("cutout_max_fraction", 0.30),
            random_crop_probability=config.get("random_crop_probability", 0.0),
            random_crop_scale=crop_scale,
        )["image"][0]

    return transform


class CUBCaptionDataset(Dataset):
    """Returns (image_tensor, caption_ids, row_index)."""

    def __init__(self, frame, vocabulary, tokenize, image_transform,
                 max_len=30, training=True):
        self.frame = frame.reset_index(drop=True)
        self.vocabulary = vocabulary
        self.image_transform = image_transform
        self.max_len = max_len
        self.training = training

        # Tokenize once at construction, not per epoch.
        token_lists = [
            [tokenize(caption) for caption in split_captions(description)]
            for description in self.frame["description"]
        ]
        self.captions = [
            [vocabulary.encode(tokens, max_len) for tokens in row]
            for row in token_lists
        ]
        # Tokenized reference strings for BLEU / ROUGE-L / CIDEr.
        self.references = [
            [" ".join(tokens) for tokens in row] for row in token_lists
        ]
        # Which of an image's captions training may draw. Default: all of them.
        self.caption_pools = [list(range(len(row))) for row in self.captions]

    def set_caption_pools(self, pools):
        """Restrict training draws to these caption indices per image."""
        if len(pools) != len(self.captions):
            raise ValueError("One pool per image is required.")
        for pool, row in zip(pools, self.captions):
            if not pool or any(index >= len(row) for index in pool):
                raise ValueError("Every pool needs at least one valid caption index.")
        self.caption_pools = [list(pool) for pool in pools]

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        raw = self.frame.iloc[index]["image"]
        if isinstance(raw, Image.Image):
            image = raw.convert("RGB")
        else:
            image = Image.open(io.BytesIO(image_to_bytes(raw))).convert("RGB")
        image = self.image_transform(image)
        if self.training:
            caption = self.captions[index][random.choice(self.caption_pools[index])]
        else:
            caption = self.captions[index][0]
        return image, torch.tensor(caption), index


def collate_captions(batch, pad_id):
    images, captions, indices = zip(*batch)
    captions = torch.nn.utils.rnn.pad_sequence(
        captions, batch_first=True, padding_value=pad_id,
    )
    return torch.stack(images), captions, torch.tensor(indices)


def make_caption_loaders(config, select_captions=True):
    """Load CUB, crop birds, split identically to the encoder, and return loaders.

    Returns a dict with train/validation/test loaders and datasets, the
    vocabulary, and the token counter for inspection.

    select_captions=False skips the consensus scoring (a few minutes); the
    test and diagnose commands do not train, so they pass it.
    """
    from datasets import load_dataset

    raw_train = isolate_bird(
        load_dataset(config["train_dataset"], split="train"), config,
    )
    raw_test = isolate_bird(
        load_dataset(config["test_dataset"], split="test"), config,
    )
    split = split_train_validation(raw_train, config)

    frames = {
        "train": split["train"].to_pandas().reset_index(drop=True),
        "validation": split["test"].to_pandas().reset_index(drop=True),
        "test": raw_test.to_pandas().reset_index(drop=True),
    }
    for frame in frames.values():
        frame["image"] = frame["image"].apply(image_to_bytes)

    tokenize = make_tokenizer(
        config.get("tokenizer", "spacy"),
        config.get("remove_stop_words", False),
    )
    vocabulary, counter = Vocabulary.build(
        frames["train"]["description"],
        tokenize,
        config.get("min_word_frequency", 3),
    )

    datasets = {
        name: CUBCaptionDataset(
            frames[name], vocabulary, tokenize,
            build_transforms(config, training=(name == "train")),
            max_len=config["max_caption_length"],
            training=(name == "train"),
        )
        for name in frames
    }

    selection = config.get("caption_selection", "random")
    if selection not in ("random", "consensus"):
        raise ValueError(
            f"caption_selection must be 'random' or 'consensus', got {selection!r}"
        )
    if selection == "consensus" and select_captions:
        from src.captioning.consensus import (
            format_selection_report, leave_one_out_scores, top_k_pools,
        )

        rows = datasets["train"].references
        scores = leave_one_out_scores(rows)
        pools = top_k_pools(scores, config.get("consensus_top_k", 3))
        datasets["train"].set_caption_pools(pools)
        print(format_selection_report(rows, scores, pools))

    collate = partial(collate_captions, pad_id=vocabulary.pad_id)
    workers = config.get("dataloader_workers", 2)
    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=config["batch_size"], shuffle=True,
            collate_fn=collate, num_workers=workers, pin_memory=True,
            drop_last=True,
        ),
        "validation": DataLoader(
            datasets["validation"], batch_size=config["batch_size"], shuffle=False,
            collate_fn=collate, num_workers=workers, pin_memory=True,
        ),
        "test": DataLoader(
            datasets["test"], batch_size=config["batch_size"], shuffle=False,
            collate_fn=collate, num_workers=workers, pin_memory=True,
        ),
    }

    unknown_rate = vocabulary.unknown_rate(
        frames["validation"]["description"], tokenize,
    )
    print(
        f"train {len(datasets['train'])} | "
        f"validation {len(datasets['validation'])} | "
        f"test {len(datasets['test'])} | "
        f"vocabulary {len(vocabulary)} | "
        f"validation <unk> rate {unknown_rate:.3%}"
    )

    return {
        "loaders": loaders,
        "datasets": datasets,
        "vocabulary": vocabulary,
        "tokenize": tokenize,
        "token_counter": counter,
        "unknown_rate": unknown_rate,
    }