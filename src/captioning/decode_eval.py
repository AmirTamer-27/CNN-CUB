"""Compare decoding settings (greedy vs. beam search) for one trained captioner.

    python -m src.captioning.decode_eval --weights PATH.pth --split validation \
        --beam-sizes 1 2 3 5 --length-penalties 0 0.5 1

Choose the setting on validation, then run --split test once with that setting
only. The model is not retrained: the weights stay exactly as selected, so any
change in the scores comes from decoding alone.

The encoder runs once per split and its region features are reused for every
setting. Next to BLEU / ROUGE-L / CIDEr the table keeps the collapse diagnostics
(distinct captions, top share), and --noise-check repeats the identical-to-noise
test on every image of the split instead of one 64-image batch.

Nothing is logged to MLflow. Results go to outputs/decoding/.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from src.captioning.dataset import make_caption_loaders
from src.captioning.metrics import caption_metrics, most_common_captions
from src.captioning.models import create_caption_model


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint_model(weights_path, batch_size, device):
    """Rebuild the trained model and its data exactly as the checkpoint describes."""
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["config"])
    config["batch_size"] = batch_size
    # The loaders' transforms are local functions, which only forked workers
    # can receive; on macOS and Windows load in the main process.
    if torch.multiprocessing.get_all_start_methods()[0] != "fork":
        config["dataloader_workers"] = 0

    data = make_caption_loaders(config, select_captions=False)
    vocabulary = data["vocabulary"]
    if list(checkpoint["vocabulary"]) != vocabulary.itos:
        raise ValueError(
            "Rebuilt vocabulary differs from the one saved in the checkpoint. "
            "Check seed, validation_fraction, tokenizer and min_word_frequency."
        )
    model = create_caption_model(config, vocabulary)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    print(
        f"Loaded {weights_path} (epoch {checkpoint.get('epoch')}, "
        f"{checkpoint.get('select_metric')} {checkpoint.get('select_score')})"
    )
    return model, data, config


@torch.no_grad()
def encode_split(model, loader, device, noise_seed=None):
    """Region features of every image, plus those of random noise if asked."""
    generator = torch.Generator().manual_seed(noise_seed) if noise_seed is not None else None
    features, noise_features, indices = [], [], []
    for images, _, batch_indices in tqdm(loader, desc="Encoding"):
        images = images.to(device)
        features.append(model.encoder(images).cpu())
        if generator is not None:
            noise = torch.randn(images.shape, generator=generator).to(device)
            noise_features.append(model.encoder(noise).cpu())
        indices.extend(batch_indices.tolist())
    noise_features = torch.cat(noise_features) if noise_features else None
    return torch.cat(features), noise_features, indices


@torch.no_grad()
def generic_bird(model, data, config, device, batch_size):
    """Mean region features of the training images: the 'generic bird'.

    Training images only (no validation or test information), prepared the
    way evaluation prepares them, without augmentation.
    """
    from torch.utils.data import DataLoader

    from src.captioning.dataset import build_transforms, collate_captions

    train = data["datasets"]["train"]
    augmented = train.image_transform
    train.image_transform = build_transforms(config, training=False)
    loader = DataLoader(
        train, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=lambda batch: collate_captions(batch, data["vocabulary"].pad_id),
    )
    total, count = None, 0
    try:
        for images, _, _ in tqdm(loader, desc="Generic bird"):
            features = model.encoder(images.to(device)).sum(dim=0)
            total = features if total is None else total + features
            count += images.size(0)
    finally:
        train.image_transform = augmented
    return (total / count).unsqueeze(0).cpu()            # [1, regions, width]


@torch.no_grad()
def decode(model, features, indices, vocabulary, device, batch_size, max_len,
           beam_size, length_penalty, contrast_features=None, contrast_weight=0.0):
    captions = {}
    for start in range(0, len(indices), batch_size):
        chunk = features[start:start + batch_size].to(device)
        sequences = model.generate(
            features=chunk, max_len=max_len,
            beam_size=beam_size, length_penalty=length_penalty,
            contrast_features=contrast_features, contrast_weight=contrast_weight,
        )
        for index, sequence in zip(indices[start:start + batch_size], sequences):
            captions[index] = [vocabulary.decode(sequence)]
    return captions


def setting_name(beam_size, length_penalty, contrast_weight=0.0):
    name = "greedy" if beam_size == 1 else f"beam {beam_size}, length penalty {length_penalty:g}"
    if contrast_weight > 0:
        name += f", contrast {contrast_weight:g}"
    return name


def markdown_table(rows, split):
    lines = [
        f"| Decoding ({split}) | CIDEr | BLEU-1 | BLEU-4 | ROUGE-L | Distinct | Top share "
        f"| Mean length | Identical to noise |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        noise = row.get("noise_identical_fraction")
        lines.append(
            f"| {row['setting']} | {row['CIDEr']:.3f} | {row['BLEU-1']:.3f} "
            f"| {row['BLEU-4']:.3f} | {row['ROUGE-L']:.3f} "
            f"| {row['distinct_captions']} ({row['distinct_fraction']:.1%}) "
            f"| {row['top_caption_share']:.1%} | {row['mean_length']:.1f} "
            f"| {'-' if noise is None else f'{noise:.1%}'} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", required=True, help="captioning checkpoint (.pth)")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--beam-sizes", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--length-penalties", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--contrast-weights", type=float, nargs="+", default=[0.0],
                        help="lambda of the image-contrastive score; 0 = off")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--noise-check", action="store_true",
                        help="also decode random noise for every image (identical-to-noise share)")
    parser.add_argument("--output-dir", default="outputs/decoding")
    parser.add_argument("--tag", default="", help="suffix for the output file names")
    arguments = parser.parse_args()

    torch.manual_seed(42)
    device = pick_device()
    print(f"Device: {device}")
    model, data, config = load_checkpoint_model(arguments.weights, arguments.batch_size, device)
    vocabulary = data["vocabulary"]
    dataset = data["datasets"][arguments.split]
    max_len = config["max_caption_length"]

    features, noise_features, indices = encode_split(
        model, data["loaders"][arguments.split], device,
        noise_seed=0 if arguments.noise_check else None,
    )
    references = {index: dataset.references[index] for index in indices}
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contrast_features = None
    if any(weight > 0 for weight in arguments.contrast_weights):
        contrast_features = generic_bird(model, data, config, device, arguments.batch_size)
        # Saved for single-photo inference: src.inference.caption --generic-bird
        generic_path = output_dir / f"generic_bird_{Path(arguments.weights).stem}.pt"
        torch.save(contrast_features, generic_path)
        print(f"Generic-bird regions saved to {generic_path}")

    settings = []
    for beam_size in sorted(set(arguments.beam_sizes)):
        penalties = [0.0] if beam_size == 1 else arguments.length_penalties
        for weight in sorted(set(arguments.contrast_weights)):
            settings.extend((beam_size, penalty, weight) for penalty in penalties)

    rows, all_predictions = [], {}
    for beam_size, length_penalty, contrast_weight in settings:
        name = setting_name(beam_size, length_penalty, contrast_weight)
        started = time.time()
        decoding = dict(beam_size=beam_size, length_penalty=length_penalty,
                        contrast_features=contrast_features, contrast_weight=contrast_weight)
        predictions = decode(model, features, indices, vocabulary, device,
                             arguments.batch_size, max_len, **decoding)
        row = {"setting": name, "beam_size": beam_size, "length_penalty": length_penalty,
               "contrast_weight": contrast_weight}
        row.update(caption_metrics(references, predictions))
        if noise_features is not None:
            noise_predictions = decode(model, noise_features, indices, vocabulary, device,
                                       arguments.batch_size, max_len, **decoding)
            same = sum(predictions[index] == noise_predictions[index] for index in indices)
            row["noise_identical_fraction"] = same / len(indices)
        row["seconds"] = round(time.time() - started, 1)
        row["most_common"] = most_common_captions(predictions, 3)
        rows.append(row)
        all_predictions[name] = {str(index): predictions[index][0] for index in indices}
        print(
            f"{name:32s} CIDEr {row['CIDEr']:.3f} | BLEU-4 {row['BLEU-4']:.3f} | "
            f"distinct {row['distinct_captions']}/{row['images']} | "
            f"top {row['top_caption_share']:.1%} | len {row['mean_length']:.1f}"
            + (f" | noise {row['noise_identical_fraction']:.1%}"
               if "noise_identical_fraction" in row else "")
            + f" | {row['seconds']}s"
        )

    stem = f"{arguments.split}_{Path(arguments.weights).stem}"
    if arguments.tag:
        stem += f"_{arguments.tag}"
    table = markdown_table(rows, arguments.split)
    (output_dir / f"{stem}.md").write_text(table + "\n", encoding="utf-8")
    with open(output_dir / f"{stem}.json", "w", encoding="utf-8") as handle:
        json.dump({"weights": os.path.abspath(arguments.weights), "split": arguments.split,
                   "results": rows}, handle, indent=2)
    with open(output_dir / f"{stem}_captions.json", "w", encoding="utf-8") as handle:
        json.dump(all_predictions, handle, indent=1)
    print("\n" + table)
    print(f"\nSaved to {output_dir}/{stem}.*")


if __name__ == "__main__":
    main()
