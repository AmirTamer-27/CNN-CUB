"""Caption metrics and the collapse diagnostics.

BLEU, ROUGE-L and CIDEr each compare one generated caption against that image's
ten human captions. On CUB they are easy to overstate: the references are
heavily templated ("this bird has wings that are brown and has a long bill"),
so a single constant caption can reach BLEU-4 near 0.6 and ROUGE-L above 0.7 --
higher than published COCO state of the art -- while describing nothing.

That is why `distinct_captions` and `top_caption_share` are reported next to
them. Every standard metric scores one image at a time and then averages, so
none of them can see that the same sentence was emitted for every image. These
two look across predictions and are the only numbers that expose it.
"""
import contextlib
import io
from collections import Counter

import torch

METRIC_KEYS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr"]


def caption_metrics(references, predictions):
    """references/predictions: {image_id: [caption_string, ...]}.

    `predictions` holds exactly one caption per image; `references` holds the
    ten human captions. pycocoevalcap prints length diagnostics to stdout, so
    the call is wrapped to keep training logs readable.
    """
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    with contextlib.redirect_stdout(io.StringIO()):
        bleu, _ = Bleu(4).compute_score(references, predictions)
        rouge, _ = Rouge().compute_score(references, predictions)
        cider, _ = Cider().compute_score(references, predictions)

    metrics = {
        "BLEU-1": float(bleu[0]),
        "BLEU-2": float(bleu[1]),
        "BLEU-3": float(bleu[2]),
        "BLEU-4": float(bleu[3]),
        "ROUGE-L": float(rouge),
        "CIDEr": float(cider),
    }
    metrics.update(collapse_metrics(predictions))
    return metrics


def collapse_metrics(predictions):
    """How much the model repeats itself. Not standard; essential here.

    distinct_captions  - number of different caption strings produced
    distinct_fraction  - that count divided by the number of images
    top_caption_share  - fraction of images given the single most common caption
    mean_length        - mean caption length in words
    """
    strings = [captions[0] for captions in predictions.values()]
    total = max(len(strings), 1)
    counter = Counter(strings)
    _, top_count = counter.most_common(1)[0] if counter else ("", 0)
    return {
        "distinct_captions": len(counter),
        "distinct_fraction": len(counter) / total,
        "top_caption_share": top_count / total,
        "mean_length": sum(len(s.split()) for s in strings) / total,
        "images": total,
    }


def most_common_captions(predictions, limit=5):
    """The captions the model reuses most, with their counts."""
    counter = Counter(captions[0] for captions in predictions.values())
    return counter.most_common(limit)


def evaluate_predictions_summary(predictions, references):
    """CSV text pairing each generated caption with its first reference."""
    import csv
    import io as text_io

    buffer = text_io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["index", "prediction", "reference_1"])
    for index in sorted(predictions):
        reference = references[index][0] if references[index] else ""
        writer.writerow([index, predictions[index][0], reference])
    return buffer.getvalue()


def format_metrics(metrics):
    """One compact line for the epoch log."""
    return (
        f"B1 {metrics['BLEU-1']:.3f} B4 {metrics['BLEU-4']:.3f} "
        f"R-L {metrics['ROUGE-L']:.3f} CIDEr {metrics['CIDEr']:.3f} | "
        f"distinct {metrics['distinct_captions']}/{metrics['images']} "
        f"top {metrics['top_caption_share']:.1%} "
        f"len {metrics['mean_length']:.1f}"
    )


@torch.no_grad()
def image_dependence_check(model, loader, vocabulary, device, max_len=30):
    """Does the caption change when the image changes?

    Decodes one real batch, then the same batch replaced by random noise. If
    the two sets of captions are identical the decoder is ignoring the encoder
    entirely, which no caption metric will tell you.
    """
    model.eval()
    images, _, _ = next(iter(loader))
    images = images.to(device)
    real = model.generate(images=images, max_len=max_len)
    noise = model.generate(images=torch.randn_like(images), max_len=max_len)

    real_text = [vocabulary.decode(sequence) for sequence in real]
    noise_text = [vocabulary.decode(sequence) for sequence in noise]
    identical = sum(a == b for a, b in zip(real_text, noise_text))

    features = model.encoder(images)
    report = {
        "noise_identical_fraction": identical / max(len(real_text), 1),
        "feature_std_across_images": float(features.std(dim=0).mean()),
        "distinct_real_captions": len(set(real_text)),
        "batch": len(real_text),
    }
    print(
        f"image dependence | identical to noise: {report['noise_identical_fraction']:.1%}"
        f" | feature std across images: {report['feature_std_across_images']:.4f}"
        f" | distinct in batch: {report['distinct_real_captions']}/{report['batch']}"
    )
    for real_caption, noise_caption in list(zip(real_text, noise_text))[:3]:
        print(f"  real : {real_caption}")
        print(f"  noise: {noise_caption}")
    return report
