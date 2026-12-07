"""Consensus caption selection: train on the captions the other nine agree with.

Each training image has ten human captions that do not agree with each other.
Sampling one at random every time teaches the decoder the *mix* of styles, and
the mix leaves the opening words close to a tie. Greedy decoding then flips
between styles from one epoch to the next with almost no change in loss, and
CIDEr swings between ~0.38 and ~0.56 with it.

This module scores every training caption against the other nine of the same
image (leave-one-out CIDEr, the metric we are chasing) and keeps the top-k per
image. The dataset then samples only from those. Validation and test are not
touched: they still score against all ten references.

Only training captions are used, so nothing leaks from validation or test.
"""
import contextlib
import io
from collections import Counter


def leave_one_out_scores(reference_rows):
    """CIDEr of every caption against the other captions of its own image.

    reference_rows: list over images of lists of tokenized caption strings.
    Returns a list over images of lists of floats, same shape as the input.

    One image with n captions becomes n scoring items: caption j is the
    hypothesis and the other n-1 are its references. Every item of every
    image goes through a single Cider call, so the document frequencies are
    shared and the scores of one image are directly comparable with each
    other (which is all selection needs).
    """
    from pycocoevalcap.cider.cider import Cider

    references, hypotheses, order = {}, {}, []
    for image_index, captions in enumerate(reference_rows):
        for caption_index, caption in enumerate(captions):
            key = f"{image_index}_{caption_index}"
            others = captions[:caption_index] + captions[caption_index + 1:]
            if not others:
                # A single caption has nobody to agree with; score it zero.
                others = [caption]
            references[key] = others
            hypotheses[key] = [caption]
            order.append((image_index, caption_index, key))

    with contextlib.redirect_stdout(io.StringIO()):
        _, per_item = Cider().compute_score(references, hypotheses)

    # compute_score returns scores in the iteration order of `references`,
    # which is the insertion order of `order`.
    scores = [[0.0] * len(captions) for captions in reference_rows]
    for (image_index, caption_index, _), value in zip(order, per_item):
        scores[image_index][caption_index] = float(value)
    return scores


def top_k_pools(scores, top_k):
    """Indices of the top_k highest scoring captions of each image.

    Ties keep the earlier caption, so the result is deterministic.
    """
    if top_k < 1:
        raise ValueError(f"consensus_top_k must be at least 1, got {top_k}")
    pools = []
    for row in scores:
        ranked = sorted(range(len(row)), key=lambda index: (-row[index], index))
        pools.append(sorted(ranked[:top_k]))
    return pools


def opening_shares(reference_rows, pools=None, words=4, top=5):
    """Most common opening phrases and their share of the captions.

    With pools=None every caption is counted; otherwise only the pooled ones.
    This is the style mix: for CUB it separates "this bird has wings ..."
    from "this bird has a ..." openings.
    """
    counter = Counter()
    total = 0
    for image_index, captions in enumerate(reference_rows):
        indices = range(len(captions)) if pools is None else pools[image_index]
        for caption_index in indices:
            tokens = captions[caption_index].split()
            counter[" ".join(tokens[:words])] += 1
            total += 1
    return [(phrase, count / max(total, 1)) for phrase, count in counter.most_common(top)], total


def format_selection_report(reference_rows, scores, pools, words=4, top=5):
    """Human-readable before/after comparison of the style mix."""
    selected = sum(len(pool) for pool in pools)
    everything = sum(len(captions) for captions in reference_rows)
    mean_all = sum(sum(row) for row in scores) / max(everything, 1)
    mean_kept = sum(row[index] for row, pool in zip(scores, pools) for index in pool) / max(selected, 1)

    lines = [
        f"consensus selection | images {len(reference_rows)} | "
        f"captions kept {selected}/{everything} | "
        f"mean consensus CIDEr {mean_all:.3f} -> {mean_kept:.3f}",
    ]
    before, _ = opening_shares(reference_rows, None, words, top)
    after, _ = opening_shares(reference_rows, pools, words, top)
    lines.append(f"  opening {words} words, all captions:")
    lines += [f"    {share:6.1%}  {phrase}" for phrase, share in before]
    lines.append(f"  opening {words} words, kept captions:")
    lines += [f"    {share:6.1%}  {phrase}" for phrase, share in after]
    return "\n".join(lines)
