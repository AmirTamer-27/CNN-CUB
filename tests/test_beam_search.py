"""Beam search for the transformer caption decoder.

Small random decoders stand in for the trained one: the checks are about the
search itself, so the weights only need to give uneven word probabilities.
"""
import itertools
import unittest

import torch
from torch import nn

from src.captioning.models import CaptionModel, TransformerCaptionDecoder
from src.captioning.vocab import SPECIAL_TOKENS, Vocabulary

WIDTH = 16


def make_model(seed, words, max_len):
    torch.manual_seed(seed)
    vocabulary = Vocabulary(SPECIAL_TOKENS + [f"w{index}" for index in range(words)])
    decoder = TransformerCaptionDecoder(
        vocabulary_size=len(vocabulary), d_model=WIDTH, layers=1, heads=2,
        feedforward=32, max_len=max_len, pad_id=vocabulary.pad_id, dropout=0.0,
    )
    with torch.no_grad():
        decoder.output.weight.mul_(4.0)   # sharper, less uniform word probabilities
    model = CaptionModel(nn.Identity(), decoder, vocabulary).eval()
    return model, vocabulary


def regions(seed, batch, count=5):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, count, WIDTH, generator=generator)


@torch.no_grad()
def caption_log_prob(model, image_regions, ids):
    """Sum of the log-probabilities of `ids`, decoded one token at a time."""
    tokens = torch.tensor([[model.sos_id]])
    total = 0.0
    for token in ids:
        logits = model.decoder(image_regions, tokens)[:, -1]
        logits[:, model.banned_ids] = float("-inf")
        total += torch.log_softmax(logits, dim=-1)[0, token].item()
        tokens = torch.cat([tokens, torch.tensor([[token]])], dim=1)
    return total


class BeamSearchTest(unittest.TestCase):
    def test_beam_size_one_is_greedy(self):
        for seed in range(5):
            model, _ = make_model(seed, words=12, max_len=10)
            features = regions(seed, batch=6)
            greedy = model.generate(features=features, max_len=10)
            beam = model._beam_search_transformer(features, 10, beam_size=1)
            self.assertEqual(greedy, beam)

    def test_wide_beam_finds_the_best_caption(self):
        """With a beam wider than every possible caption, beam search is exhaustive."""
        max_len = 4                       # <sos> + at most 3 generated tokens
        steps = max_len - 1
        for seed in range(4):
            model, vocabulary = make_model(seed, words=2, max_len=max_len)
            word_ids = [vocabulary.stoi["w0"], vocabulary.stoi["w1"]]
            features = regions(seed, batch=3)
            for length_penalty in (0.0, 0.7, 1.0):
                found = model._beam_search_transformer(
                    features, max_len, beam_size=16, length_penalty=length_penalty,
                )
                for image in range(features.size(0)):
                    image_regions = features[image:image + 1]

                    def score(caption):
                        # Captions shorter than `steps` end with <eos>; the
                        # longest are cut, as greedy decoding cuts them.
                        ids = caption + [vocabulary.eos_id] if len(caption) < steps else caption
                        total = caption_log_prob(model, image_regions, ids)
                        return total / (len(ids) ** length_penalty)

                    every_caption = [
                        list(words)
                        for count in range(steps + 1)
                        for words in itertools.product(word_ids, repeat=count)
                    ]
                    best = max(score(caption) for caption in every_caption)
                    self.assertAlmostEqual(score(found[image]), best, places=4)

    def test_contrastive_score_is_searched_exactly(self):
        """lambda > 0: the wide beam finds the best  log p(c | photo) - lambda log p(c | generic)."""
        max_len, steps, weight = 4, 3, 0.4
        for seed in range(4):
            model, vocabulary = make_model(seed, words=2, max_len=max_len)
            word_ids = [vocabulary.stoi["w0"], vocabulary.stoi["w1"]]
            features = regions(seed, batch=3)
            generic = regions(seed + 100, batch=1)
            found = model.generate(features=features, max_len=max_len, beam_size=16,
                                   contrast_features=generic, contrast_weight=weight)
            for image in range(features.size(0)):
                def score(caption):
                    ids = caption + [vocabulary.eos_id] if len(caption) < steps else caption
                    return (caption_log_prob(model, features[image:image + 1], ids)
                            - weight * caption_log_prob(model, generic, ids))

                every_caption = [
                    list(words)
                    for count in range(steps + 1)
                    for words in itertools.product(word_ids, repeat=count)
                ]
                best = max(score(caption) for caption in every_caption)
                self.assertAlmostEqual(score(found[image]), best, places=4)

    def test_zero_contrast_is_plain_beam_search(self):
        model, _ = make_model(5, words=12, max_len=10)
        features = regions(5, batch=6)
        plain = model.generate(features=features, max_len=10, beam_size=3)
        zero = model.generate(features=features, max_len=10, beam_size=3,
                              contrast_features=regions(6, batch=1), contrast_weight=0.0)
        self.assertEqual(plain, zero)

    def test_batched_equals_one_image_at_a_time(self):
        model, _ = make_model(7, words=12, max_len=10)
        features = regions(7, batch=5)
        together = model.generate(features=features, max_len=10, beam_size=3,
                                  length_penalty=0.5)
        alone = [
            model.generate(features=features[index:index + 1], max_len=10,
                           beam_size=3, length_penalty=0.5)[0]
            for index in range(features.size(0))
        ]
        self.assertEqual(together, alone)

    def test_captions_are_well_formed(self):
        model, vocabulary = make_model(3, words=12, max_len=10)
        captions = model.generate(features=regions(3, batch=8), max_len=10, beam_size=4)
        forbidden = set(vocabulary.banned_ids) | {vocabulary.eos_id}
        for caption in captions:
            self.assertLessEqual(len(caption), 9)
            self.assertFalse(forbidden & set(caption))

    def test_lstm_decoder_refuses_beam_search(self):
        from src.captioning.models import LSTMDecoder

        vocabulary = Vocabulary(SPECIAL_TOKENS + ["w0", "w1"])
        decoder = LSTMDecoder(len(vocabulary), embedding_size=8, hidden_size=8, feature_size=8)
        model = CaptionModel(nn.Identity(), decoder, vocabulary).eval()
        with self.assertRaises(NotImplementedError):
            model.generate(features=torch.randn(2, 8), beam_size=3)


if __name__ == "__main__":
    unittest.main()
