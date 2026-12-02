"""Caption tokenization and the word index built from the training split only.

Each CUB row holds ten descriptions separated by newlines. The vocabulary is
counted over training captions only, so validation and test words that were
never seen become <unk>. Building it from all splits would leak.
"""
import re
from collections import Counter

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, SOS, EOS, UNK]

_WORD_PATTERN = re.compile(r"[^a-z0-9\s']")


def split_captions(description):
    """Turn one dataset row's description field into its separate captions."""
    return [line.strip() for line in description.split("\n") if line.strip()]


def make_tokenizer(backend="spacy", remove_stop_words=False):
    """Return a tokenize(text) -> [token] function.

    backend "spacy" uses a blank English pipeline (tokenizer only, no tagger or
    parser, so it stays fast). backend "regex" needs no extra dependency.
    Stop-word removal is off by default: the decoder has to generate the same
    words the references contain, and the metrics compare against those
    references, so dropping "a"/"with"/"the" lowers every score.
    """
    if backend == "spacy":
        import spacy

        pipeline = spacy.blank("en")
        stop_words = pipeline.Defaults.stop_words if remove_stop_words else set()

        def tokenize(text):
            tokens = [
                token.text.lower()
                for token in pipeline.tokenizer(text.strip())
                if not token.is_space and not token.is_punct
            ]
            return [token for token in tokens if token not in stop_words]

    elif backend == "regex":
        stop_words = set()

        def tokenize(text):
            cleaned = _WORD_PATTERN.sub(" ", text.lower().strip())
            return [token for token in cleaned.split() if token not in stop_words]

    else:
        raise ValueError(f"Unknown tokenizer backend: {backend}")

    return tokenize


class Vocabulary:
    """Two-way word index: itos[i] is a word, stoi[word] is an index."""

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {word: index for index, word in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.sos_id = self.stoi[SOS]
        self.eos_id = self.stoi[EOS]
        self.unk_id = self.stoi[UNK]
        # Tokens the decoder must never emit as caption words.
        self.banned_ids = [self.pad_id, self.sos_id, self.unk_id]

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, descriptions, tokenize, min_frequency=3):
        """Count words across every training caption and keep the frequent ones."""
        counter = Counter()
        for description in descriptions:
            for caption in split_captions(description):
                counter.update(tokenize(caption))
        frequent = [
            word for word, count in counter.most_common()
            if count >= min_frequency and word not in SPECIAL_TOKENS
        ]
        return cls(SPECIAL_TOKENS + frequent), counter

    def encode(self, tokens, max_len):
        """<sos> + tokens (truncated) + <eos>, so <eos> is always present."""
        ids = [self.sos_id] + [self.stoi.get(token, self.unk_id) for token in tokens]
        return ids[: max_len - 1] + [self.eos_id]

    def decode(self, ids):
        """Token ids back to a string, dropping specials."""
        words = []
        for token_id in ids:
            word = self.itos[token_id]
            if word == EOS:
                break
            if word not in SPECIAL_TOKENS:
                words.append(word)
        return " ".join(words)

    def unknown_rate(self, descriptions, tokenize):
        """Share of tokens that would become <unk>. Useful on validation."""
        total = unknown = 0
        for description in descriptions:
            for caption in split_captions(description):
                for token in tokenize(caption):
                    total += 1
                    unknown += token not in self.stoi
        return unknown / total if total else 0.0
