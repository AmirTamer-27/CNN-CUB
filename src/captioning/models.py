"""Encoder, decoder and the combined captioning model.

The encoder reuses the project's existing classification backbones unchanged,
so a checkpoint trained by `python -m src.cli train` loads into it directly
(the 200-way `fc` is simply left unused). Warm-starting from a classifier is
the single most effective change available: a from-scratch CNN receives only
the indirect "did this help predict the next word" signal, and in practice the
decoder learns the caption prior before the encoder learns to see, after which
almost no gradient reaches the encoder at all.

The image feature is concatenated to the word embedding at EVERY timestep, not
only used as the initial hidden state. Conditioning through h0 alone decays
within a few steps and reliably collapses to one caption for every image.
"""
import inspect

import torch
from torch import nn

from src.models.bird_cnn import BirdCNN
from src.models.bird_cnn_delayed_pooling import BirdCNNDelayedPooling
from src.models.bird_cnn_multidepth import BirdCNNMultiDepth
from src.models.bird_cnn_residual import BirdResidualCNN

SCRATCH_BACKBONES = {
    "bird_cnn": BirdCNN,
    "bird_cnn_delayed_pooling": BirdCNNDelayedPooling,
    "bird_cnn_multidepth": BirdCNNMultiDepth,
    "bird_cnn_residual": BirdResidualCNN,
}


class CaptionEncoder(nn.Module):
    """Image -> a single feature vector of size `feature_size`.

    For the project's own backbones the classifier head is replaced by
    nn.Identity and the backbone's own forward() is called, so each model keeps
    its real structure (the residual stem, the multi-depth concatenation, the
    exact dropout placement) instead of this file guessing at it.
    """

    def __init__(self, backbone="bird_cnn_delayed_pooling", feature_size=512,
                 dropout=0.2, dropout2d=0.0, num_classes=200,
                 trainable=True, pretrained_imagenet=False):
        super().__init__()
        self.backbone_name = backbone

        if backbone in SCRATCH_BACKBONES:
            builder = SCRATCH_BACKBONES[backbone]
            # Only the delayed-pooling model accepts dropout2d.
            arguments = {"num_classes": num_classes, "dropout": dropout}
            if "dropout2d" in inspect.signature(builder.__init__).parameters:
                arguments["dropout2d"] = dropout2d
            self.backbone = builder(**arguments)
            self.kind = "scratch"
            channels = self.backbone.fc.in_features
            # The 200-way head is not used for captioning.
            self.backbone.fc = nn.Identity()
        elif backbone in ("resnet18", "resnet50"):
            from torchvision import models

            builder = getattr(models, backbone)
            weights = "DEFAULT" if pretrained_imagenet else None
            net = builder(weights=weights)
            channels = net.fc.in_features
            self.backbone = nn.Sequential(*list(net.children())[:-1])
            self.kind = "torchvision"
        else:
            raise ValueError(f"Unknown encoder backbone: {backbone}")

        self.trainable = trainable
        if not trainable:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

        self.dropout = nn.Dropout(p=dropout)
        self.projection = nn.Linear(channels, feature_size)
        self.norm = nn.BatchNorm1d(feature_size)

    def load_classifier_weights(self, state_dict, strict=False):
        """Warm start from a classification checkpoint written by src/cli.py.

        `fc.weight` / `fc.bias` are reported as unexpected because the head was
        replaced by Identity; every convolutional block should load normally.
        Raises if nothing actually matched, since `strict=False` would otherwise
        leave the encoder randomly initialised and report success.
        """
        if self.kind != "scratch":
            raise ValueError("Classifier warm start applies to the project backbones only")

        expected = set(self.backbone.state_dict().keys())
        incoming = set(state_dict.keys())
        matched = expected & incoming
        if not matched:
            raise ValueError(
                f"No parameter names in the checkpoint match "
                f"{self.backbone_name}. The checkpoint was probably trained with "
                f"a different architecture. Checkpoint keys start with "
                f"{sorted(incoming)[:5]}; this encoder expects "
                f"{sorted(expected)[:5]}."
            )

        result = self.backbone.load_state_dict(state_dict, strict=strict)
        loaded = len(matched)
        print(f"encoder warm start | loaded {loaded}/{len(expected)} tensors")
        if result.missing_keys:
            print(f"encoder warm start | missing: {list(result.missing_keys)}")
        if result.unexpected_keys:
            print(f"encoder warm start | unexpected: {list(result.unexpected_keys)}")
        if loaded < 0.8 * len(expected):
            print(
                "WARNING: most of the encoder did not load. Check that `encoder` "
                "matches the classification run's `model`."
            )
        return result

    def forward(self, images):
        if not self.trainable:
            self.backbone.eval()  # hold the BatchNorm statistics still
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            features = self.backbone(images)
            if features.dim() > 2:
                features = features.flatten(1)
        return self.norm(self.projection(self.dropout(features)))


class LSTMDecoder(nn.Module):
    """Word-level LSTM conditioned on the image feature at every timestep."""

    def __init__(self, vocabulary_size, embedding_size=256, hidden_size=512,
                 feature_size=512, layers=1, pad_id=0, dropout=0.3):
        super().__init__()
        self.layers = layers
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            embedding_size + feature_size, hidden_size, layers,
            batch_first=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.initial_hidden = nn.Linear(feature_size, hidden_size * layers)
        self.initial_cell = nn.Linear(feature_size, hidden_size * layers)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, vocabulary_size)

    def initial_state(self, features):
        batch = features.size(0)
        hidden = torch.tanh(self.initial_hidden(features))
        cell = torch.tanh(self.initial_cell(features))
        shape = (batch, self.layers, self.hidden_size)
        return (hidden.view(shape).transpose(0, 1).contiguous(),
                cell.view(shape).transpose(0, 1).contiguous())

    def forward(self, features, caption_inputs):
        embedded = self.embedding(caption_inputs)
        repeated = features.unsqueeze(1).expand(-1, embedded.size(1), -1)
        inputs = self.dropout(torch.cat([embedded, repeated], dim=-1))
        outputs, _ = self.lstm(inputs, self.initial_state(features))
        return self.output(self.dropout(outputs))


class CaptionModel(nn.Module):
    """Teacher forcing in forward(); free-running decoding in generate()."""

    def __init__(self, encoder, decoder, vocabulary):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sos_id = vocabulary.sos_id
        self.eos_id = vocabulary.eos_id
        self.register_buffer(
            "banned_ids", torch.tensor(vocabulary.banned_ids), persistent=False,
        )

    def forward(self, images, caption_inputs):
        return self.decoder(self.encoder(images), caption_inputs)

    @torch.no_grad()
    def generate(self, images=None, features=None, max_len=30, beam_size=1):
        """Greedy (beam_size=1) decoding. Pass `features` to reuse the encoder."""
        if features is None:
            features = self.encoder(images)
        if beam_size > 1:
            return [self._beam_search(features[i:i + 1], max_len, beam_size)
                    for i in range(features.size(0))]

        state = self.decoder.initial_state(features)
        batch = features.size(0)
        token = torch.full((batch, 1), self.sos_id, device=features.device, dtype=torch.long)
        finished = torch.zeros(batch, dtype=torch.bool, device=features.device)
        sequences = [[] for _ in range(batch)]

        for _ in range(max_len):
            step_input = torch.cat([self.decoder.embedding(token), features.unsqueeze(1)], dim=-1)
            output, state = self.decoder.lstm(step_input, state)
            logits = self.decoder.output(output[:, -1])
            logits[:, self.banned_ids] = float("-inf")
            token = logits.argmax(dim=-1, keepdim=True)
            for row in range(batch):
                if finished[row]:
                    continue
                chosen = token[row, 0].item()
                if chosen == self.eos_id:
                    finished[row] = True
                else:
                    sequences[row].append(chosen)
            if bool(finished.all()):
                break
        return sequences

    def _beam_search(self, features, max_len, beam_size):
        """Beam search for one image. Scores are length-normalised log-probs."""
        state = self.decoder.initial_state(features)
        beams = [([], 0.0, state, False)]
        for _ in range(max_len):
            if all(done for _, _, _, done in beams):
                break
            candidates = []
            for tokens, score, beam_state, done in beams:
                if done:
                    candidates.append((tokens, score, beam_state, True))
                    continue
                last = tokens[-1] if tokens else self.sos_id
                token = torch.tensor([[last]], device=features.device)
                step_input = torch.cat(
                    [self.decoder.embedding(token), features.unsqueeze(1)], dim=-1,
                )
                output, next_state = self.decoder.lstm(step_input, beam_state)
                logits = self.decoder.output(output[:, -1])
                logits[:, self.banned_ids] = float("-inf")
                log_probs = torch.log_softmax(logits, dim=-1)[0]
                top = torch.topk(log_probs, beam_size)
                for value, index in zip(top.values.tolist(), top.indices.tolist()):
                    if index == self.eos_id:
                        candidates.append((tokens, score + value, next_state, True))
                    else:
                        candidates.append((tokens + [index], score + value, next_state, False))
            candidates.sort(key=lambda item: item[1] / max(len(item[0]), 1), reverse=True)
            beams = candidates[:beam_size]
        best = max(beams, key=lambda item: item[1] / max(len(item[0]), 1))
        return best[0]


def create_caption_model(config, vocabulary):
    """Build the model described by a config dict."""
    encoder = CaptionEncoder(
        backbone=config.get("encoder", "bird_cnn_delayed_pooling"),
        feature_size=config.get("feature_size", 512),
        dropout=config.get("encoder_dropout", 0.2),
        dropout2d=config.get("encoder_dropout2d", 0.0),
        num_classes=config.get("num_classes", 200),
        trainable=config.get("encoder_trainable", True),
        pretrained_imagenet=config.get("encoder_pretrained_imagenet", False),
    )
    decoder = LSTMDecoder(
        vocabulary_size=len(vocabulary),
        embedding_size=config.get("embedding_size", 256),
        hidden_size=config.get("hidden_size", 512),
        feature_size=config.get("feature_size", 512),
        layers=config.get("lstm_layers", 1),
        pad_id=vocabulary.pad_id,
        dropout=config.get("decoder_dropout", 0.3),
    )
    return CaptionModel(encoder, decoder, vocabulary)
