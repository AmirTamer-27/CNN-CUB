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
                 trainable=True, pretrained_imagenet=False,
                 head="gap", spatial_size=3, image_size=224):
        super().__init__()
        self.backbone_name = backbone
        self.head = head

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
        self.norm = nn.BatchNorm1d(feature_size)

        if head == "gap":
            # The backbone's own global average pooling is kept: one 512-vector
            # per image, every spatial position averaged together.
            self.reduce = nn.Identity()
            self.projection = nn.Linear(channels, feature_size)
        elif head == "linear":
            # Keep the spatial map instead of averaging it, then let a single
            # Linear layer learn how to combine the positions.
            self._strip_backbone_pooling()
            map_channels, height, width = self._probe_feature_map(image_size)
            if spatial_size and spatial_size < min(height, width):
                self.reduce = nn.AdaptiveAvgPool2d(spatial_size)
                height = width = spatial_size
            else:
                self.reduce = nn.Identity()
            self.spatial_shape = (map_channels, height, width)
            self.projection = nn.Linear(map_channels * height * width, feature_size)
        elif head == "spatial":
            # Plan step 1: keep the regions SEPARATE instead of mixing them into
            # one vector, so a transformer decoder can choose among them per word.
            self._strip_backbone_pooling()
            map_channels, height, width = self._probe_feature_map(image_size)
            if spatial_size and spatial_size < min(height, width):
                self.reduce = nn.AdaptiveAvgPool2d(spatial_size)   # 10x10 -> 5x5
                height = width = spatial_size
            else:
                self.reduce = nn.Identity()
            self.spatial_shape = (map_channels, height, width)
            # Shrink each region from 512 numbers to feature_size (256), with the
            # SAME weights for every region.
            self.projection = nn.Linear(map_channels, feature_size)
            # Attention by itself has no sense of where a region sits. Factorized
            # 2D (row, col) embeddings share vertical and horizontal axes across
            # the grid so "top-centre" and "bottom" share spatial structure.
            self.row_position = nn.Parameter(torch.zeros(1, height, 1, feature_size))
            self.col_position = nn.Parameter(torch.zeros(1, 1, width, feature_size))
            nn.init.normal_(self.row_position, std=0.02)
            nn.init.normal_(self.col_position, std=0.02)
            # BatchNorm1d expects [B, C]; for [B, regions, C] LayerNorm is the fit.
            self.norm = nn.LayerNorm(feature_size)
        else:
            raise ValueError(
                f"Unknown encoder head: {head} (expected 'gap', 'linear' or 'spatial')"
            )

    def _strip_backbone_pooling(self):
        """Make the backbone return its spatial map rather than a pooled vector.

        The project's backbones end in global_pool -> dropout -> flatten -> fc.
        Replacing global_pool and flatten with Identity leaves the [B, C, H, W]
        map intact and changes no weights, so a classification checkpoint still
        loads exactly as before.
        """
        missing = [name for name in ("global_pool", "flatten")
                   if not hasattr(self.backbone, name)]
        if missing:
            raise ValueError(
                f"head='linear' needs a backbone with {missing} to bypass; "
                f"{self.backbone_name} does not expose them."
            )
        self.backbone.global_pool = nn.Identity()
        self.backbone.flatten = nn.Identity()

    @torch.no_grad()
    def _probe_feature_map(self, image_size):
        """Run one dummy image to learn the feature map's shape at this resolution."""
        was_training = self.backbone.training
        self.backbone.eval()
        output = self.backbone(torch.zeros(1, 3, image_size, image_size))
        self.backbone.train(was_training)
        if output.dim() != 4:
            raise ValueError(
                f"Expected a [B, C, H, W] feature map from {self.backbone_name}, "
                f"got shape {tuple(output.shape)}."
            )
        return output.shape[1], output.shape[2], output.shape[3]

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
        """gap/linear: [B, feature_size].  spatial: [B, regions, feature_size]."""
        if not self.trainable:
            self.backbone.eval()  # hold the BatchNorm statistics still
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            features = self.backbone(images)
        features = self.reduce(features)

        if self.head == "spatial":
            # [B, 512, H, W] -> [B, 512, H*W] -> [B, H*W, 512]: one row per region
            regions = features.flatten(2).transpose(1, 2)
            regions = self.projection(self.dropout(regions))      # [B, H*W, 256]
            position = (self.row_position + self.col_position).reshape(
                1, -1, regions.size(-1)
            )
            return self.norm(regions + position)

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


class TransformerCaptionDecoder(nn.Module):
    """Small transformer decoder that attends to image regions for every word.

    Expects `regions` of shape [B, regions, d_model] from the encoder's
    'spatial' head. The numbered comments match the plan's steps 2-7.
    """

    def __init__(self, vocabulary_size, d_model=256, layers=2, heads=4,
                 feedforward=1024, max_len=30, pad_id=0, dropout=0.1,
                 region_dropout=0.0):
        super().__init__()
        self.region_dropout = float(region_dropout)
        # Step 2: each word becomes d_model numbers...
        self.embedding = nn.Embedding(vocabulary_size, d_model, padding_idx=pad_id)
        # ...plus a learned vector for its position, since attention alone
        # cannot tell "this bird has" from "bird has this".
        self.position = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        # Steps 3-5 as one layer: self-attention (reread), cross-attention
        # (look at the regions), feed-forward (think). norm_first puts the
        # normalisation before each sub-step, which trains stably at a plain
        # constant learning rate -- no warm-up schedule needed.
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        # Step 6: stack `layers` of them.
        self.layers = nn.TransformerDecoder(layer, num_layers=layers)
        self.final_norm = nn.LayerNorm(d_model)
        # Step 7: one score per vocabulary word at each position.
        self.output = nn.Linear(d_model, vocabulary_size)

    @staticmethod
    def causal_mask(length, device):
        """Step 3's mask: position i may only see positions <= i.

        True means "blocked". Without it, teacher forcing would let every
        position read the answer it is supposed to predict.
        """
        return torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1,
        )

    def _region_padding_mask(self, regions):
        """Randomly hide spatial tiles during training (True = ignored tile)."""
        if not self.training or self.region_dropout <= 0.0:
            return None
        mask = (
            torch.rand(regions.size(0), regions.size(1), device=regions.device)
            < self.region_dropout
        )
        # Never mask 100% of tiles for an image (would cause NaN in softmax)
        all_masked = mask.all(dim=1)
        if all_masked.any():
            mask[all_masked, 0] = False
        return mask

    def forward(self, regions, caption_inputs):
        """Teacher forcing: all positions at once. Returns [B, L, vocabulary]."""
        length = caption_inputs.size(1)
        positions = torch.arange(length, device=caption_inputs.device)
        words = self.embedding(caption_inputs) + self.position(positions)   # step 2
        hidden = self.layers(
            tgt=self.dropout(words),
            memory=regions,                                                 # step 4 looks here
            tgt_mask=self.causal_mask(length, caption_inputs.device),       # step 3
            memory_key_padding_mask=self._region_padding_mask(regions),
        )
        return self.output(self.final_norm(hidden))                         # step 7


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
    def generate(self, images=None, features=None, max_len=30, beam_size=1,
                 length_penalty=0.0, contrast_features=None, contrast_weight=0.0):
        """Greedy decoding by default: take the most likely word at each step.

        Pass `features` to reuse an encoder forward that has already been done.
        Decoding is batched, and each sequence stops at its own <eos>.

        beam_size > 1 switches the transformer decoder to beam search, and
        contrast_weight > 0 adds the image-contrastive score; both are described
        in `_beam_search_transformer`. The defaults give plain greedy decoding.
        """
        if features is None:
            features = self.encoder(images)
        if isinstance(self.decoder, TransformerCaptionDecoder):
            if beam_size > 1 or contrast_weight > 0:
                return self._beam_search_transformer(
                    features, max_len, beam_size, length_penalty,
                    contrast_features, contrast_weight,
                )
            return self._generate_transformer(features, max_len)
        if beam_size > 1 or contrast_weight > 0:
            raise NotImplementedError(
                "Beam search is implemented for the transformer decoder only."
            )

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

    def _generate_transformer(self, regions, max_len):
        """Greedy generation for the transformer decoder.

        Each step reruns the decoder over every word chosen so far and keeps
        only the last position's prediction. Simple rather than fast -- fine
        for captions of at most ~30 words.
        """
        batch = regions.size(0)
        tokens = torch.full((batch, 1), self.sos_id, device=regions.device, dtype=torch.long)
        finished = torch.zeros(batch, dtype=torch.bool, device=regions.device)
        sequences = [[] for _ in range(batch)]
        # The position table has max_len rows and <sos> uses one of them.
        steps = min(max_len, self.decoder.position.num_embeddings) - 1

        for _ in range(steps):
            logits = self.decoder(regions, tokens)[:, -1]         # last position only
            logits[:, self.banned_ids] = float("-inf")
            chosen = logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, chosen], dim=1)           # feed it back in
            for row in range(batch):
                if finished[row]:
                    continue
                word = chosen[row, 0].item()
                if word == self.eos_id:
                    finished[row] = True
                else:
                    sequences[row].append(word)
            if bool(finished.all()):
                break
        return sequences

    def _beam_search_transformer(self, regions, max_len, beam_size, length_penalty=0.0,
                                 contrast_features=None, contrast_weight=0.0):
        """Beam search for the transformer decoder, batched over images.

        Greedy decoding commits to the single most likely word at every step, so
        one early choice ("this bird has" vs "a small bird") decides the whole
        caption. Beam search keeps the `beam_size` best unfinished captions per
        image instead. At each step every kept caption is extended by every word,
        and the 2 * beam_size best extensions are read in order: one that ends
        with <eos> becomes a finished caption, the others become the next
        unfinished ones. An image stops once it has `beam_size` finished
        captions; captions still unfinished after the last step are finished
        as they are, exactly like greedy decoding cuts them.

        The caption returned for each image has the best
            (sum of its log-probabilities) / length ** length_penalty
        where <eos> counts as one token. length_penalty 0 is the plain sum,
        which favours short captions; 1 is the average log-probability per token.
        With beam_size=1 the result is the greedy caption.

        Image-contrastive score (contrast_weight = lambda > 0). Beam search on CUB
        finds the most likely caption, and for many photos that is the same
        template ("this bird has wings that are brown and has a white belly").
        `contrast_features` are the regions of an uninformative image (e.g. the
        mean regions of the training images: a generic bird). Every word is
        then scored
            log p(word | this photo) - lambda * log p(word | generic bird)
        so words the decoder would write for any bird lose their advantage and
        words that are likely for this photo in particular gain. This is the
        idea behind contrastive decoding and classifier-free guidance.
        """
        batch = regions.size(0)
        beams = beam_size
        device = regions.device
        # The position table has max_len rows and <sos> uses one of them.
        steps = min(max_len, self.decoder.position.num_embeddings) - 1
        negative_infinity = float("-inf")

        def normalised(total, length):
            return total / (max(length, 1) ** length_penalty)

        contrast = None
        if contrast_weight > 0:
            if contrast_features is None:
                raise ValueError("contrast_weight > 0 needs contrast_features.")
            # One uninformative image, shared by every beam of every image.
            contrast = contrast_features.reshape(1, -1, regions.size(-1)).to(device)
            contrast = contrast.expand(batch * beams, -1, -1)

        # Every image's regions once per beam: [B * K, regions, width].
        memory = regions.repeat_interleave(beams, dim=0)
        tokens = torch.full((batch * beams, 1), self.sos_id, dtype=torch.long, device=device)
        # Only the first beam exists at the start. The others score -inf so the
        # first step does not fill every beam with the same word.
        scores = torch.full((batch, beams), negative_infinity, device=device)
        scores[:, 0] = 0.0

        finished = [[] for _ in range(batch)]   # per image: (normalised score, word ids)
        done = [False] * batch

        for _ in range(steps):
            logits = self.decoder(memory, tokens)[:, -1]               # [B * K, V]
            logits[:, self.banned_ids] = negative_infinity
            log_probs = torch.log_softmax(logits, dim=-1)
            if contrast is not None:
                generic = self.decoder(contrast, tokens)[:, -1]
                generic[:, self.banned_ids] = negative_infinity
                log_probs = log_probs - contrast_weight * torch.log_softmax(generic, dim=-1)
                # -inf - (-inf) is NaN: banned words stay impossible.
                log_probs[:, self.banned_ids] = negative_infinity
            vocabulary_size = log_probs.size(-1)
            # Score of every (beam, next word) pair, flattened per image.
            candidates = (scores.unsqueeze(-1) + log_probs.view(batch, beams, -1)).view(batch, -1)
            top_scores, top_ids = candidates.topk(2 * beams, dim=-1)

            top_scores = top_scores.tolist()
            source_beams = (top_ids // vocabulary_size).tolist()
            words = (top_ids % vocabulary_size).tolist()
            prefixes = tokens.view(batch, beams, -1)[:, :, 1:].tolist()   # without <sos>

            next_scores = torch.full((batch, beams), negative_infinity)
            next_sources = torch.zeros((batch, beams), dtype=torch.long)
            next_words = torch.full((batch, beams), self.eos_id, dtype=torch.long)
            for image in range(batch):
                if done[image]:
                    continue
                slot = 0
                for rank in range(2 * beams):
                    total = top_scores[image][rank]
                    if total == negative_infinity:
                        break
                    beam, word = source_beams[image][rank], words[image][rank]
                    if word == self.eos_id:
                        # Only an <eos> among the top beam_size extensions may
                        # finish a caption (the usual rule, e.g. Hugging Face).
                        if rank < beams:
                            caption = prefixes[image][beam]
                            finished[image].append(
                                (normalised(total, len(caption) + 1), caption)
                            )
                        continue
                    next_scores[image, slot] = total
                    next_sources[image, slot] = beam
                    next_words[image, slot] = word
                    slot += 1
                    if slot == beams:
                        break
                if len(finished[image]) >= beams:
                    done[image] = True
            if all(done):
                break

            # Reorder the kept beams and append their new word.
            rows = (torch.arange(batch).unsqueeze(1) * beams + next_sources).view(-1).to(device)
            tokens = torch.cat([tokens[rows], next_words.view(-1, 1).to(device)], dim=1)
            scores = next_scores.to(device)

        # Captions that never produced <eos> are finished as they are.
        prefixes = tokens.view(batch, beams, -1)[:, :, 1:].tolist()
        last_scores = scores.tolist()
        for image in range(batch):
            if done[image]:
                continue
            for beam in range(beams):
                if last_scores[image][beam] != negative_infinity:
                    caption = prefixes[image][beam]
                    finished[image].append(
                        (normalised(last_scores[image][beam], len(caption)), caption)
                    )
        return [
            max(hypotheses, key=lambda item: item[0])[1] if hypotheses else []
            for hypotheses in finished
        ]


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
        head=config.get("encoder_head", "gap"),
        spatial_size=config.get("encoder_spatial_size", 3),
        image_size=config.get("image_size", 224),
    )
    decoder_type = config.get("decoder", "lstm")
    head = config.get("encoder_head", "gap")

    if decoder_type == "transformer":
        if head != "spatial":
            raise ValueError(
                "decoder: transformer needs encoder_head: spatial -- it attends "
                f"over separate regions, but encoder_head is '{head}'."
            )
        decoder = TransformerCaptionDecoder(
            vocabulary_size=len(vocabulary),
            d_model=config.get("feature_size", 256),    
            layers=config.get("transformer_layers", 2),
            heads=config.get("transformer_heads", 4),
            feedforward=config.get("transformer_feedforward", 1024),
            max_len=config.get("max_caption_length", 30),
            pad_id=vocabulary.pad_id,
            dropout=config.get("decoder_dropout", 0.1),
            region_dropout=config.get("region_dropout", 0.0),
        )
    elif decoder_type == "lstm":
        if head == "spatial":
            raise ValueError(
                "encoder_head: spatial returns separate regions, which the LSTM "
                "decoder cannot use. Use encoder_head gap/linear, or decoder: transformer."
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
    else:
        raise ValueError(f"Unknown decoder: {decoder_type} (expected 'lstm' or 'transformer')")
    return CaptionModel(encoder, decoder, vocabulary)