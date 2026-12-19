# Captioning: better decoding without retraining

Beam search and an image-contrastive score for the selected captioning model
(run 17, MLflow run `ddcf3e1f`, epoch 36). The weights are unchanged; every
difference below comes from how captions are decoded. Basem Walid, 2026-12-19.

## Why

The report lists "greedy decoding only" as a captioning limitation and beam search
as further work. Greedy decoding commits to the single most likely word at every
step, so one early choice ("this bird has" or "a small bird") decides the whole
caption. The old LSTM beam search was removed in `2cf36a3`, before the transformer
decoder existed, so the selected model had only ever been decoded greedily.

## What was added

1. **Beam search** for the transformer decoder (`CaptionModel.generate(beam_size=...)`),
   batched over images. It keeps the `beam_size` best unfinished captions per image,
   finishes a caption at `<eos>`, and returns the one with the best
   log-probability / length^`length_penalty`. `beam_size=1` is exactly greedy decoding.
2. **Image-contrastive score** (`contrast_weight` = λ). Every word is scored

       log p(word | this photo) - λ · log p(word | generic bird)

   where the generic bird is the mean region features of the training images.
   Words the decoder would write for any bird ("this bird has ...") lose their
   advantage; words likely for this photo in particular gain. This is the idea of
   contrastive decoding and of classifier-free guidance.
3. **`src/captioning/decode_eval.py`**: encodes a split once, decodes it with every
   setting, and reports CIDEr/BLEU/ROUGE-L next to the collapse diagnostics. With
   `--noise-check`, the identical-to-noise share is measured on every image of the
   split, not on one 64-image batch. Nothing is logged to MLflow.
4. Unit tests (`tests/test_beam_search.py`): beam 1 equals greedy; a beam wider
   than every possible caption finds the same caption as exhaustive search (plain
   and contrastive score); batched equals one image at a time.

Defaults are unchanged: training, checkpoint selection and the existing commands
still decode greedily unless a flag asks otherwise.

## How the setting was chosen

- On **validation only** (1,199 images), with the rule the trainer already uses for
  checkpoints: the highest validation CIDEr among settings with **at least 10%
  distinct captions**.
- Then the **test set once** (5,794 images), with the settings fixed beforehand:
  greedy, beam 3 and beam 5, each with and without λ = 0.35.
- Greedy decoding reproduces the logged scores exactly (validation CIDEr 0.648;
  test CIDEr 0.680, BLEU-4 0.619, 398 distinct), so the evaluation matches the report's.

## Validation (1,199 images)

| Decoding | CIDEr | BLEU-4 | Distinct | Top share | Identical to noise | 10% rule |
|---|---|---|---|---|---|---|
| greedy (report) | 0.648 | 0.610 | 181 (15.1%) | 18.5% | 2.1% | passes |
| beam 3 | 0.745 | 0.664 | 52 (4.3%) | 22.2% | 1.8% | fails |
| beam 5 | 0.749 | 0.664 | 53 (4.4%) | 21.8% | 1.8% | fails |
| beam 5, λ 0.3 | 0.722 | 0.634 | 118 (9.8%) | 17.8% | 1.2% | fails |
| **beam 5, λ 0.35 (selected)** | **0.705** | 0.623 | 171 (14.3%) | 16.5% | 1.1% | passes |
| beam 3, λ 0.3 | 0.705 | 0.623 | 160 (13.3%) | 17.8% | 1.1% | passes |
| beam 3, λ 0.35 | 0.682 | 0.610 | 228 (19.0%) | 16.3% | 0.8% | passes |

The length penalty (0, 0.5, 1) changed CIDEr by at most 0.002: almost every caption is
about 12 words long. λ works as a dial between CIDEr and diversity (beam 5):

| λ | 0 | 0.1 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|---|
| CIDEr | 0.749 | 0.746 | 0.739 | 0.736 | 0.722 | 0.705 | 0.651 | 0.556 |
| Distinct | 4.4% | 5.3% | 7.1% | 7.8% | 9.8% | 14.3% | 22.1% | 44.2% |

## Test (5,794 images, run once)

| Decoding | CIDEr | BLEU-1 | BLEU-4 | ROUGE-L | Distinct | Top share | Identical to noise |
|---|---|---|---|---|---|---|---|
| greedy (report, run 17) | 0.680 | 0.908 | 0.619 | 0.715 | 398 (6.9%) | 19.2% | 2.2% |
| greedy, λ 0.35 | 0.603 | 0.896 | 0.573 | 0.687 | 1,240 (21.4%) | 12.8% | 0.1% |
| beam 3 | 0.752 | 0.916 | 0.664 | 0.749 | 73 (1.3%) | 23.0% | 2.1% |
| beam 5 | 0.754 | 0.918 | 0.664 | 0.750 | 69 (1.2%) | 22.6% | 2.0% |
| **beam 5, λ 0.35 (selected)** | **0.709** | 0.910 | 0.629 | 0.726 | 330 (5.7%) | 16.0% | 0.9% |
| beam 3, λ 0.35 | 0.685 | 0.910 | 0.616 | 0.717 | 537 (9.3%) | 15.9% | 0.6% |

## What it shows

- **Beam search alone is the template trap.** It gives the highest CIDEr in the project
  (0.754) with only 69 different captions for 5,794 photos. That is the failure the
  report warns about, and the 10% rule rejects it on validation.
- **Selected: beam 5 with λ 0.35.** Test CIDEr 0.680 -> **0.709** (+0.029), BLEU-4
  0.619 -> 0.629, ROUGE-L 0.715 -> 0.726. Fewer images share the most common caption
  (16.0% vs 19.2%), and fewer captions stay the same on noise (0.9% vs 2.2%). The cost
  is slightly fewer distinct captions (5.7% vs 6.9%). Among the settings that pass the
  10% validation rule, it has the highest CIDEr.
- **Beam 3 with λ 0.35** was named before the test run as the balanced alternative; the
  rule did not choose it. On both splits it matches or beats greedy on CIDEr (test 0.685
  vs 0.680) and on every diversity diagnostic (537 vs 398 distinct, top share 15.9% vs
  19.2%); only test BLEU-4 is lower, by 0.003.
- With λ = 0.35, fewer captions stay the same when the photo is replaced by noise
  (0.1-0.9% in every λ = 0.35 row, against 2.0-2.2% without it).
- **Identical-to-noise here is not comparable with the report's numbers.** These use
  every image of the split and the selected checkpoint; the report's (0% for run 17, 31%
  for run 11) come from one 64-image batch with the last-epoch model. That is why greedy
  shows 2.2% here and 0% in the report.

## Reading the captions

The metrics average over 5,794 images, so the captions were also read. Greedy and the
selected setting differ on 3,833 of the 5,794 test images (66%).

- **Much of the gain is a switch of template.** The selected setting often moves from
  "this bird has wings that are black and has a yellow belly" to the second common CUB
  phrasing, "this bird is yellow with black and has a very short beak". References use
  both, so CIDEr rewards the switch, but the new caption is not always more informative.
- **Colour words are slightly less accurate.** The share of colour words in a caption that
  appear in at least one of its ten references (grey and gray counted as one):

  | Decoding | Colour words | Found in a reference |
  |---|---|---|
  | greedy | 12,091 | 96.4% |
  | beam 5 | 11,194 | 96.4% |
  | beam 5, λ 0.35 (selected) | 10,921 | 95.7% |
  | beam 3, λ 0.35 | 11,173 | 95.7% |

- Examples (test set, box crops; one of the ten references in brackets):
  - Better: White-breasted Kingfisher. Greedy "this bird has wings that are black and has a
    long bill"; selected "this bird has wings that are blue and has a red bill" [blue tipped
    wings and a very large and stout bill].
  - Worse: Green Jay. Greedy "this bird has a blue crown a yellow belly and a black bill";
    selected "this bird is yellow with blue and has a long pointy beak" (loses the crown)
    [the head is bright blue, wings are green and breast and body ... are yellow].
  - Wrong word: Red-winged Blackbird. Selected "this bird has wings that are black and has a
    red eye"; greedy said "a red belly". Both miss the red on the wings.
- Likely cause of the wrong words: the score has no plausibility cut-off. A word that is
  unlikely for the photo but even less likely for the generic bird can still win. Standard
  contrastive decoding only lets words through that are close to the photo's own most likely
  word. That is the next thing to try, on validation (not done here, so that the test set
  stays run once).

## Caveats

- One model and one seed. The validation gain (+0.057) is larger than the test gain
  (+0.029), as expected after choosing a setting on validation.
- λ = 0.35 sits at the edge of the 10% rule: beam 5 with λ 0.3 fails it by two captions
  (118 of 1,199; 120 needed), and 0.35 was added in a second, finer validation sweep.
- Distinct shares depend on how many images are captioned (more images, more repeats),
  so validation and test percentages cannot be compared with each other.
- The generic bird averages features, not probabilities: an approximation of the
  image-independent caption prior, chosen because it costs one extra decoder pass.
- Decoding does not fix the model itself: the frozen from-scratch encoder, the
  checkpoint that is a validation spike, and ground-truth boxes at test time remain.
- Not run here: `python -m src.captioning.cli test --beam-size ...`, which logs to the
  team's MLflow (MLflow was not installed). `decode_eval` and the single-photo
  `src.inference.caption` function were run; the MLflow download inside the latter was
  replaced by the local checkpoint.

## Reproduce

```bash
# validation sweep (choose here)
python -m src.captioning.decode_eval --weights PATH/transformer_cosine_7x7_regdrop02_bbox_aug_2dpos.pth \
    --split validation --beam-sizes 1 3 5 --length-penalties 0 \
    --contrast-weights 0 0.1 0.2 0.3 0.35 0.4 0.5 --noise-check

# test, once, with the fixed settings
python -m src.captioning.decode_eval --weights PATH/... --split test \
    --beam-sizes 1 3 5 --length-penalties 0 --contrast-weights 0 0.35 --noise-check

# one photo with the selected decoding (the .pt file is saved by decode_eval)
python -m src.inference.caption --run-id ddcf3e1f0c19415e8598e369edf73932 --image bird.jpg \
    --beam-size 5 --contrast-weight 0.35 \
    --generic-bird outputs/decoding/generic_bird_transformer_cosine_7x7_regdrop02_bbox_aug_2dpos.pt
```

The weights are the `weights/` artifact of run `ddcf3e1f` on the team's DagsHub MLflow.
On an Apple M5 Pro (MPS) the test command takes about 4 minutes in total.
