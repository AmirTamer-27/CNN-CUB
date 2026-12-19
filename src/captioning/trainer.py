"""Training, evaluation and the epoch loop for captioning.

Two different measurements happen on validation, and the difference matters:

* The loss is TEACHER FORCED - the decoder is handed the true previous word at
  every position. It is the only number directly comparable to the training
  loss, so it is what shows overfitting, but a good value does not mean good
  captions.
* The metrics come from FREE-RUNNING generation - the decoder starts at <sos>
  and feeds back its own predictions, which is what happens at inference.

Both are computed in a single pass over the loader, reusing one encoder forward.
Checkpoint selection uses the generation metric, never the loss: a run can show
a smoothly falling validation loss while emitting one identical caption for
every image.
"""
import torch
from torch import nn
from tqdm.auto import tqdm

from src.captioning.metrics import caption_metrics, format_metrics


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=5.0):
    model.train()
    total_loss = 0.0
    seen = 0
    for images, captions, _ in tqdm(loader, desc="Training"):
        images = images.to(device, non_blocking=device.type == "cuda")
        captions = captions.to(device, non_blocking=device.type == "cuda")

        # Inputs are <sos>..w[n-1]; targets are w[1]..<eos>.
        logits = model(images, captions[:, :-1])
        loss = criterion(
            logits.reshape(-1, logits.size(-1)), captions[:, 1:].reshape(-1),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        seen += images.size(0)
    return {"loss": total_loss / max(seen, 1)}


@torch.no_grad()
def evaluate(model, loader, dataset, criterion, device, vocabulary,
             max_len=30, description="Validation", beam_size=1, length_penalty=0.0):
    """One pass: teacher-forced loss, then free-running captions and metrics.

    Training always selects checkpoints with greedy decoding (beam_size=1);
    beam search is for evaluating a model that has already been selected.
    """
    model.eval()
    total_loss = 0.0
    seen = 0
    predictions = {}
    references = {}

    for images, captions, indices in tqdm(loader, desc=description):
        images = images.to(device, non_blocking=device.type == "cuda")
        captions = captions.to(device, non_blocking=device.type == "cuda")

        features = model.encoder(images)
        logits = model.decoder(features, captions[:, :-1])
        loss = criterion(
            logits.reshape(-1, logits.size(-1)), captions[:, 1:].reshape(-1),
        )
        total_loss += loss.item() * images.size(0)
        seen += images.size(0)

        sequences = model.generate(
            features=features, max_len=max_len,
            beam_size=beam_size, length_penalty=length_penalty,
        )
        for index, sequence in zip(indices.tolist(), sequences):
            predictions[index] = [vocabulary.decode(sequence)]
            references[index] = dataset.references[index]

    metrics = caption_metrics(references, predictions)
    metrics["loss"] = total_loss / max(seen, 1)
    return metrics, predictions


def save_checkpoint(path, model, vocabulary, config, epoch, select_metric=None,
                    select_score=None):
    """Weights plus everything needed to rebuild and decode with them.

    The vocabulary is stored because token ids are meaningless without the exact
    word index that trained them, and rebuilding it depends on the seed, the
    split fraction and min_word_frequency.
    """
    torch.save({
        "model": model.state_dict(),
        "epoch": epoch,
        "select_metric": select_metric,
        "select_score": select_score,
        "vocabulary": vocabulary.itos,
        "config": config,
    }, path)


def fit(model, loaders, datasets, criterion, optimizer, device, vocabulary, config,
        checkpoint_path="caption_model.pth", last_checkpoint_path=None,
        on_epoch_end=None):
    """Epoch loop with metric-based checkpoint selection.

    A checkpoint is only accepted when the selection metric improves AND the
    model is still producing a reasonable variety of captions
    (`minimum_distinct_fraction`). Without that guard the selection metric
    rewards collapse: on CUB the most degenerate epochs score the highest,
    because one template sentence matches the templated references best.
    """
    history = []
    select_metric = config.get("select_metric", "CIDEr")
    minimum_distinct = config.get("minimum_distinct_fraction", 0.10)
    best_score = float("-inf")
    best_epoch = None

    scheduler = None
    scheduler_name = config.get("lr_scheduler", "none")
    if scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min",
            factor=config.get("lr_plateau_factor", 0.5),
            patience=config.get("lr_plateau_patience", 5),
            threshold=config.get("lr_plateau_threshold", 0.001),
            threshold_mode="abs",
            min_lr=config.get("lr_plateau_min_lr", 0.000001),
        )
    elif scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.get("lr_cosine_t_max", config["epochs"]),
            eta_min=config.get("lr_cosine_min_lr", 0.000001),
        )
    elif scheduler_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.get("lr_step_size", 30),
            gamma=config.get("lr_gamma", 0.1),
        )

    for epoch in range(config["epochs"]):
        learning_rate = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch + 1}/{config['epochs']} | Learning rate: {learning_rate:g}")

        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device,
            grad_clip=config.get("grad_clip", 5.0),
        )
        validation_metrics, _ = evaluate(
            model, loaders["validation"], datasets["validation"], criterion,
            device, vocabulary,
            max_len=config["max_caption_length"],
        )

        history.append({
            "epoch": epoch + 1,
            "learning_rate": learning_rate,
            "train": train_metrics,
            "validation": validation_metrics,
        })
        print(
            f"Train loss: {train_metrics['loss']:.4f} | "
            f"Val loss: {validation_metrics['loss']:.4f} | "
            f"{format_metrics(validation_metrics)}"
        )

        score = validation_metrics[select_metric]
        diverse = validation_metrics["distinct_fraction"] >= minimum_distinct
        if score > best_score and diverse:
            best_score = score
            best_epoch = epoch + 1
            save_checkpoint(checkpoint_path, model, vocabulary, config,
                            best_epoch, select_metric, score)
            print(f"  saved {checkpoint_path} ({select_metric} {score:.4f})")
        elif score > best_score and not diverse:
            print(
                f"  NOT saved: {select_metric} {score:.4f} would be best, but only "
                f"{validation_metrics['distinct_captions']} distinct captions "
                f"({validation_metrics['distinct_fraction']:.1%} < {minimum_distinct:.0%}) "
                f"- the model has collapsed and the metric is rewarding it"
            )

        if on_epoch_end is not None:
            on_epoch_end(epoch, train_metrics, validation_metrics)

        if scheduler is not None:
            if scheduler_name == "plateau":
                scheduler.step(validation_metrics["loss"])
            else:
                scheduler.step()
            next_rate = optimizer.param_groups[0]["lr"]
            if next_rate < learning_rate:
                print(f"Learning rate reduced: {learning_rate:g} -> {next_rate:g} (next epoch)")

    # Always keep the final epoch too, so a collapsed run still has weights to
    # inspect and `test` always has something to load.
    if last_checkpoint_path:
        save_checkpoint(last_checkpoint_path, model, vocabulary, config,
                        config["epochs"], select_metric,
                        history[-1]["validation"][select_metric] if history else None)
        print(f"Saved final-epoch weights to {last_checkpoint_path}")

    if best_epoch is None:
        best_score = None
        print(
            "WARNING: no checkpoint passed the diversity guard. Every epoch "
            "collapsed to a few captions, so the encoder is not providing usable "
            "features and the selection metric would have rewarded the most "
            "degenerate epoch. Warm-start the encoder from a classifier run "
            "(encoder_run_id / encoder_weights), or lower "
            "minimum_distinct_fraction to select anyway."
        )
    return history, best_epoch, best_score
