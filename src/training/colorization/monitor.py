"""One validation score drives checkpointing, early stopping and the LR scheduler."""

import math

from torch.optim.lr_scheduler import ReduceLROnPlateau

CHECKPOINT_METRICS = ("loss", "psnr")
LR_SCHEDULERS = ("none", "plateau")
MIN_LEARNING_RATE = 1e-6


class ProgressMonitor:
    """Turns each epoch's validation result into three decisions.

    The score is validation PSNR (higher is better) or the negative validation loss, so
    "bigger is better" holds for both and the rules below are written once.

    - save: any strict gain over the best score so far (so the saved weights are always
      the best epoch, even when the gain is below min_delta).
    - improved: a gain larger than min_delta over the last counted improvement. This
      resets the early-stopping counter and the scheduler's counter.
    - stop: the early-stopping counter reached its patience.
    """

    def __init__(self, metric, min_delta, patience):
        if metric not in CHECKPOINT_METRICS:
            raise ValueError(f"checkpoint_metric must be one of {CHECKPOINT_METRICS}.")
        self.metric = metric
        self.min_delta = min_delta
        self.patience = patience
        self.best_score = -math.inf        # best epoch so far, any margin
        self.reference_score = -math.inf   # last gain that beat min_delta
        self.epochs_without_improvement = 0
        self.best_epoch = None

    def score(self, validation_loss, validation_psnr):
        return validation_psnr if self.metric == "psnr" else -validation_loss

    def update(self, epoch, validation_loss, validation_psnr):
        score = self.score(validation_loss, validation_psnr)
        save = score > self.best_score
        if save:
            self.best_score = score
            self.best_epoch = epoch

        improved = score - self.reference_score > self.min_delta
        if improved:
            self.reference_score = score
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        return {
            "score": score,
            "save": save,
            "improved": improved,
            "stop": self.epochs_without_improvement >= self.patience,
        }


def build_lr_scheduler(optimizer, config, min_delta):
    """Halve every learning rate after N epochs without a counted improvement, or None.

    The scheduler is stepped with the monitor's score using the same min_delta, so
    it agrees with early stopping about what an improvement is. "Halve after N epochs"
    means the Nth non-improving epoch; torch's patience counts epochs tolerated first,
    so patience = N - 1.
    """
    name = config.get("lr_scheduler", "none")
    if name not in LR_SCHEDULERS:
        raise ValueError(f"lr_scheduler must be one of {LR_SCHEDULERS}.")
    if name == "none":
        return None
    patience = config.get("lr_scheduler_patience", 3)
    factor = config.get("lr_scheduler_factor", 0.5)
    if patience < 1:
        raise ValueError("lr_scheduler_patience must be at least 1.")
    if not 0 < factor < 1:
        raise ValueError("lr_scheduler_factor must be between 0 and 1.")
    return ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=factor,
        patience=patience - 1,
        threshold=min_delta,
        threshold_mode="abs",
        min_lr=MIN_LEARNING_RATE,
    )
