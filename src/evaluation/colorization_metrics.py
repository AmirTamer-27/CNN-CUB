"""Colorization error split into bird pixels and background pixels, using soft masks."""
import math

import torch
from torchvision.transforms.functional import rgb_to_grayscale
from tqdm.auto import tqdm

REGIONS = ("full", "bird", "background")


def psnr_from_mse(mse):
    if mse is None or math.isnan(mse):
        return float("nan")
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


class MaskedErrorAccumulator:
    """Sums squared and absolute RGB error over three pixel groups.

    A pixel with mask value alpha counts alpha toward the bird and 1 - alpha toward
    the background, so feather edges are shared. Each group's MSE is its weighted
    error divided by its weighted number of values, which keeps it comparable with the
    full-image MSE used in training (pooled over all pixels, not averaged per image).
    """

    def __init__(self):
        self.error = {region: {"squared": 0.0, "absolute": 0.0, "count": 0.0}
                      for region in REGIONS}

    def update(self, prediction, target, alpha):
        difference = (prediction - target).double()
        squared = (difference ** 2).sum(dim=1)        # [B, H, W], summed over RGB
        absolute = difference.abs().sum(dim=1)
        bird = alpha.double().squeeze(1).clamp(0.0, 1.0)  # [B, H, W]
        weights = {"full": torch.ones_like(bird), "bird": bird, "background": 1.0 - bird}
        channels = prediction.shape[1]
        for region, weight in weights.items():
            self.error[region]["squared"] += (squared * weight).sum().item()
            self.error[region]["absolute"] += (absolute * weight).sum().item()
            self.error[region]["count"] += channels * weight.sum().item()

    def results(self):
        results = {}
        for region, totals in self.error.items():
            if totals["count"] == 0:
                results[region] = {"mse": float("nan"), "mae": float("nan"),
                                   "psnr": float("nan")}
                continue
            mse = totals["squared"] / totals["count"]
            results[region] = {"mse": mse, "mae": totals["absolute"] / totals["count"],
                               "psnr": psnr_from_mse(mse)}
        return results


def evaluate_bird_pixels(model, loader, device):
    """Score the model and the do-nothing gray baseline on the same masked validation set."""
    model.eval()
    scored = {"model": MaskedErrorAccumulator(), "gray_baseline": MaskedErrorAccumulator()}
    images = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Bird-pixel evaluation"):
            target = batch["image"].to(device)
            alpha = batch["mask"].to(device)
            gray = rgb_to_grayscale(target, num_output_channels=3)
            scored["model"].update(model(gray), target, alpha)
            scored["gray_baseline"].update(gray, target, alpha)
            images += target.size(0)
    results = {name: accumulator.results() for name, accumulator in scored.items()}
    results["images"] = images
    return results


def check_encoder_match(colorization_params, encoder_run_id):
    """A decoder only works with the encoder it was trained on; refuse mismatches."""
    trained_with = colorization_params.get("encoder_run_id")
    if trained_with is None:
        raise ValueError("The colorization run does not record its encoder_run_id.")
    if trained_with != encoder_run_id:
        raise ValueError(
            f"--encoder-run-id {encoder_run_id} is not the encoder this colorization "
            f"run was trained on ({trained_with}). Mixed weights give meaningless scores."
        )


def checkpoint_epoch_psnr(loss_name, loss_history, psnr_history, checkpoint_metric="loss"):
    """Logged PSNR at the epoch that was saved as the checkpoint.

    Histories are lists of (step, value). Runs with checkpoint_metric "loss" (the
    default) saved the best validation MAE or MSE, which is not always the epoch with the
    best PSNR; runs with "psnr" saved the best-PSNR epoch.
    """
    losses = {step: value for step, value in loss_history}
    psnrs = {step: value for step, value in psnr_history}
    common = [step for step in losses if step in psnrs]
    if not common:
        return None
    if checkpoint_metric == "psnr":
        best_step = max(common, key=lambda step: psnrs[step])
    else:
        best_step = min(common, key=lambda step: losses[step])
    return best_step, psnrs[best_step]
