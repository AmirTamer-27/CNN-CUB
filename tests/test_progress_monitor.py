import unittest

import torch

from src.evaluation.colorization_metrics import checkpoint_epoch_psnr
from src.training.colorization.monitor import ProgressMonitor, build_lr_scheduler


def run(monitor, results, scheduler=None, optimizer=None):
    """results: (loss, psnr) per epoch. Returns saved epochs, stop epoch and LR history."""
    saved, learning_rates = [], []
    for epoch, (loss, psnr) in enumerate(results, start=1):
        decision = monitor.update(epoch, loss, psnr)
        if optimizer is not None:
            learning_rates.append(optimizer.param_groups[0]["lr"])
        if decision["save"]:
            saved.append(epoch)
        if scheduler is not None:
            scheduler.step(decision["score"])
        if not decision["improved"] and decision["stop"]:
            return saved, epoch, learning_rates
    return saved, None, learning_rates


class MonitorTests(unittest.TestCase):
    def test_psnr_checkpoint_ignores_a_lower_mae_epoch(self):
        # Epoch 2 has the best PSNR; epoch 3 has a slightly lower MAE but worse PSNR.
        results = [(0.0430, 21.8), (0.0415, 22.25), (0.0414, 21.88)]
        by_psnr, _, _ = run(ProgressMonitor("psnr", 0.02, 10), results)
        by_loss, _, _ = run(ProgressMonitor("loss", 0.0001, 10), results)
        self.assertEqual(by_psnr, [1, 2])
        self.assertEqual(by_loss, [1, 2, 3])

    def test_small_gain_saves_but_does_not_reset_counter(self):
        monitor = ProgressMonitor("psnr", 0.05, 10)
        monitor.update(1, 0.04, 22.00)
        decision = monitor.update(2, 0.04, 22.02)  # +0.02 dB: below the 0.05 delta
        self.assertTrue(decision["save"])
        self.assertFalse(decision["improved"])
        self.assertEqual(monitor.epochs_without_improvement, 1)
        self.assertEqual(monitor.best_epoch, 2)

    def test_early_stopping_uses_psnr_delta(self):
        results = [(0.04, 22.0)] + [(0.04, 22.0 + 0.001 * i) for i in range(1, 12)]
        _, stopped, _ = run(ProgressMonitor("psnr", 0.02, 10), results)
        self.assertEqual(stopped, 11)  # first epoch counts as improvement, then 10 bad ones

    def test_loss_mode_matches_the_old_rule(self):
        monitor = ProgressMonitor("loss", 0.0001, 8)
        monitor.update(1, 0.0430, 21.0)
        self.assertTrue(monitor.update(2, 0.0420, 21.1)["improved"])      # -0.0010
        self.assertFalse(monitor.update(3, 0.04195, 21.1)["improved"])    # -0.00005
        self.assertTrue(monitor.update(3, 0.04190, 21.1)["save"])         # strict gain still saves

    def test_invalid_metric_rejected(self):
        with self.assertRaises(ValueError):
            ProgressMonitor("mse", 0.1, 3)


class SchedulerTests(unittest.TestCase):
    def make(self, config):
        parameters = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
        optimizer = torch.optim.Adam(
            [{"params": [parameters[0]], "lr": 1e-3}, {"params": [parameters[1]], "lr": 8e-5}])
        return optimizer, build_lr_scheduler(optimizer, config, 0.02)

    def test_halves_both_rates_after_three_non_improving_epochs(self):
        optimizer, scheduler = self.make({"lr_scheduler": "plateau"})
        monitor = ProgressMonitor("psnr", 0.02, 100)
        results = [(0.04, 22.0)] + [(0.04, 22.0)] * 6
        _, _, rates = run(monitor, results, scheduler, optimizer)
        # Epoch 1 improves. Epochs 2-4 do not -> halved after epoch 4; 5-7 -> halved again.
        self.assertEqual(rates[:4], [1e-3] * 4)
        self.assertAlmostEqual(rates[4], 5e-4)
        self.assertAlmostEqual(rates[6], 5e-4)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 2.5e-4)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 2e-5)  # ratio kept

    def test_improvement_resets_scheduler_counter(self):
        optimizer, scheduler = self.make({"lr_scheduler": "plateau"})
        monitor = ProgressMonitor("psnr", 0.02, 100)
        psnrs = [22.0, 22.0, 22.0, 22.5, 22.5, 22.5]  # two bad, improve, two bad
        run(monitor, [(0.04, p) for p in psnrs], scheduler, optimizer)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-3)

    def test_gain_below_delta_counts_as_no_improvement(self):
        optimizer, scheduler = self.make({"lr_scheduler": "plateau"})
        monitor = ProgressMonitor("psnr", 0.02, 100)
        psnrs = [22.0, 22.005, 22.01, 22.015]  # creeping gains, each pass below 0.02 dB
        run(monitor, [(0.04, p) for p in psnrs], scheduler, optimizer)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 5e-4)

    def test_disabled_by_default_and_validated(self):
        _, scheduler = self.make({})
        self.assertIsNone(scheduler)
        with self.assertRaises(ValueError):
            self.make({"lr_scheduler": "cosine"})
        with self.assertRaises(ValueError):
            self.make({"lr_scheduler": "plateau", "lr_scheduler_patience": 0})


class SanityCheckEpochTests(unittest.TestCase):
    def test_epoch_lookup_follows_checkpoint_metric(self):
        loss = [(1, 0.043), (2, 0.0415), (3, 0.0414)]
        psnr = [(1, 21.8), (2, 22.25), (3, 21.88)]
        self.assertEqual(checkpoint_epoch_psnr("mae", loss, psnr), (3, 21.88))
        self.assertEqual(checkpoint_epoch_psnr("mae", loss, psnr, "psnr"), (2, 22.25))


if __name__ == "__main__":
    unittest.main()
