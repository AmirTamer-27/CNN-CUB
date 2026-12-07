"""Early stopping and best-weight saving in fit(), with scripted validation accuracies."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from src.training.trainer import fit


def scripted_fit(accuracies, **overrides):
    """Run fit() where epoch i has validation accuracy accuracies[i]."""
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    calls = iter(range(len(accuracies)))
    seen = {}

    def fake_train(model, *args, **kwargs):
        # Encode the epoch in the weight so we can tell which epoch was saved.
        with torch.no_grad():
            model.weight.fill_(float(next(calls)))
        return {"loss": 0.0, "accuracy": 0.0, "macro_recall": 0.0}

    def fake_validate(model, *args, **kwargs):
        epoch = int(model.weight.item())
        return {"loss": 1.0, "accuracy": accuracies[epoch], "macro_recall": 0.0}

    config = dict(epochs=len(accuracies), num_classes=2, run_name="t", **overrides)
    result = {}
    with patch("src.training.trainer.train_one_epoch", fake_train), \
            patch("src.training.trainer.validate", fake_validate):
        history = fit(model, None, None, None, optimizer, torch.device("cpu"),
                      config, result=result)
    return history, result


class EarlyStoppingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.original = os.getcwd()
        os.chdir(self.directory.name)

    def tearDown(self):
        os.chdir(self.original)
        self.directory.cleanup()

    def test_stops_after_patience_epochs_without_gain_above_min_delta(self):
        # Best at epoch 2 (50.0); later gains are all below min_delta.
        history, result = scripted_fit(
            [40, 50, 50.1, 50.1, 50.1, 50.1, 50.1, 60],
            early_stopping_patience=3, early_stopping_min_delta=0.2)
        self.assertEqual(len(history), 5)          # epochs 3, 4, 5 are the 3 misses
        self.assertTrue(result["stopped_early"])
        self.assertEqual(result["stopped_epoch"], 5)

    def test_gain_above_min_delta_resets_counter(self):
        history, result = scripted_fit(
            [40, 40, 41, 41, 41, 42, 42, 42],
            early_stopping_patience=3, early_stopping_min_delta=0.2)
        self.assertEqual(len(history), 8)
        self.assertFalse(result["stopped_early"])

    def test_without_patience_every_epoch_runs(self):
        history, result = scripted_fit([50, 40, 40, 40, 40, 40, 40, 40])
        self.assertEqual(len(history), 8)
        self.assertFalse(result["stopped_early"])
        self.assertIsNone(result["best_checkpoint"])
        self.assertFalse(Path("outputs").exists())

    def test_checkpoint_holds_best_epoch_weights_not_last(self):
        history, result = scripted_fit(
            [40, 55, 50, 45, 44], save_best_weights=True)
        self.assertEqual(result["best_epoch"], 2)
        state = torch.load(result["best_checkpoint"], weights_only=True)
        self.assertEqual(state["weight"].item(), 1.0)   # epoch index 1 = epoch 2
        self.assertTrue(result["best_checkpoint"].endswith("t_best.pth"))

    def test_small_strict_gain_is_saved_even_if_below_min_delta(self):
        _, result = scripted_fit(
            [50, 50.1, 50.1], save_best_weights=True,
            early_stopping_patience=5, early_stopping_min_delta=0.2)
        self.assertEqual(result["best_epoch"], 2)


if __name__ == "__main__":
    unittest.main()
