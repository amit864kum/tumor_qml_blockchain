from time import perf_counter

import pytest
import torch

from experiments.dataset_audit import run_resolution_colab as colab


def test_colab_epoch_checkpoint_restores_identical_training_order_and_weights(monkeypatch, tmp_path):
    class TinyModel(torch.nn.Linear):
        def train_stage(self, *, fine_tune):
            self.train()

    def initialize(device):
        torch.manual_seed(53)
        model = TinyModel(1, 4).to(device)
        return model, torch.optim.AdamW(model.parameters())

    original_epoch = colab.train_epoch
    calls = []

    def interrupt_second_epoch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError("Synthetic disconnect")
        return original_epoch(*args, **kwargs)

    images = [{"image": torch.tensor([float(i)]), "label": i % 4} for i in range(7)]
    device = torch.device("cpu")
    monkeypatch.setattr(colab, "initialized_pilot", initialize)
    saved = tmp_path / "interrupted"
    with monkeypatch.context() as recovery:
        recovery.setattr(colab, "train_epoch", interrupt_second_epoch)
        with pytest.raises(InterruptedError, match="Synthetic disconnect"):
            colab.fit_arm(224, images, device, saved, perf_counter() + 60)
    checkpoint = torch.load(saved / "last_epoch.pt", map_location="cpu", weights_only=True)
    assert [entry["epoch"] for entry in checkpoint["history"]] == [1]

    regular = tmp_path / "uninterrupted"
    resumed = colab.fit_arm(224, images, device, saved, perf_counter() + 60)
    uninterrupted = colab.fit_arm(224, images, device, regular, perf_counter() + 60)
    assert len(resumed["history"]) == len(uninterrupted["history"]) == 6
    assert [row["train_cross_entropy"] for row in resumed["history"]] == [
        row["train_cross_entropy"] for row in uninterrupted["history"]
    ]
    left = torch.load(saved / "epoch_6.pt", map_location="cpu", weights_only=True)
    right = torch.load(regular / "epoch_6.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(left[name], right[name]) for name in left)
