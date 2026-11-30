"""Arithmetic, initialization and the shared-feature training contract."""

import torch

from experiments.dataset_audit.phase7_analyze_features import paired
from experiments.dataset_audit import phase7_fixed_features as phase7


def test_parameter_counts_and_paired_initialization():
    heads = {name: phase7.make_head(name, 53) for name in phase7.PARAMETERS}
    assert {name: sum(p.numel() for p in head.parameters()) for name, head in heads.items()} == phase7.PARAMETERS
    for layer in ("project", "classifier"):
        q_layer, c_layer = (getattr(heads[name], layer) for name in ("Q4", "C4"))
        torch.testing.assert_close(q_layer.weight, c_layer.weight, atol=0, rtol=0)
        torch.testing.assert_close(q_layer.bias, c_layer.bias, atol=0, rtol=0)


def test_train_pca_has_unit_variance_and_applies_unchanged_to_validation():
    train = torch.randn((31, 24), generator=torch.Generator().manual_seed(17))
    validation = train[:3] + 10
    center, basis, scale, variance = phase7.pca(train)
    projected = (train.double() - center) @ basis / scale
    torch.testing.assert_close(projected.mean(0), torch.zeros(16, dtype=torch.float64), atol=1e-10, rtol=0)
    torch.testing.assert_close(projected.T @ projected / 30, torch.eye(16, dtype=torch.float64),
                               atol=1e-10, rtol=0)
    assert 0 < variance < 1
    torch.testing.assert_close((validation.double() - center) @ basis / scale,
                               projected[:3] + (validation.double() - train[:3].double()) @ basis / scale)


def test_fit_uses_training_only_and_checks_budget_each_step(monkeypatch):
    monkeypatch.setattr(phase7, "STEPS", 2)
    head = phase7.make_head("Q4", 17)
    before = head.representation.weights.detach().clone()
    features = torch.randn((8, 16), generator=torch.Generator().manual_seed(29))
    train = {"features": features, "target": torch.arange(8) % 4}
    checks = []
    result = phase7.fit(head, train, lambda: checks.append(True))
    assert len(checks) == 2
    assert result["last_step_loss"] > 0
    assert not torch.equal(head.representation.weights, before)


def test_extracted_targets_can_be_used_in_autograd(monkeypatch):
    monkeypatch.setattr(phase7, "STEPS", 1)
    fixture = [{"image": torch.ones(16) * index, "label": index, "sample_id": str(index)}
               for index in range(4)]
    batch = phase7.extract_features(fixture, torch.nn.Identity(), lambda: None, "synthetic")
    batch["features"] = batch["embeddings"]
    head = phase7.make_head("C4", 17)
    result = phase7.fit(head, batch, lambda: None)
    assert result["last_step_loss"] > 0


def test_confusion_and_pair_directions():
    labels = torch.tensor([0, 1, 1, 2, 3, 3])
    ranks = torch.tensor([0, 1, 2, 2, 0, 3])
    control = torch.tensor([0, 0, 2, 2, 3, 3])
    stats = phase7.all_metrics(labels, ranks)
    assert stats["confusion"] == [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [1, 0, 0, 1]]
    assert stats["class_metrics"]["meningioma"]["precision"] == 1
    assert stats["class_metrics"]["meningioma"]["recall"] == 0.5
    assert stats["class_metrics"]["pituitary"]["precision"] == 0.5
    assert stats["no_tumor_ranked_tumor"] == 1
    assert stats["balanced_accuracy"] == 0.75
    changes = paired(labels, ranks, control)
    assert changes["corrected"] == changes["new_errors"] == 1
    assert changes["by_reference_class"]["meningioma"]["corrected"] == 1
    assert changes["by_reference_class"]["no_tumor"]["new_errors"] == 1
