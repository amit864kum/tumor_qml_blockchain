import pytest
import torch

from experiments.dataset_audit.run_m02_meningioma_margin import margin_penalty


def test_margin_uses_strongest_rival_and_all_eligible_rows():
    logits = torch.tensor([[0.0, 0.5, 1.0, -1.0], [8.0, 0.0, 1.0, 2.0],
                           [0.0, 4.0, 1.0, 2.0]], requires_grad=True)
    eligible = torch.tensor([True, False, True])
    penalty = margin_penalty(logits, eligible)
    assert penalty.item() == pytest.approx(0.75)
    penalty.backward()
    expected = torch.tensor([[0.0, -0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0],
                             [0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(logits.grad, expected)


def test_margin_has_zero_loss_and_gradients_without_meningioma():
    values = torch.ones((2, 4), requires_grad=True)
    penalty = margin_penalty(values, torch.tensor([False, False]))
    assert penalty.item() == 0.0
    penalty.backward()
    torch.testing.assert_close(values.grad, torch.zeros_like(values))
