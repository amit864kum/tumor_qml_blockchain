"""Synthetic checks for the four-qubit representation."""

import pytest
import torch

from tfbi_hqml.models import QuantumRepresentation


def test_quantum_forward_backward_and_checkpoint(tmp_path):
    pytest.importorskip("pennylane")
    torch.manual_seed(17)
    head = QuantumRepresentation()
    angles = torch.tensor([[0.11, -0.22, 0.37, 0.49], [0.62, 0.78, -0.94, 0.32]],
                          requires_grad=True)
    representation = head(angles)
    assert representation.shape == (2, 4)
    assert representation.dtype == angles.dtype
    assert torch.all(representation.abs() <= 1.000001)
    (representation * torch.arange(1, 5)).sum().backward()
    assert head.weights.numel() == 24
    assert torch.isfinite(head.weights.grad).all()
    assert head.weights.grad.abs().max() > 1e-5
    assert torch.allclose(head.weights.grad[1, :, 2], torch.zeros(4), atol=1e-6)
    assert torch.isfinite(angles.grad).all() and angles.grad.abs().max() > 1e-5

    path = tmp_path / "head.pt"
    torch.save(head.state_dict(), path)
    restored = QuantumRepresentation()
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.inference_mode():
        assert torch.allclose(restored(angles.detach()), representation.detach())
