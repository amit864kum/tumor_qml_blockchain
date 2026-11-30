from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tfbi_hqml.losses import eligible_window_loss
from tfbi_hqml.train import train


def test_final_partial_batch_cross_entropy_and_gradient():
    logits = torch.linspace(-1, 1, 44).reshape(11, 4).requires_grad_()
    labels = torch.arange(11) % 4
    loss = F.cross_entropy(logits, labels, reduction="none")
    batches = loss.split([4, 4, 3])
    legacy = sum(b.mean() for b in batches) / len(batches)
    corrected = eligible_window_loss([{"base_ce": (b.mean(), len(b))} for b in batches])
    assert torch.allclose(corrected, loss.mean())
    actual, = torch.autograd.grad(corrected, logits, retain_graph=True)
    expected, = torch.autograd.grad(loss.mean(), logits, retain_graph=True)
    assert torch.allclose(actual, expected)
    gradient, = torch.autograd.grad(legacy, loss)
    assert torch.allclose(gradient[-1] / gradient[0], torch.tensor(4 / 3))


def test_auxiliary_denominators_follow_each_term_and_skip_empty_batches():
    base = torch.tensor([1., 2., 3., 4., 5., 6., 7.], requires_grad=True)
    mask = torch.tensor([8., 9.], requires_grad=True)
    protected = torch.tensor([2., 6., 11.], requires_grad=True)
    ignored = torch.tensor(100.)
    combined = eligible_window_loss([
        {"base_ce": (base[:4].mean(), 4), "mask": (ignored, 0),
         "protected_ce": (protected[:2].mean(), 2), "consistency": (protected[:2].mean() * .5, 2)},
        {"base_ce": (base[4:].mean(), 3), "mask": (mask.mean(), 2),
         "protected_ce": (protected[2:].mean(), 1), "consistency": (protected[2:].mean() * .5, 1)},
    ])
    assert torch.allclose(combined, base.mean() + mask.mean() + 1.5 * protected.mean())
    combined.backward()
    assert torch.allclose(base.grad, torch.full_like(base, 1 / 7))
    assert torch.allclose(mask.grad, torch.full_like(mask, .5))
    assert torch.allclose(protected.grad, torch.full_like(protected, .5))


def test_experimental_mode_rejects_output_outside_isolated_tree(tmp_path):
    root = Path(__file__).resolve().parents[1]
    args = SimpleNamespace(variant="M8", config=root / "config.yaml", epochs=None,
                           run_dir=tmp_path / "run", experimental_window_loss=True)
    with pytest.raises(ValueError, match="new directory under experiments/future_runs"):
        train(args)
    assert not args.run_dir.exists()
