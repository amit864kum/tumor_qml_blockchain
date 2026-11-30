"""Deferred tests for supplementary architecture and initialization contracts."""

import pytest
import torch

from tfbi_hqml.extended_models import (
    BudgetMatchedRepresentation, ConfigurableQuantumRepresentation, ModelSpec, build_model,
)


@pytest.mark.parametrize("wires", (2,4,6))
@pytest.mark.parametrize("layers", (1,2,4))
def test_representation_budgets_and_gradients(wires,layers):
    pytest.importorskip("pennylane")
    classical=BudgetMatchedRepresentation(wires,3*wires*layers)
    quantum=ConfigurableQuantumRepresentation(wires,layers)
    assert sum(p.numel() for p in classical.parameters())==sum(p.numel() for p in quantum.parameters())
    for representation in (classical,quantum):
        angles=torch.linspace(-.5,.5,2*wires).reshape(2,wires).requires_grad_()
        result=representation(angles)
        assert result.shape==(2,wires)
        result.square().sum().backward()
        assert torch.isfinite(angles.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in representation.parameters())


@pytest.mark.parametrize("backbone", ("resnet50","efficientnet_b0","mobilenet_v2"))
@pytest.mark.parametrize("head", ("global_linear","larger_mlp","matched_classical"))
def test_baseline_forward_and_reload(backbone,head):
    spec=ModelSpec(backbone,head)
    model=build_model(spec,pretrained=False)
    model.train_stage(fine_tune=False)
    images=torch.randn(2,3,224,224)
    result=model(images)
    assert result.shape==(2,4)
    result.square().mean().backward()
    assert model.classifier.weight.grad is not None
    restored=build_model(spec.to_dict(),pretrained=False)
    restored.load_state_dict(model.state_dict())
    model.eval(); restored.eval()
    with torch.inference_mode():
        assert torch.equal(restored(images),model(images))


def test_shared_encoder_projection_and_readout_initialization_matches():
    pytest.importorskip("pennylane")
    torch.manual_seed(29)
    classical=build_model(ModelSpec("mobilenet_v2","matched_classical",2,1),pretrained=False)
    torch.manual_seed(29)
    quantum=build_model(ModelSpec("mobilenet_v2","quantum",2,1),pretrained=False)
    for name in ("encoder","attention","projection","classifier"):
        left=getattr(classical,name).state_dict()
        right=getattr(quantum,name).state_dict()
        assert all(torch.equal(left[k],right[k]) for k in left)
    assert sum(p.numel() for p in classical.parameters())==sum(p.numel() for p in quantum.parameters())
