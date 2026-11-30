"""Check the expanded model family and protocol ablation mapping."""

from pathlib import Path

import pytest
import torch
import yaml

from tfbi_hqml.models import BACKBONES, ResNetM1
from tfbi_hqml.train import BACKGROUND_VARIANTS, MASK_VARIANTS, QUANTUM_VARIANTS


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("quantum", (False, True))
def test_spatial_backbones_freeze_finetune_and_reload(backbone, quantum, tmp_path):
    if quantum:
        pytest.importorskip("pennylane")
    torch.manual_seed(17)
    model = ResNetM1(pretrained=False, quantum=quantum, backbone=backbone)
    images = torch.randn(2, 3, 224, 224)
    model.train_stage(fine_tune=False)
    logits, attention, representation = model.forward_with_attention(images)
    assert logits.shape == representation.shape == (2, 4)
    assert attention.shape == (2, 1, 7, 7)
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    model.train_stage(fine_tune=True)
    assert all(parameter.requires_grad for parameter in model.encoder[-1].parameters())
    assert all(not parameter.requires_grad for parameter in model.encoder[:-1].parameters())
    logits = model(images)
    logits.square().mean().backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
               if parameter.grad is not None)
    assert model.attention.weight.grad.abs().sum() > 0
    assert model.encoder[-1].training
    model.eval()
    with torch.inference_mode():
        expected = model(images)
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True))
    with torch.inference_mode():
        assert torch.equal(model(images), expected)


def test_variant_flags_match_the_frozen_protocol():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    for variant, options in config["ablation"]["eight_variants"].items():
        assert (variant in QUANTUM_VARIANTS) == (options["head"] == "quantum_vqc")
        assert (variant in MASK_VARIANTS) == options["mask_supervision"]
        assert (variant in BACKGROUND_VARIANTS) == options["background_consistency"]
