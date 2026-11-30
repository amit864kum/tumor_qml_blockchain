"""Regression checks for the M7 training objective on synthetic tensors."""

import torch
import pytest
from torch.nn import functional as F

from tfbi_hqml.losses import attention_loss, m7_loss, prediction_consistency, protected_views
from tfbi_hqml.train import augment


@pytest.mark.parametrize("include_mask,include_background", (
    (True, False), (False, True), (True, True),
))
def test_ablation_objective_enables_only_selected_terms(include_mask, include_background):
    class Model:
        def __init__(self):
            self.calls = []

        def forward_with_attention(self, images):
            logits = images.mean((2, 3)) @ images.new_tensor([
                [1., 2., 3., 4.], [2., 1., 4., 3.], [3., 4., 1., 2.],
            ])
            self.calls.append(logits)
            return logits, images[:, :1], logits.tanh()

    image = torch.randn(2, 3, 8, 8, requires_grad=True)
    masks = torch.ones(2, 1, 8, 8, dtype=torch.bool)
    available = torch.tensor([True, False])
    labels = torch.tensor([0, 1])
    settings = {
        "mask": {"lambda_mask_initial": 0.5, "dice_smoothing": 1e-6},
        "classification": {"perturbed_ce_weight_gamma": 0.5},
        "background_consistency": {
            "lambda_background_initial": 0.2, "feature_mse_weight_eta_initial": 0.1,
            "protection_region": {"tumor_dilation_radius_pixels_initial": 1,
                                  "soften_region_boundary": False},
        },
    }
    augmentation = {"random_brightness_or_contrast_limit": 0.1,
                    "gaussian_noise_sigma_on_01_scale_max": 0.01}
    model = Model()
    loss, counts = m7_loss(model, image, masks, available, labels, settings, augmentation,
                           include_mask=include_mask, include_background=include_background)
    expected = F.cross_entropy(model.calls[0], labels)
    if include_mask:
        supervised, _ = attention_loss(image[:, :1], masks, available, 1e-6)
        expected = expected + 0.5 * supervised
    if include_background:
        expected = expected + 0.5 * F.cross_entropy(model.calls[1], labels[:1])
        expected = expected + 0.2 * (
            prediction_consistency(model.calls[0][:1], model.calls[1])
            + 0.1 * F.mse_loss(model.calls[0][:1].tanh(), model.calls[1].tanh())
        )
    assert len(model.calls) == (2 if include_background else 1)
    assert counts["mask_supervised_samples"] == int(include_mask)
    assert counts["protected_view_samples"] == int(include_background)
    assert torch.allclose(loss, expected)
    loss.backward()
    assert torch.isfinite(image.grad).all()


def test_mask_supervision_skips_missing_and_vanished_targets():
    logits = torch.zeros((3, 1, 2, 2), requires_grad=True)
    masks = torch.zeros((3, 1, 8, 8), dtype=torch.bool)
    masks[0, 0, :4, :4] = True
    masks[1, 0, :4, :4] = True  # unavailable even though the placeholder is nonempty
    masks[2, 0, 7, 7] = True  # lost with nearest downsampling
    loss, count = attention_loss(logits, masks, torch.tensor([True, False, True]), 1e-6)
    assert count == 1
    loss.backward()
    assert logits.grad[0].abs().sum() > 0
    assert torch.count_nonzero(logits.grad[1:]) == 0


def test_protection_preserves_lesion_and_margin_exactly():
    image = torch.full((1, 3, 24, 24), 0.5)
    mask = torch.zeros((1, 1, 24, 24), dtype=torch.bool)
    mask[0, 0, 10:14, 10:14] = True
    result = protected_views(
        image, mask, radius=2, soften=True, contrast_limit=0.1, noise_sigma=0.01,
        generator=torch.Generator().manual_seed(17),
    )
    core = F.max_pool2d(mask.float(), 5, stride=1, padding=2).bool().expand_as(image)
    assert torch.equal(result[core], image[core])
    assert torch.any(result[~core] != image[~core])


def test_augmentation_translates_image_and_mask_together(monkeypatch):
    monkeypatch.setattr("tfbi_hqml.train.random.randint", lambda *_: 2)
    mask = torch.zeros((1, 1, 24, 24), dtype=torch.bool)
    mask[:, :, 7:12, 9:13] = True
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = (mask.float().expand(1, 3, 24, 24) - mean) / std
    settings = {
        "enabled": True, "rotation_degrees": 0, "translation_fraction": 0.2,
        "random_brightness_or_contrast_limit": 0, "gaussian_noise_sigma_on_01_scale_max": 0,
    }
    result, moved_mask = augment(image, settings, mask)
    assert not torch.equal(moved_mask, mask)
    assert torch.equal((result * std + mean)[:, :1] > 0.5, moved_mask)


def test_prediction_consistency_is_finite_for_extreme_logits():
    logits = torch.tensor([[1000.0, -1000.0]], requires_grad=True)
    assert torch.allclose(prediction_consistency(logits, logits), torch.tensor(0.0))
    loss = prediction_consistency(logits, -logits)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_m7_without_eligible_masks_keeps_original_classification_loss():
    class Model:
        calls = 0
        logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]], requires_grad=True)

        def forward_with_attention(self, images):
            self.calls += 1
            return self.logits, images[:, :1], self.logits

    model = Model()
    labels = torch.tensor([0])
    loss, counts = m7_loss(
        model, torch.zeros(1, 3, 8, 8), torch.zeros(1, 1, 8, 8, dtype=torch.bool),
        torch.tensor([False]), labels,
        {"mask": {"lambda_mask_initial": 0.5, "dice_smoothing": 1e-6}}, {},
    )
    assert model.calls == 1
    assert all(count == 0 for count in counts.values())
    assert torch.equal(loss, F.cross_entropy(model.logits, labels))
    loss.backward()
    assert model.logits.grad.abs().sum() > 0


def test_augmentation_only_retains_mask_and_perturbed_ce(monkeypatch):
    class Model:
        def __init__(self):
            self.views = []

        def forward_with_attention(self, images):
            self.views.append(images)
            logits = images.mean(dim=(1, 2, 3))[:, None] * torch.arange(1, 5)
            return logits, images[:, :1], logits.tanh()

    settings = {
        "mask": {"lambda_mask_initial": 0.5, "dice_smoothing": 1e-6},
        "classification": {"perturbed_ce_weight_gamma": 0.5},
        "background_consistency": {
            "lambda_background_initial": 0.2, "feature_mse_weight_eta_initial": 0.1,
            "protection_region": {"tumor_dilation_radius_pixels_initial": 1,
                                  "soften_region_boundary": False},
        },
    }
    augmentation = {"random_brightness_or_contrast_limit": 0.1,
                    "gaussian_noise_sigma_on_01_scale_max": 0.01}
    image = torch.zeros(1, 3, 8, 8)
    mask = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    mask[:, :, 3:5, 3:5] = True
    available, labels = torch.tensor([True]), torch.tensor([0])
    full, control = Model(), Model()
    full_loss, full_counts = m7_loss(
        full, image, mask, available, labels, settings, augmentation,
        generator=torch.Generator().manual_seed(18),
    )

    def reject_consistency(*_):
        raise AssertionError("Augmentation-only control evaluated consistency")

    monkeypatch.setattr("tfbi_hqml.losses.prediction_consistency", reject_consistency)
    control_loss, counts = m7_loss(
        control, image, mask, available, labels, settings, augmentation,
        generator=torch.Generator().manual_seed(18), include_consistency=False,
    )
    assert len(full.views) == len(control.views) == 2
    assert torch.equal(full.views[1], control.views[1])
    assert counts == full_counts
    assert counts["mask_supervised_samples"] == counts["protected_view_samples"] == 1
    supervised, _ = attention_loss(image[:, :1], mask, available, 1e-6)
    perturbed_logits = control.views[1].mean(dim=(1, 2, 3))[:, None] * torch.arange(1, 5)
    expected = (F.cross_entropy(torch.zeros(1, 4), labels)
                + 0.5 * supervised + 0.5 * F.cross_entropy(perturbed_logits, labels))
    assert torch.allclose(control_loss, expected)
    assert full_loss >= control_loss
