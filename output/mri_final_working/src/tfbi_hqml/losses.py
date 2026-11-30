"""Shared mask supervision and lesion-protected training objective."""

import math

import torch
from torch.nn import functional as F


def attention_loss(attention_logits, masks, available, smoothing):
    target = F.interpolate(masks.float(), size=attention_logits.shape[-2:], mode="nearest")
    eligible = available & target.flatten(1).any(dim=1)
    if not eligible.any():
        return attention_logits.sum() * 0, 0
    logits = attention_logits[eligible]
    target = target[eligible]
    prediction = logits.sigmoid().flatten(1)
    flat_target = target.flatten(1)
    dice = (2 * (prediction * flat_target).sum(1) + smoothing) / (
        prediction.sum(1) + flat_target.sum(1) + smoothing
    )
    return F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean(), len(logits)


def protected_views(images, masks, *, radius, soften, contrast_limit, noise_sigma, generator=None):
    """Perturb [0, 1] images while preserving the binary mask and its margin."""
    core = F.max_pool2d(masks.float(), kernel_size=2 * radius + 1, stride=1, padding=radius)
    if soften:
        # Taper only outside the protected core, over at most three pixels.
        taper = F.avg_pool2d(core, kernel_size=7, stride=1, padding=3)
        protection = torch.maximum(core, taper)
    else:
        protection = core
    contrast = 1 + images.new_empty((len(images), 1, 1, 1)).uniform_(
        -contrast_limit, contrast_limit, generator=generator
    )
    center = images.mean(dim=(-2, -1), keepdim=True)
    noise = noise_sigma * torch.randn(
        images[:, :1].shape, dtype=images.dtype, device=images.device, generator=generator
    )
    transformed = ((images - center) * contrast + center + noise).clamp(0, 1)
    return torch.where(core.bool(), images, torch.lerp(transformed, images, protection))


def prediction_consistency(original_logits, perturbed_logits):
    original = original_logits.log_softmax(dim=1)
    perturbed = perturbed_logits.log_softmax(dim=1)
    midpoint = torch.logaddexp(original, perturbed) - math.log(2)
    return 0.5 * (
        (original.exp() * (original - midpoint)).sum(1)
        + (perturbed.exp() * (perturbed - midpoint)).sum(1)
    ).mean()


def m7_loss(model, images, masks, available, labels, loss_settings, augmentation_settings,
            *, generator=None, include_consistency=True, include_mask=True,
            include_background=True):
    logits, attention_logits, features = model.forward_with_attention(images)
    mask = loss_settings["mask"]
    loss = F.cross_entropy(logits, labels)
    if include_mask:
        supervision, supervised_count = attention_loss(
            attention_logits, masks, available, mask["dice_smoothing"]
        )
        loss = loss + mask["lambda_mask_initial"] * supervision
        grid_count = supervised_count
    else:
        supervised_count = 0
        grid_masks = F.interpolate(masks.float(), size=attention_logits.shape[-2:],
                                   mode="nearest")
        grid_count = int((available & grid_masks.flatten(1).any(dim=1)).sum().item())

    eligible = available & masks.flatten(1).any(dim=1)
    paired_count = int(eligible.sum().item())
    counts = {
        "mask_supervised_samples": supervised_count,
        "protected_view_samples": paired_count if include_background else 0,
        "vanished_on_attention_grid": paired_count - grid_count,
        "vanished_after_augmentation": int(available.sum().item()) - paired_count,
    }
    if not include_background or not paired_count:
        return loss, counts
    settings = loss_settings["background_consistency"]
    protection = settings["protection_region"]
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    transformed = protected_views(
        images[eligible] * std + mean, masks[eligible],
        radius=protection["tumor_dilation_radius_pixels_initial"],
        soften=protection["soften_region_boundary"],
        contrast_limit=augmentation_settings["random_brightness_or_contrast_limit"],
        noise_sigma=augmentation_settings["gaussian_noise_sigma_on_01_scale_max"],
        generator=generator,
    )
    perturbed_logits, _, perturbed_features = model.forward_with_attention((transformed - mean) / std)
    gamma = loss_settings["classification"]["perturbed_ce_weight_gamma"]
    loss = loss + gamma * F.cross_entropy(perturbed_logits, labels[eligible])
    if include_consistency:
        consistency = prediction_consistency(logits[eligible], perturbed_logits)
        consistency = consistency + settings["feature_mse_weight_eta_initial"] * F.mse_loss(
            features[eligible], perturbed_features
        )
        loss = loss + settings["lambda_background_initial"] * consistency
    return loss, counts
