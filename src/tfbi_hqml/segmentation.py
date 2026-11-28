"""Research-only tumor segmentation and slice area measurement."""

import base64
import io

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

from .data import IMAGE_MEAN, IMAGE_STD


SIZE = 112


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.ReLU(),
    )


class TumorSegmenter(nn.Module):
    """Small two-level U-Net for the audited 2D slice cohort."""

    def __init__(self):
        super().__init__()
        self.first = block(1, 12)
        self.second = block(12, 24)
        self.bottom = block(24, 32)
        self.up_second = block(56, 24)
        self.up_first = block(36, 12)
        self.output = nn.Conv2d(12, 1, 1)

    def forward(self, image):
        first = self.first(image)
        second = self.second(F.max_pool2d(first, 2))
        bottom = self.bottom(F.max_pool2d(second, 2))
        up = self.up_second(torch.cat((F.interpolate(bottom, scale_factor=2, mode="nearest"), second), dim=1))
        up = self.up_first(torch.cat((F.interpolate(up, scale_factor=2, mode="nearest"), first), dim=1))
        return self.output(up)


def segmentation_input(image):
    grayscale = image[..., :1, :, :] * IMAGE_STD[:1].to(image) + IMAGE_MEAN[:1].to(image)
    batch = grayscale.reshape(-1, 1, *grayscale.shape[-2:])
    return F.interpolate(batch, size=(SIZE, SIZE), mode="bilinear", align_corners=False)


def tumor_predictions(model, image):
    inputs = (segmentation_input(image).clamp(0, 1) * 255).round() / 255
    logits = model(inputs)
    return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False) > 0


def brain_outline(grayscale):
    """Unvalidated intensity-based candidate, for comparison with reference masks."""
    values = np.asarray(grayscale, dtype=np.uint8)
    hist = np.bincount(values.ravel(), minlength=256).astype(float)
    weight = hist.cumsum()
    weighted = (hist * np.arange(256)).cumsum()
    between = np.zeros(256)
    valid = (weight > 0) & (weight < values.size)
    between[valid] = (weighted[-1] * weight[valid] - weighted[valid] * values.size) ** 2 / (
        weight[valid] * (values.size - weight[valid])
    )
    if not valid.any():
        return np.zeros_like(values, dtype=bool)
    labels, count = ndimage.label(values > between.argmax())
    if not count:
        return np.zeros_like(values, dtype=bool)
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return ndimage.binary_fill_holes(labels == largest)


def area_percentage(tumor, brain):
    """Return a 2D area percentage only when both outlines are usable."""
    if tumor.shape != brain.shape or not tumor.any() or not brain.any():
        return None
    inside = np.count_nonzero(tumor & brain)
    if inside != np.count_nonzero(tumor):
        return None
    return 100 * inside / np.count_nonzero(brain)


@torch.inference_mode()
def slice_outlines(model, image, offset, size, *, extract_brain=False):
    x, y = offset
    width, height = size
    region = np.s_[y:y+height, x:x+width]
    gray = (image[0] * IMAGE_STD[0] + IMAGE_MEAN[0]).clamp(0, 1)
    gray = Image.fromarray((gray[region] * 255).round().byte().numpy())
    tumor = tumor_predictions(model, image)[0, 0].numpy()[region]
    brain = brain_outline(gray) if extract_brain else None
    return gray, tumor, brain


def outline_preview(grayscale, tumor, brain=None):
    image = grayscale.convert("RGB")
    masks = [(tumor, "#ffb548")]
    if brain is not None:
        masks.append((brain, "#37e6cc"))
    for mask, color in masks:
        binary = Image.fromarray(mask.astype(np.uint8) * 255)
        eroded = np.asarray(binary.filter(ImageFilter.MinFilter(3))) > 0
        edge = Image.fromarray((mask & ~eroded).astype(np.uint8) * 255)
        image.paste(color, mask=edge)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")
