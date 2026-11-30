"""Conservative checks for uploads that resemble a panel montage."""

import numpy as np
from PIL import Image


class MontageInputError(ValueError):
    """Raised when a single image file appears to contain multiple slices."""


def _foreground_bands(mask):
    length = mask.shape[1]
    occupied = np.flatnonzero(mask.mean(axis=0) > 0.015)
    if not occupied.size:
        return []
    gaps = np.flatnonzero(np.diff(occupied) > max(3, round(length * 0.025))) + 1
    return [(int(band[0]), int(band[-1]) + 1) for band in np.split(occupied, gaps)
            if band[-1] - band[0] + 1 >= max(12, round(length * 0.10))]


def propose_panels(source):
    """Propose source-pixel boxes for a recognizable, uniform-background grid."""
    gray = source.convert("L")
    gray.thumbnail((384, 384), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    background = np.median(border)
    if np.mean(np.abs(border - background) <= 12) < 0.85:
        return []
    foreground = np.abs(pixels - background) > 26
    columns, rows = _foreground_bands(foreground), _foreground_bands(foreground.T)
    if len(columns) < 2 and len(rows) < 2:
        return []
    panels = {}
    for i, (top, bottom) in enumerate(rows):
        for j, (left, right) in enumerate(columns):
            cell = foreground[top:bottom, left:right]
            y, x = np.nonzero(cell)
            if not len(x):
                continue
            width, height = x.max() - x.min() + 1, y.max() - y.min() + 1
            if (min(width, height) >= 16 and 0.55 <= width / height <= 1.82
                    and len(x) / (width * height) >= 0.25):
                panels[i, j] = (width, height)
    adjacent = False
    for (i, j), (width, height) in panels.items():
        for neighbor in ((i + 1, j), (i, j + 1)):
            if neighbor in panels:
                other_width, other_height = panels[neighbor]
                if (min(width, other_width) / max(width, other_width) >= 0.65
                        and min(height, other_height) / max(height, other_height) >= 0.65):
                    adjacent = True
    if not adjacent:
        return []
    x_edges = _panel_edges(columns, gray.width, source.width)
    y_edges = _panel_edges(rows, gray.height, source.height)
    return [[x_edges[j], y_edges[i], x_edges[j + 1], y_edges[i + 1]] for i, j in panels]


def _panel_edges(bands, preview_length, source_length):
    return [0, *(round((end + start) * source_length / (2 * preview_length))
                 for (_, end), (start, _) in zip(bands, bands[1:])), source_length]


def looks_like_montage(source):
    """Recognize similarly sized, separate panels on a mostly uniform background."""
    return bool(propose_panels(source))
