"""Deterministic, nonpatient images for the input-safety checks."""

from io import BytesIO
import struct
from zlib import crc32

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from tfbi_hqml import mri_app as frozen


def encoded(image, format_name="PNG", **options):
    data = BytesIO()
    image.save(data, format=format_name, **options)
    return data.getvalue()


def supported_pattern(size=(224, 224), low_contrast=False):
    image = Image.new("L", size, 110 if low_contrast else 0)
    width, height = size
    ImageDraw.Draw(image).ellipse((width // 4, height // 4, width * 3 // 4, height * 3 // 4),
                                  fill=127 if low_contrast else 170)
    return image


def invalid_cases():
    pattern = supported_pattern()
    png = encoded(pattern)
    jpeg = encoded(pattern, "JPEG")
    sparse = Image.new("L", (224, 224), 2)
    sparse.putpixel((19, 12), 255)
    near = supported_pattern(low_contrast=True).point(lambda p: p // 12)
    malformed = b"\x89PNG\r\n\x1a\n" + b"invalid" + png[-12:]
    ihdr = png[12:16] + bytes(4) + png[20:29]
    zero_width = png[:12] + ihdr + struct.pack(">I", crc32(ihdr)) + png[33:]
    corrupted = bytearray(png)
    corrupted[png.index(b"IDAT") + 10] ^= 1
    yield from (
        ("black PNG", encoded(Image.new("L", (224, 224), 0)), "constant_image"),
        ("white PNG", encoded(Image.new("L", (224, 224), 255)), "constant_image"),
        ("gray PNG", encoded(Image.new("L", (224, 224), 128)), "constant_image"),
        ("near-uniform PNG", encoded(near), "insufficient_image_information"),
        ("isolated bright pixel", encoded(sparse), "insufficient_image_information"),
        ("empty upload", b"", "empty_upload"),
        ("zero-width PNG", zero_width, "corrupt_image"),
        ("malformed PNG", malformed, "corrupt_image"),
        ("PNG integrity error", bytes(corrupted), "corrupt_image"),
        ("truncated PNG", png[:-8], "corrupt_image"),
        ("truncated JPEG", jpeg[:-8], "corrupt_image"),
        ("truncated JPEG with terminator", jpeg[:250] + b"\xff\xd9", "corrupt_image"),
        ("unsupported GIF", encoded(pattern, "GIF"), "unsupported_format"),
        ("excess upload bytes", bytes(frozen.MAX_UPLOAD + 1), "file_too_large"),
        ("excess pixel count", encoded(Image.new("L", (4097, 4097))), "unsupported_image_size"),
        ("animated PNG", encoded(pattern, save_all=True, append_images=[Image.new("L", pattern.size, 80)]), "unsupported_image_size"),
        ("undersized image", encoded(Image.new("L", (15, 128))), "unsupported_dimensions"),
        ("excess edge length", encoded(Image.new("L", (4097, 16))), "unsupported_dimensions"),
    )


def review_cases():
    indices = np.indices((1024, 1024)).sum(axis=0) % 2
    high_frequency = Image.fromarray((95 + 64 * indices).astype(np.uint8))
    rgba = supported_pattern().convert("RGBA")
    rgba.putalpha(0)
    return (
        ("extreme aspect ratio", encoded(supported_pattern((16, 320))), "unsupported_aspect_ratio"),
        ("transparency", encoded(rgba), "unsupported_transparency"),
        ("detail lost during resizing", encoded(high_frequency), "preprocessing_lost_detail"),
    )


def ambiguous_cases():
    noise = np.random.default_rng(20261129).integers(0, 256, (224, 224), dtype=np.uint8)
    clipped = supported_pattern().point(lambda value: 255 if value else 0)
    blurred = supported_pattern().filter(ImageFilter.GaussianBlur(radius=32))
    return (
        ("synthetic extreme noise", encoded(Image.fromarray(noise))),
        ("binary clipping pattern", encoded(clipped)),
        ("blurred low-frequency pattern", encoded(blurred)),
    )


def mixed_montage():
    return_image = Image.new("L", (336, 224))
    return_image.paste(supported_pattern((112, 224)), (0, 0))
    return_image.paste(supported_pattern((112, 224), low_contrast=True), (224, 0))
    return encoded(return_image), [[0, 0, 112, 224], [112, 0, 224, 224], [224, 0, 336, 224]]
