"""Deterministic raster integrity and information checks for staging v1."""

from contextlib import contextmanager
from io import BytesIO
from struct import error as StructError

import torch
from PIL import Image, ImageFile

from tfbi_hqml import mri_app as frozen
from tfbi_hqml.data import IMAGE_STD


MAX_EDGE = 4096
MIN_EDGE = frozen.MIN_PANEL_EDGE
MODEL_EDGE = 224
MAX_NEAR_CONSTANT_SPAN = 4
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"


class InputRejected(ValueError):
    """A user-facing input failure, before any classifier invocation."""

    def __init__(self, code, message, *, http_status=422, review=False):
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.state = "INPUT_REVIEW_REQUIRED" if review else "INPUT_REJECTED"

    def payload(self):
        return {"state": self.state, "error_code": self.code, "error": str(self)}


def invalid_file():
    return InputRejected("corrupt_image", "The image is incomplete or damaged. Re-export the original as JPEG or PNG.")


@contextmanager
def open_checked_upload(content):
    """Reuse the verified decoder limits and require a complete raster decode."""
    if not content:
        raise InputRejected("empty_upload", "Select a nonempty JPEG or PNG.", http_status=400)
    if len(content) > frozen.MAX_UPLOAD:
        raise InputRejected("file_too_large", "Choose a JPEG or PNG up to 8 MiB.", http_status=413)
    is_png = content.startswith(PNG_SIGNATURE)
    is_jpeg = content.startswith(b"\xff\xd8")
    if not (is_png or is_jpeg):
        raise InputRejected("unsupported_format", "Choose a readable JPEG or PNG. DICOM and other formats are unsupported.", http_status=415)
    if not content.endswith(PNG_END if is_png else b"\xff\xd9"):
        raise invalid_file()
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError("The staging decoder must use strict truncation checks.")

    try:
        with frozen.open_upload(content) as source:
            if min(source.size) < MIN_EDGE or max(source.size) > MAX_EDGE:
                raise InputRejected("unsupported_dimensions", f"Use image edges between {MIN_EDGE} and {MAX_EDGE} pixels.")
            if is_png:
                # Pillow verify consumes the decoder stream, so verify a separate handle.
                with Image.open(BytesIO(content), formats=("PNG",)) as verifier:
                    verifier.verify()
            source.load()
            if ("A" in source.getbands() or "transparency" in source.info):
                with source.convert("RGBA") as rgba:
                    if rgba.getchannel("A").getextrema()[0] < 255:
                        raise InputRejected("unsupported_transparency", "Export an opaque image of the original slice and review it before trying again.", review=True)
            yield source
    except InputRejected:
        raise
    except Image.DecompressionBombError as exc:
        raise InputRejected("unsupported_image_size", "Use one frame with at most 16 megapixels.") from exc
    except (OSError, SyntaxError, StructError, ValueError) as exc:
        if str(exc).startswith("Use one JPEG or PNG frame") or isinstance(exc.__cause__, Image.DecompressionBombError):
            raise InputRejected("unsupported_image_size", "Use one JPEG or PNG frame with at most 16 megapixels.") from exc
        raise invalid_file() from exc


def validate_pixels(source):
    """Reject only grossly uninformative grayscale content."""
    with source.convert("L") as gray:
        lo, hi = gray.getextrema()
        if hi == lo:
            raise InputRejected("constant_image", "The image is blank or uniform. Upload an original slice with visible detail.")
        histogram = gray.histogram()
    pixels = source.width * source.height
    dominant = max(sum(histogram[i:i + 3]) for i in range(254))
    if hi - lo <= MAX_NEAR_CONSTANT_SPAN or (pixels - dominant) * 10_000 <= pixels:
        raise InputRejected("insufficient_image_information", "The image has almost no grayscale detail. Check the export and upload the original slice.")


def validate_slice(content):
    """Return the exact frozen model tensor for a slice that passes basic checks."""
    with open_checked_upload(content) as source:
        validate_pixels(source)
        if frozen.looks_like_montage(source):
            raise InputRejected("montage_input", "This image appears to contain multiple panels. Upload one original MRI slice or open the montage review.")
        if round(MODEL_EDGE * min(source.size) / max(source.size)) < MIN_EDGE:
            raise InputRejected("unsupported_aspect_ratio", "The slice is too narrow after resizing. Upload a complete slice or review the crop.", review=True)
        try:
            tensor, (left, top), (width, height) = frozen.prepare_slice(source)
        except (OSError, ValueError, RuntimeError) as exc:
            raise InputRejected("preprocessing_failed", "The app could not prepare the slice. Re-export the original image and review it.", review=True) from exc

    if (tensor.shape != (3, MODEL_EDGE, MODEL_EDGE) or tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all() or not (MIN_EDGE <= width <= MODEL_EDGE and MIN_EDGE <= height <= MODEL_EDGE)
            or not (0 <= left <= MODEL_EDGE - width and 0 <= top <= MODEL_EDGE - height)):
        raise InputRejected("preprocessing_failed", "The app could not prepare a usable slice. Review the original export.", review=True)
    region = tensor[0, top:top + height, left:left + width]
    span = round(float((region.max() - region.min()) * (IMAGE_STD[0, 0, 0] * 255)))
    if span <= MAX_NEAR_CONSTANT_SPAN:
        raise InputRejected("preprocessing_lost_detail", "Almost no grayscale detail remains after resizing. Review the export and upload a complete original slice.", review=True)
    return tensor
