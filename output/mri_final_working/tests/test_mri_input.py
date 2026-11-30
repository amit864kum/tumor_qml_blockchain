"""Tests for single-slice upload handling and runtime checkpoint identity."""

import base64
import io
from hashlib import sha256

import pytest
from PIL import Image, ImageDraw

from tfbi_hqml.mri_app import checkpoint_status, extract_panels, inspect_montage, png_bytes, predict, verify_frozen_default
from tfbi_hqml.mri_input import MontageInputError, looks_like_montage
from tfbi_hqml.research_io import write_json


@pytest.mark.parametrize("columns,rows,background", [(4, 2, 0), (1, 2, 0), (2, 1, 255)])
def test_rejects_separated_montages_before_model_inference(columns, rows, background):
    image = Image.new("L", (columns * 112, rows * 112), background)
    painter = ImageDraw.Draw(image)
    for row in range(rows):
        for column in range(columns):
            x, y = column * 112, row * 112
            painter.ellipse((x + 14, y + 10, x + 98, y + 102), fill=120)
    content = io.BytesIO()
    image.save(content, format="PNG")

    def model(_):
        pytest.fail("A rejected montage reached the classifier")

    with pytest.raises(MontageInputError, match="Upload one original MRI slice"):
        predict(model, content.getvalue())


@pytest.mark.parametrize("background", [0, 255])
def test_single_slice_with_wide_padding_remains_supported(background):
    image = Image.new("L", (300, 192), background)
    ImageDraw.Draw(image).ellipse((80, 16, 220, 176), fill=105)
    assert not looks_like_montage(image)


def test_review_and_extraction_use_original_pixels():
    original = Image.new("RGB", (960, 520))
    painter = ImageDraw.Draw(original)
    painter.ellipse((28, 38, 419, 482), fill=(100, 145, 220))
    painter.ellipse((514, 35, 915, 475), fill=(120, 170, 90))
    content = png_bytes(original)
    review = inspect_montage(content)
    assert (review["width"], review["height"]) == original.size
    assert len(review["suggestions"]) == 2
    expected = original.convert("L")
    with Image.open(io.BytesIO(base64.b64decode(review["preview"]))) as preview:
        assert preview.tobytes() == expected.tobytes()
    boxes = [[20, 30, 450, 500], [490, 20, 930, 501]]
    output = extract_panels(content, review["sha256"], boxes)
    assert output["source_sha256"] == sha256(content).hexdigest()
    for bounds, panel in zip(boxes, output["panels"], strict=True):
        png = base64.b64decode(panel["png"])
        assert panel["bounds"] == bounds
        assert panel["sha256"] == sha256(png).hexdigest()
        with Image.open(io.BytesIO(png)) as crop:
            assert crop.size == expected.crop(bounds).size
            assert crop.tobytes() == expected.crop(bounds).tobytes()


@pytest.mark.parametrize("boxes, message", [
    ([], "between 1 and 12"),
    ([[0, 0, 32, 32]] * 13, "between 1 and 12"),
    ([[False, 0, 32, 32]], "integer"),
    ([[20, 20, 200, 200]], "inside the source"),
    ([[1, 1, 12, 12]], "at least 16"),
    ([[0, 0, 32, 32], [16, 16, 48, 48]], "overlaps"),
])
def test_invalid_montage_boundaries_are_rejected(boxes, message):
    content = png_bytes(Image.new("L", (60, 60)))
    with pytest.raises(ValueError, match=message):
        extract_panels(content, sha256(content).hexdigest(), boxes)


def test_cannot_extract_from_a_different_montage_after_review():
    content = png_bytes(Image.new("L", (60, 60)))
    with pytest.raises(ValueError, match="The source changed"):
        extract_panels(content, "0" * 64, [[0, 0, 32, 32]])


def test_runtime_checkpoint_identity_requires_both_run_and_digest(tmp_path):
    name, relative, value = "resnet50_M8_seed53", "runs/best.pt", "a" * 64
    assert checkpoint_status(tmp_path, name, value)["matches_frozen_checkpoint"] is None
    write_json(tmp_path / "reproducibility/mri_research_freeze.json", {
        "installed_application": {"run_id": name, "checkpoint": relative},
        "file_sha256": {relative: value},
    })
    assert checkpoint_status(tmp_path, name, value)["matches_frozen_checkpoint"] is True
    assert checkpoint_status(tmp_path, name, "b" * 64)["matches_frozen_checkpoint"] is False
    assert checkpoint_status(tmp_path, "resnet50_M8_seed17", value)["matches_frozen_checkpoint"] is False


def test_default_startup_requires_the_exact_frozen_policy(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_bytes(b'{"threshold":0.6886}')
    approved = sha256(policy.read_bytes()).hexdigest()
    release_path = tmp_path / "reproducibility/mri_research_freeze.json"
    write_json(release_path, {"installed_application": {"policy_file": "policy.json"},
                              "file_sha256": {"policy.json": approved}})
    status = {"matches_frozen_checkpoint": True}
    assert verify_frozen_default(tmp_path, status, policy) == {
        "policy_sha256": approved, "matches_frozen_policy": True,
    }
    policy.write_bytes(b'{"threshold":0.6887}')
    with pytest.raises(ValueError, match="uncertainty policy differs"):
        verify_frozen_default(tmp_path, status, policy)


@pytest.mark.parametrize("checkpoint_match", [False, None])
def test_default_startup_rejects_missing_or_wrong_checkpoint_proof(tmp_path, checkpoint_match):
    with pytest.raises(ValueError, match="checkpoint recorded in the research freeze"):
        verify_frozen_default(tmp_path, {"matches_frozen_checkpoint": checkpoint_match}, tmp_path / "policy.json")


@pytest.mark.parametrize("format_name", ["GIF", "TIFF", "animated_png", "truncated_jpeg"])
def test_unsupported_or_corrupt_images_never_reach_classifier_or_montage_review(format_name):
    image = Image.new("L", (32, 32), color=120)
    content = io.BytesIO()
    if format_name == "animated_png":
        image.save(content, format="PNG", save_all=True, append_images=[Image.new("L", image.size, 60)])
    elif format_name == "truncated_jpeg":
        image.save(content, format="JPEG")
        content.truncate(100)
    else:
        image.save(content, format=format_name)

    def classifier(_):
        pytest.fail("An unsupported upload reached the classifier")

    with pytest.raises(ValueError, match="JPEG or PNG"):
        predict(classifier, content.getvalue())
    with pytest.raises(ValueError, match="JPEG or PNG"):
        inspect_montage(content.getvalue())
