"""Pre-forward gate, shared workflow checks and frozen tensor parity."""

import base64
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(PROJECT), str(PROJECT / "experiments")]
from launch_research_app_20261128 import import_verified_app

frozen = import_verified_app()
from research_staging.mri_input_v1 import fixtures, input_quality, server

POLICY = {"temperature": 0.6371225080051024, "threshold": 0.6886108776539789}


@pytest.mark.parametrize("name,content,code", list(fixtures.invalid_cases()), ids=lambda item: item if isinstance(item, str) else None)
def test_invalid_image_stops_before_forward(name, content, code):
    model = Mock(side_effect=AssertionError("Forward ran on invalid input"))
    with pytest.raises(input_quality.InputRejected) as rejected:
        server.predict_slice(model, content, policy=POLICY)
    assert rejected.value.payload() == {"state": "INPUT_REJECTED", "error_code": code, "error": str(rejected.value)}
    model.assert_not_called()


@pytest.mark.parametrize("name,content,code", fixtures.review_cases(), ids=lambda item: item if isinstance(item, str) else None)
def test_review_required_stops_before_forward(name, content, code):
    model = Mock(side_effect=AssertionError("Forward ran before review"))
    with pytest.raises(input_quality.InputRejected) as rejected:
        server.predict_slice(model, content, policy=POLICY)
    assert rejected.value.payload()["state"] == "INPUT_REVIEW_REQUIRED"
    assert rejected.value.code == code
    model.assert_not_called()


@pytest.mark.parametrize("name,content", fixtures.ambiguous_cases(), ids=lambda item: item if isinstance(item, str) else None)
def test_basic_screen_does_not_claim_identification_of_noise_clipping_or_blur(name, content):
    assert input_quality.validate_slice(content).shape == (3, 224, 224)


@pytest.mark.parametrize("low_contrast,size", [(False, (600, 250)), (True, (224, 224)), (False, (224, 300))])
def test_format_qualified_tensor_and_scores_match_frozen(low_contrast, size):
    content = fixtures.encoded(fixtures.supported_pattern(size, low_contrast))
    with frozen.open_upload(content) as source:
        expected, _, _ = frozen.prepare_slice(source)
    assert torch.equal(input_quality.validate_slice(content), expected)
    model = Mock(return_value=torch.tensor([[0., 0., 0., 5.]]))
    before = frozen.predict(model, content, policy=POLICY)
    after = server.predict_slice(model, content, policy=POLICY)
    assert before == after
    assert model.call_count == 2
    assert torch.equal(model.call_args.args[0], expected.unsqueeze(0))


def test_failed_preprocessing_never_reaches_model(monkeypatch):
    content = fixtures.encoded(fixtures.supported_pattern())
    model = Mock(side_effect=AssertionError("Forward ran after failed preprocessing"))
    monkeypatch.setattr(frozen, "prepare_slice", lambda _: (torch.full((3, 224, 224), float("nan")), (0, 0), (224, 224)))
    with pytest.raises(input_quality.InputRejected, match="could not prepare") as result:
        server.predict_slice(model, content, policy=POLICY)
    assert result.value.code == "preprocessing_failed"
    model.assert_not_called()


def test_runtime_tensor_mismatch_fails_closed(monkeypatch):
    content = fixtures.encoded(fixtures.supported_pattern())
    model = Mock(side_effect=AssertionError("Forward ran with a changed tensor"))
    monkeypatch.setattr(frozen, "predict", lambda forward, *args, **kwargs: forward(torch.zeros(1, 3, 224, 224)))
    with pytest.raises(input_quality.InputRejected) as rejected:
        server.predict_slice(model, content, policy=POLICY)
    assert rejected.value.code == "preprocessing_mismatch"
    model.assert_not_called()


def test_montage_crop_checks_preserve_order_and_isolate_blank_panel():
    content, boxes = fixtures.mixed_montage()
    source_sha = sha256(content).hexdigest()
    preview = server.inspect_montage(content)
    assert preview["sha256"] == source_sha
    extracted = server.extract_panels(content, source_sha, boxes)
    assert [panel["bounds"] for panel in extracted["panels"]] == boxes
    kept1, blank, kept2 = extracted["panels"]
    assert blank["state"] == "INPUT_REJECTED" and blank["error_code"] == "constant_image"
    assert not {"png", "sha256", "scores", "abstained"}.intersection(blank)
    model = Mock(return_value=torch.tensor([[0., 0., 0., 5.]]))
    for panel in (kept1, kept2):
        image = base64.b64decode(panel["png"])
        assert panel["sha256"] == sha256(image).hexdigest()
        assert server.predict_slice(model, image, policy=POLICY)["scores"] == frozen.predict(model, image, policy=POLICY)["scores"]
    assert model.call_count == 4


def test_recognizable_montage_is_rejected_on_direct_predict():
    image = Image.new("L", (224, 112))
    for x in (0, 112):
        image.paste(fixtures.supported_pattern((112, 112)), (x, 0))
    model = Mock(side_effect=AssertionError("Forward ran on a montage"))
    with pytest.raises(input_quality.InputRejected) as rejected:
        server.predict_slice(model, fixtures.encoded(image), policy=POLICY)
    assert rejected.value.code == "montage_input"
    model.assert_not_called()


def test_abstention_keeps_scores_and_withholds_experimental_overlay(monkeypatch):
    content = fixtures.encoded(fixtures.supported_pattern())
    monkeypatch.setattr(frozen.segmentation, "slice_outlines", lambda *_, **__: (None, torch.tensor([True]), None))
    monkeypatch.setattr(frozen.segmentation, "outline_preview", lambda *_: "experimental")
    model = Mock(return_value=torch.zeros(1, 4))
    baseline = frozen.predict(model, content, area_model=object(), policy=POLICY)
    staged = server.predict_slice(model, content, area_model=object(), policy=POLICY)
    assert baseline["area"]["overlay"] == "experimental"
    assert staged["abstained"] is True and staged["scores"] == baseline["scores"]
    assert "overlay" not in staged["area"]
