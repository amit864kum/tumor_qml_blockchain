"""Regression checks for the slice area calculation and release gate."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from tfbi_hqml.mri_app import load_area_model, predict
from tfbi_hqml.research_io import digest, write_json
from tfbi_hqml import segmentation
from tfbi_hqml.segmentation import TumorSegmenter, area_percentage, brain_outline


def test_area_uses_brain_pixels_and_withholds_inconsistent_masks():
    brain = np.zeros((6, 6), dtype=bool)
    brain[1:5, 1:5] = True
    tumor = np.zeros_like(brain)
    tumor[2:4, 2:4] = True
    assert area_percentage(tumor, brain) == 25
    tumor[0, 0] = True
    assert area_percentage(tumor, brain) is None
    assert area_percentage(np.zeros_like(brain), brain) is None
    assert area_percentage(tumor, brain[:3]) is None


def test_brain_outline_candidate_rejects_uniform_background():
    assert not brain_outline(Image.new("L", (20, 20))).any()


@pytest.mark.parametrize("approved", [False, True])
def test_application_requires_brain_review_before_reporting_percentage(approved):
    def classifier(_):
        return torch.tensor([[10.0, 0.0, 0.0, 0.0]])

    def segmenter(_):
        logits = torch.full((1, 1, 112, 112), -20.0)
        logits[:, :, 45:65, 45:65] = 20.0
        return logits

    values = np.zeros((224, 224), dtype=np.uint8)
    values[40:184, 40:184] = 127
    content = io.BytesIO()
    Image.fromarray(values).save(content, format="PNG")
    raw = predict(classifier, content.getvalue())
    assert raw["abstained"] and raw["score_threshold"] is None and not raw["calibrated"]
    result = predict(classifier, content.getvalue(), segmenter, approved,
                     policy={"temperature": 2.0, "threshold": 0.8})
    assert not result["abstained"] and result["calibrated"]
    assert 0.8 < result["scores"]["glioma"] < raw["scores"]["glioma"]
    area = result["area"]
    assert area["overlay"] and area["has_brain"] is approved
    if approved:
        assert area["percentage"] == pytest.approx(100 * 40**2 / 144**2)
    else:
        assert "percentage" not in area and "reviewed" in area["reason"]


def test_area_approval_is_bound_to_the_report_and_checkpoint(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("synthetic test manifest")
    checkpoint = tmp_path / "tumor_segmenter.pt"
    torch.save({
        "schema_version": 1, "manifest_sha256": digest(manifest),
        "model_state_dict": TumorSegmenter().state_dict(),
    }, checkpoint)
    report = tmp_path / "brain_validation.json"
    evidence = {
        "manifest_sha256": digest(manifest), "checkpoint_sha256": digest(checkpoint),
        "method_sha256": digest(segmentation.__file__),
        "summary": {plane: {"estimates": 1} for plane in ("ax", "co", "sa")},
    }
    write_json(report, evidence)
    assert load_area_model(tmp_path, manifest)[1] is False
    write_json(tmp_path / "brain_approval.json", {
        "status": "APPROVED_FOR_RESEARCH_USE", "reviewer": "Synthetic reviewer",
        "qualification": "Unit test fixture", "report_sha256": digest(report),
    })
    assert load_area_model(tmp_path, manifest)[1] is True
    write_json(report, {**evidence, "summary": {"ax": {"estimates": 1}}})
    assert load_area_model(tmp_path, manifest)[1] is False
