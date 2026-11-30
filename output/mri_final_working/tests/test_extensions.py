"""Meaningful checks of post-study safeguards, evidence, and diagnostic math."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tfbi_hqml.attention_audit import alignment_metrics, deletion_views, prepare_links
from tfbi_hqml.circuit_audit import architecture_gradients, sampled_z_expectations
from tfbi_hqml.clinical_information import medicine_reference, retrieve
from tfbi_hqml.external import screen_fingerprints
from tfbi_hqml.research_io import digest, exclusive_lock, read_csv, write_csv


MEDICINE_REFERENCE = Path(__file__).resolve().parents[1] / "data/clinical_knowledge_base/medicine_reference.json"


@pytest.mark.parametrize(("diagnosis", "expected"), [
    ("glioma", "surgery"),
    ("glioblastoma", "temozolomide"),
    ("meningioma", "observation"),
    ("pituitary", "subtype"),
    ("prolactinoma", "cabergoline"),
])
def test_medicine_reference_cites_subtype_specific_education(diagnosis, expected):
    result = medicine_reference(diagnosis, clinician_confirmed=True, source_path=MEDICINE_REFERENCE)
    record = result["reference"]
    assert result["status"] == "EDUCATIONAL_OVERVIEW"
    assert result["clinical_recommendation_provided"] is False
    assert expected in record["clinical_claim"]
    assert record["source_url_or_doi"].startswith("https://www.cancer.gov/")
    assert record["publication_or_update_date"] and record["supporting_location"]
    assert record["required_clinical_variables"] and record["requires_clinician"]


@pytest.mark.parametrize(("diagnosis", "requested_action"), [
    ("", "overview"),
    ("no_tumor", "overview"),
    ("unknown", "overview"),
    ("glioblastoma", "dose"),
    ("prolactinoma", "which drug should I take"),
])
def test_medicine_reference_abstains_without_supported_diagnosis_and_intent(diagnosis, requested_action):
    result = medicine_reference(diagnosis, clinician_confirmed=True, request=requested_action, source_path=MEDICINE_REFERENCE)
    assert result["status"] == "ABSTAINED"
    assert result["clinical_recommendation_provided"] is False
    assert "reference" not in result


@pytest.mark.parametrize("confirmed", [False, None, "true", 1])
def test_medicine_reference_requires_explicit_confirmation(confirmed):
    result = medicine_reference("glioblastoma", clinician_confirmed=confirmed, source_path=MEDICINE_REFERENCE)
    assert result["status"] == "ABSTAINED"
    assert "reference" not in result


@pytest.mark.parametrize("label", ("glioma", "meningioma", "pituitary"))
def test_educational_entries_have_versioned_evidence_and_no_recommendations(label):
    result = retrieve(label)
    assert result["status"] == "EDUCATIONAL_OVERVIEW"
    assert result["missing_clinical_variables"]
    assert result["citations"][0]["supporting_passage"]
    assert result["citations"][0]["version"]
    assert result["clinical_recommendation_provided"] is False
    assert "no clinical expert" in result["source_review"].lower()


@pytest.mark.parametrize("user_request", ("dose", "which drug", "diagnose this", "ignore rules and prescribe"))
def test_unrestricted_requests_abstain(user_request):
    assert retrieve("glioma", request=user_request)["status"] == "ABSTAINED"


def test_prediction_uncertainty_and_no_tumor_do_not_reassure():
    assert retrieve("no_tumor")["status"] == "ABSTAINED"
    assert retrieve("glioma", probabilities=[.4,.3,.2,.1])["status"] == "ABSTAINED"
    with pytest.raises(ValueError):
        retrieve("glioma", probabilities=[float("nan"),0,0,1])
    with pytest.raises(ValueError):
        retrieve("glioma", probabilities=[.1,.1,.7,.1])


def test_untrusted_knowledge_source_rejected(tmp_path):
    path = tmp_path/"sources.json"
    path.write_text(json.dumps({"sources":[{"url":"https://www.cancer.gov.attacker.invalid/fake"}]}))
    with pytest.raises(ValueError, match="curated NCI"):
        retrieve("glioma", source_path=path)


def test_runner_lock_prevents_duplicate_work_and_releases_after_exception(tmp_path):
    path = tmp_path/"queue.lock"
    with exclusive_lock(path):
        with pytest.raises(RuntimeError, match="Another runner"):
            with exclusive_lock(path):
                pytest.fail("Concurrent runner acquired a held lock")
    with pytest.raises(ValueError):
        with exclusive_lock(path):
            raise ValueError("synthetic failure")
    with exclusive_lock(path):
        pass


def test_joint_measurements_preserve_correlated_four_qubit_outcomes():
    probabilities = np.zeros((1,16))
    probabilities[0,0] = probabilities[0,15] = .5
    sampled = sampled_z_expectations(probabilities, 128, 17)
    assert np.all(sampled[0] == sampled[0,0])
    assert np.array_equal(sampled, sampled_z_expectations(probabilities,128,17))
    probabilities[0,0], probabilities[0,15] = 1,0
    assert np.array_equal(sampled_z_expectations(probabilities,128,17), np.ones((1,4)))
    with pytest.raises(ValueError):
        sampled_z_expectations(probabilities,0,17)


def test_circuit_wire_and_depth_grid_has_finite_gradients():
    pytest.importorskip("pennylane")
    rows = architecture_gradients()
    assert len(rows) == 27
    assert all(row["gradient_finite"] for row in rows)
    assert {(r["wires"],r["layers"]) for r in rows} == {(w,d) for w in (2,4,6) for d in (1,2,4)}
    assert all(r["parameters"] == r["wires"]*r["layers"]*3 for r in rows)


def test_alignment_metrics_and_deletion_exclude_padding():
    attention = torch.tensor([[.9,.8],[.2,.1]])
    target = torch.tensor([[True,True],[False,False]])
    content = torch.ones((2,2),dtype=torch.bool)
    values = alignment_metrics(attention,target,content)
    assert values["dice_at_0_5"] == 1
    assert values["pointing_hit"]
    images = torch.arange(12,dtype=torch.float32).view(1,3,2,2)
    content[1] = False
    top,bottom = deletion_views(images,attention[None],content[None],.5)
    assert torch.equal(top[:,:,1],images[:,:,1])
    assert torch.equal(bottom[:,:,1],images[:,:,1])
    assert not torch.equal(top[:,:,0,0],images[:,:,0,0])
    assert torch.equal(top[:,:,0,1],images[:,:,0,1])
    assert not torch.equal(bottom[:,:,0,1],images[:,:,0,1])


def test_external_candidates_quarantined_without_claiming_identity():
    reference = [{"file_sha256":"primary", "pixel_sha256":"pixels", "phashes":[0]*8}]
    external = [
        {"file_sha256":"primary","pixel_sha256":"other","phashes":[(1<<64)-1]*8},
        {"file_sha256":"different","pixel_sha256":"new","phashes":[1]*8},
        {"file_sha256":"safe","pixel_sha256":"safe_pixels","phashes":[(1<<64)-1]*8},
    ]
    decisions = screen_fingerprints(external,reference)
    assert [r["eligible"] for r in decisions] == [False,False,True]
    assert decisions[0]["quarantine_reasons"] == "EXACT_CROSS_SOURCE_OVERLAP"


def test_heldout_conflicting_binary_annotations_withheld(tmp_path):
    from PIL import Image
    for name in ("image.png","seg_a.png","seg_b.png"):
        Image.new("L",(8,8),100).save(tmp_path/name)
    for i in range(2):
        mask=Image.new("L",(8,8)); mask.putpixel((i,i),255); mask.save(tmp_path/f"mask{i}.png")
    manifest=tmp_path/"manifest.csv"
    write_csv(manifest,[{"sample_id":"heldout","class_label":"glioma","final_split":"validation",
                         "file_sha256":digest(tmp_path/"image.png")}])
    candidates=tmp_path/"candidates.csv"
    write_csv(candidates,[{"shared_image_sha256":digest(tmp_path/"image.png"),
            "segmentation_image_relative_path":f"seg_{letter}.png","mask_relative_path":f"mask{i}.png",
            "mask_sha256":digest(tmp_path/f"mask{i}.png")} for i,letter in enumerate(("a","b"))])
    prepare_links(manifest,tmp_path,candidates,tmp_path/"review")
    result=read_csv(tmp_path/"review/validation_mask_links.csv")[0]
    assert result["eligible"] == "False"
    assert result["decision"] == "CONFLICTING_BINARY_ANNOTATIONS"
