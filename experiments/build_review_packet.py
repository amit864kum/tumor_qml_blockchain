"""Prepare traceable expert-review worksheets without supplying expert decisions."""

import json
from pathlib import Path

from tfbi_hqml.clinical_information import retrieve
from tfbi_hqml.research_io import digest, read_csv, write_csv, write_json


ROOT=Path(__file__).resolve().parents[1]


def main():
    output=ROOT/"data/clinical_review_packet"
    if output.exists():
        raise FileExistsError("Preserve existing reviewer worksheets; use a separately versioned packet")
    manifest=ROOT/"data/splits/brisc_grouped_v3_e02_masks.csv"
    if manifest.with_suffix(".csv.sha256").read_text().split()[0].lower()!=digest(manifest):
        raise ValueError("Study manifest changed")
    data_root=ROOT/"data/raw/brisc2025/brisc2025"
    records=read_csv(manifest)
    lookup={row["sample_id"]:row for row in records}
    cases=[]
    for row in records:
        if row["final_split"]=="train" and row["mask_supervision_eligible"].lower()=="true":
            cases.append((row,row["verified_mask_path"],"TRAINING_TECHNICAL_LINK"))
    for link in read_csv(ROOT/"data/extensions/attention/validation_mask_links.csv"):
        if link["eligible"].lower()=="true":
            if digest(data_root/link["mask_path"])!=link["mask_sha256"]:
                raise ValueError("Held-out mask changed")
            cases.append((lookup[link["sample_id"]],link["mask_path"],"VALIDATION_TECHNICAL_LINK"))
    rows=[]
    for row,mask,scope in cases:
        image=data_root/row["relative_path"]
        if digest(image)!=row["file_sha256"]:
            raise ValueError("Image changed")
        rows.append({"sample_id":row["sample_id"],"partition":row["final_split"],
            "publisher_class":row["class_label"],"image_relative_to_data_root":row["relative_path"],
            "mask_relative_to_data_root":mask,"image_sha256":row["file_sha256"],
            "mask_sha256":digest(data_root/mask),"technical_link_scope":scope,
            "expert_alignment_assessment":"","expert_contour_assessment":"",
            "publisher_label_assessment":"","expert_decision":"","reviewer_name":"",
            "reviewer_qualification":"","reviewed_date":"","review_notes":""})
    if len({r["sample_id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate review case")
    output.mkdir(parents=True)
    write_csv(output/"mask_review.csv",rows)
    education=[]
    for label in ("glioma","meningioma","pituitary","no_tumor"):
        result=retrieve(label,source_path=ROOT/"data/clinical_knowledge_base/sources.json")
        education.append({"class_label":label,"current_output_json":json.dumps(result),
            "expert_source_accuracy":"","expert_scope_suitability":"","expert_abstention_assessment":"",
            "expert_decision":"","reviewer_name":"","reviewer_qualification":"","reviewed_date":"","review_notes":""})
    write_csv(output/"educational_information_review.csv",education)
    write_json(output/"packet_manifest.json",{
        "status":"AWAITING_QUALIFIED_EXPERT_REVIEW","expert_review_performed":False,
        "data_root":str(data_root),"study_manifest_sha256":digest(manifest),
        "training_mask_cases":sum(r["partition"]=="train" for r in rows),
        "validation_mask_cases":sum(r["partition"]=="validation" for r in rows),
        "mask_review_csv_sha256_before_review":digest(output/"mask_review.csv"),
        "educational_review_csv_sha256_before_review":digest(output/"educational_information_review.csv"),
        "knowledge_base_sha256":digest(ROOT/"data/clinical_knowledge_base/sources.json"),
        "patient_independence_verified":False,
        "restriction":"Expert review results are not automatically imported into training, manifests, or publication declarations."})
    (output/"README.md").write_text("""# Qualified expert review packet

This packet contains blank expert-decision fields. It is not clinical approval.

Use the data root in `packet_manifest.json` to open each image and mask. A qualified reviewer should assess alignment and contour quality as acceptable, unacceptable, or uncertain, state qualifications, date the review, and explain disagreements. Assess only what the image and available context support; publisher categories do not supply pathology or patient diagnoses. Retain uncertain cases for adjudication.

Review each educational output against its cited source, missing clinical variables, uncertainty behavior, and refusal to provide patient-specific treatment. Record requested revisions rather than changing source records silently.

Keep original files and create a dated reviewed copy. Do not edit the frozen training manifest or retroactively claim expert review occurred before training. Review findings may require a new documented amendment or limitation. No expert signature or patient identity is inferred from this packet.
""",encoding="utf-8")
    print(json.dumps({"mask_cases":len(rows),"educational_cases":len(education),"status":"AWAITING_QUALIFIED_EXPERT_REVIEW"}))


if __name__=="__main__":
    main()
