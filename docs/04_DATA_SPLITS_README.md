# Supporting File 04 — BRISC Split Manifest

## Status

`04_data_splits.csv` and `data_splits.csv` are **header-only CSV templates**. The current [classification-only split](../data/splits/brisc_grouped_v1.csv) was finalized through a user-delegated automated approval for the conservative BRISC v6 cohort. The [approval record](../data/manifests/d02_approval.json) documents that no human review occurred and limits the scope. Use the finalized train and validation partitions for E01. Any mask-supervision expansion and locked-test evaluation require separate approval.

The enclosed `generate_04_data_splits.py` program converts an **approved** per-image ledger (`03_dataset_audit.csv`) into a split manifest ready to freeze. Use a new output filename for each revision because the generator can overwrite files. It **does not allocate cases automatically**, and it refuses to finalize an unapproved audit. The procedure below describes the usual human-review workflow.

## Required steps

1. Download the official BRISC images and follow the [audit instructions](../TFBI_HQML_Supporting_03/03_DATASET_AUDIT_README.md) to populate the image-level ledger.
2. Investigate unreadable images, image-mask identities, class conflicts, original-split duplicate candidates, and recoverable patient/source IDs.
3. Review confirmed duplicate groups. All connected image versions, and every image from the same **verified patient**, must be assigned to one split.
4. **Manually populate** `final_split` (`train`, `validation`, `test`), `audit_review_status=APPROVED`, `final_split_approved=true`, `reviewer`, and `review_date` for every accepted image. Exclude unresolved/quarantined images from the approved input **only after documenting them in a separate reviewed exclusions ledger**. Do not silently drop them.
5. Target roughly 4/6 train, 1/6 validation, 1/6 test (`config.yaml`: 0.666 / 0.167 / 0.167), keeping group integrity and all four classes in each partition. The final allocation is by *group*, not row-level random splitting.
6. Freeze the manifest:

```bash
python generate_04_data_splits.py \
  --audit data/manifests/03_dataset_audit.csv \
  --out data/splits/brisc_grouped_v1.csv \
  --split-version brisc_grouped_v1 --seed 20261105
```

`final_split` must be exactly `train`, `validation` or `test` (not `val`). Excluded or quarantined images are left out of the approved input and listed in the exclusions ledger; they never receive a `final_split` value. Without `--out`, the script writes `04_data_splits.csv` in the current directory.

7. The program writes `brisc_grouped_v1.csv`, `brisc_grouped_v1.csv.sha256` and `brisc_grouped_v1.summary.json`. Store all three in version control or immutable experiment artifacts. Record the checksum in every experiment run.
8. Do not tune models, loss weights, thresholds, or preprocessing from the held-out test set. Use validation only. Do not merge the BDNeuro-MRI external set into development.

## Failure conditions checked by the generator

- Unapproved review status, split status or missing reviewer/date.
- Missing class, path, image checksum, duplicate group, or dataset version.
- Unresolved conflicting class labels or corrupt-image flags.
- Any linked component (duplicate-group ID, recovered patient ID, file SHA-256 or decoded pixel SHA-256) crossing final partitions.
- Empty train/validation/test or a missing class in any partition.
- Duplicate relative paths or mixed dataset versions.

**Important limitation:** Perceptual similarity is a candidate-screening method, not definitive same-patient matching. The generator cannot identify undiscovered near-duplicates or patients whose IDs are absent. Those risks remain a required disclosure in the paper.

Use source-qualified patient IDs only for verified links. The generator unions every nonempty patient ID and duplicate-group ID with the exact checksum links. Its integrity checks do not verify the evidence behind those IDs, read the MRI files, or certify patient independence.

## Column definitions

| Field | Meaning |
|---|---|
| `sample_id` | Stable SHA-based ID from the relative path |
| `relative_path` | Original BRISC image relative path |
| `dataset`, `dataset_version` | Dataset identity and recorded release |
| `class_label` | glioma, meningioma, pituitary, no_tumor |
| `mri_plane` | axial/coronal/sagittal or unknown |
| `original_split` | BRISC's original partition |
| `final_split` | Approved partition: train, validation, test |
| `leakage_group_id` | Connected group formed by approved duplicate/patient/checksum links |
| `duplicate_group_id` | Reviewed duplicate cluster from the audit ledger |
| `source_patient_id`, `patient_identity_status` | Identifiers and confidence/provenance, when recoverable |
| `file_sha256`, `decoded_pixel_sha256` | Exact file and pixel checksums |
| `verified_mask_path`, `mask_supervision_eligible` | Only populated/true for verified same-scan image-mask links; never inferred from filename alone |
| `cross_task_mask_linkage_status` | Audit provenance status for mask association |
| `split_seed`, `split_version` | Documented split design parameters; not evidence of independently verified split quality |
| `audit_review_status`, `reviewer`, `review_date` | Human approval record |

## Mask supervision caution

BRISC's classification and segmentation tasks may contain distinct images. For an accepted tumor row, put the verified path relative to the extracted BRISC root in `mask_candidate_path`, set `cross_task_mask_linkage_status=VERIFIED_SAME_SCAN`, and record mask validity and linkage evidence. The generator accepts `VERIFIED_VALID` or `AUTO_SANITY_PASS` in `mask_file_sanity_status` and copies the path to `verified_mask_path`. Human review must verify the actual mask file and alignment. A similarly named image and mask are **not enough**. If no training image has a verified mask, classification-only M1/M2 can proceed once the other gates pass. The tracker blocks M3–M8, including the lesion-protected perturbation runs M5/M6. One alternative is a separately documented, provenance-grouped segmentation training pipeline; that would need its own audit and split policy.

## Acceptance gate before baseline training

- A real, approved `brisc_grouped_v1.csv` exists. Compare its hash to the sidecar before preflight. The tracker computes the manifest hash and can verify image file hashes, but it does not verify the sidecar or mask hashes.
- The audit's manual-review log and exclusions list are preserved.
- All groups, class counts, versions, and cross-partition checks pass.
- Any unverified patient-level independence is disclosed.
- If N1 mask loss is activated, verified tumor-mask coverage is nonzero and sufficient for the proposed training schedule.

**No measured BRISC sample counts, duplicate counts, or final split assignments are being asserted by this template.**
