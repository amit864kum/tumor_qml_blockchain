# 03 — Dataset, Preprocessing, and Leakage-Audit Documentation

**Project:** TFBI-HQML — Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Four-Class Brain MRI Classification and Evidence-Grounded Clinical Information  
**Document:** 03 of 06  
**Version:** 1.1 (preregistered working protocol; reconciled with `master.md`, `config.yaml` and the audit/split tooling on 2026-11-05)  
**Prepared:** 5 November 2026  
**Status:** **Protocol specified; BRISC images have NOT been audited in this project.** All audit counts and final partitions are pending execution.  
**Primary dataset:** BRISC 2025 — official Kaggle release [1], dataset paper [2]  
**Candidate independent-source evaluation:** BDNeuro-MRI v9 [4], **conditional on verification**  
**Related documents:** `01_Research_Proposal_and_Problem_Statement.md`, `02_Literature_Review_and_Research_Gap_Analysis.md`, `04_Mathematical_Methodology_and_System_Architecture.md`, `master.md` (precedence rules), `config.yaml` (protocol values)  
**Related tooling:** `TFBI_HQML_Supporting_03/` (`brisc_audit_starter/audit_brisc.py`, `generate_03_dataset_audit.py`, `03_dataset_audit.csv`); `generate_04_data_splits.py` and `04_data_splits.csv` (`04_DATA_SPLITS_README.md`)  
**Intended use:** Reproducible dataset operations, methods section, audit trail, experimental handoff, and evidence for a future IEEE conference submission.

> **Research integrity statement.** This is a detailed *pre-implementation specification*. The published BRISC dataset counts below are third-party **reported facts**, not counts independently reproduced by this project. No duplicate-detection rate, patient-grouping rate, segmentation coverage of classification images, train/validation/test class distribution, or external-test performance is claimed until the source files have actually been processed and results recorded. The word “leakage-free” must never be used to describe a split merely because its exact hashes do not overlap.

---

## Executive summary and decision record

TFBI-HQML will study **2D, four-class, contrast-enhanced T1-weighted brain MRI image classification** for `glioma`, `meningioma`, `pituitary`, and `no_tumor`. The published BRISC release contains **6,000 classification images** and a **separately organized segmentation task with 4,793 MRI image–mask pairs** [1–3]. Our proposed N1 method uses tumor-mask supervision and lesion-preserving background perturbations; therefore, verified *image-to-mask linkage* and *group-disjoint train/evaluation partitions* are essential.

The primary protocol is:

1. Download and preserve the official dataset release *unchanged*; record release metadata and archive checksums.
2. Inventory **both** the classification and segmentation tasks (do not treat them as one automatically linked sample table).
3. Validate all images, mask pairs, metadata, class labels, dimensions, and file checksums.
4. Search for exact, transformed, and near duplicates **within and across tasks and original partitions**, plus possible original-source/patient correspondence.
5. Resolve or quarantine uncertain duplicate groups and conflicting labels. Group all verified related images before any new split.
6. Produce a **duplicate-group-aware** internal train/development-validation/internal-test split, aiming approximately at **4:1:1** by *number of classification images* while never breaking a verified group.
7. Use masks only when their link to the correct image is established. **Never require a human-provided mask at inference.**
8. Apply deterministic preprocessing to development-validation and test data; stochastic, label-preserving augmentation only to training data. Save the full transform configuration.
9. Freeze a final internal test partition before model development. Do not tune models on it.
10. Audit BDNeuro-MRI v9 for cross-source contamination and label compatibility before treating it as external testing.

**Completion gate:** Section 17.1 lists the audit artifacts and Section 26 the sign-off checks required before the first reportable training experiment.

---

## 1. Scientific scope and exclusions

### 1.1 Primary task

An example is one **2D MRI image**, not a complete examination or patient. The learned output is one dataset label from the following frozen mapping:

| Integer ID | Code | Display label | Scope warning |
|---:|---|---|---|
| 0 | `glioma` | Glioma | Not equivalent to tumor grade, histopathological diagnosis, or molecular subtype. |
| 1 | `meningioma` | Meningioma | Not sufficient to determine observation/surgery/radiotherapy. |
| 2 | `pituitary` | Pituitary tumor | Does not identify functional status or specific pituitary pathology. |
| 3 | `no_tumor` | Non-tumorous | Does **not** mean normal or free from all brain abnormalities. |

The BRISC authors report that the non-tumorous category may include healthy images **and some non-neoplastic space-occupying lesions** [2]. Keep this dataset-label meaning in the paper and UI. The same four labels across datasets do not imply equivalent clinical reference standards.

### 1.2 Out of scope for Dataset 03

- Automatic medication prescription or personalized treatment selection.
- Patient-level clinical diagnosis, outcome prediction, tumor grading, and survival prediction.
- 3D MRI registration or whole-volume segmentation: BRISC images are **2D slices**, not aligned 3D volumes [2].
- Claims of scanner-, patient-, or hospital-generalization without suitable independent testing.
- Claims of quantum superiority: the dataset preparation protocol is agnostic to the classifier head.

### 1.3 Relation to N1

Classification images supply class labels. Segmentation images with valid tumor masks supply **auxiliary attention supervision**. A paired example is represented as `(image, class_label, mask_if_verified, mask_available, group_id, source_id, plane)`. The mask must never be read by the model at test time; it is a training reference only.

---

## 2. Source-of-truth dataset register

### 2.1 BRISC — primary source

| Property | Publisher-reported information | Verification action |
|---|---|---|
| Name | BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification | Record exact dataset release name. |
| Paper | Fateh et al., *Scientific Data* 13, 361 (2026); DOI `10.1038/s41597-026-06753-y` [2] | Retain paper DOI and archive access date. |
| Official release | Kaggle: `briscdataset/brisc2025` [1] | Record Kaggle version/date, download method, and digest of archive. |
| Supplemental release | BRISC Mendeley Data repository [3] | Only use if same edition/file identities are verified. |
| Image modality | 2D, contrast-enhanced T1-weighted brain MRI | Confirm manifest sequence fields where available. |
| Classification task | 6,000 JPG images; 5,000 original train / 1,000 original test | Count files and manifest rows. |
| Segmentation task | 4,793 MRI images paired with PNG masks | Count pairable image/mask basenames and validate links. |
| Planes | Axial, coronal, sagittal | Check `plane_code` and class × plane counts. |
| Provenance | Curated from Nickparvar aggregation of Cheng/figshare, SARTAJ, and Br35H [2] | Store recoverable source links; audit same-source overlap. |
| Patient identity | Incomplete in original source materials [2] | Attempt evidence-based recovery; report residual uncertainty. |
| Intended use | Research and benchmarking, not clinical diagnosis [2] | Keep the same limitation in conclusions. |

**Reported BRISC class totals** (verify against the downloaded version):

| Classification label | Reported count |
|---|---:|
| Glioma | 1,401 |
| Meningioma | 1,635 |
| Pituitary | 1,757 |
| Non-tumorous | 1,207 |
| **Total** | **6,000** |

Do not use these counts to fabricate final training/test class counts. The number of **verified unique patients** is unknown, and the number of **independently verified classification↔segmentation correspondences** is also not established here.

### 2.2 BDNeuro-MRI — conditional external-test source

The **Mendeley Data version 9** page, published **12 October 2026**, reports 5,941 contrast-enhanced T1-weighted MRI images sourced from hospitals in Bangladesh, organized into four categories [4]. The page reports prior exact/near-duplicate removal and no image overlap between its supplied splits. These are *author-reported release checks*, not independent patient-level verification by our team. It also states that anonymized filenames do not retain patient identifiers.

| BDNeuro category | Author-reported images |
|---|---:|
| Glioma | 2,191 |
| Meningioma | 1,478 |
| Pituitary | 1,485 |
| No tumor | 787 |
| **Total** | **5,941** |

**External-source gate:** Use this collection as an external test only if independent provenance, image overlap, label equivalence, file integrity, and modality assumptions pass audit. Its supplied train/val/test directory names are not licenses to train on some parts: for a final external test, **freeze the entire eligible external collection** before model tuning. If source independence cannot be supported, call the result *secondary-dataset testing* rather than independent clinical validation.

### 2.3 Original Kaggle/Nickparvar collection — contamination reference, not external test

The underlying Kaggle composite dataset [7] should be considered a **source/provenance reference** because BRISC was curated from it [2]. A 2026 publication auditing a related 7,200-image release reported substantial original train/test duplicate and same-patient overlap (1,269 of 1,600 test images in duplicate groups with training, under its revised detector) [5]. This exact statistic applies to **that audited Nickparvar version**, **not automatically to BRISC**. It is a reason to audit BRISC independently, not a BRISC audit result.

---

## 3. BRISC release structure and metadata expectations

The publisher and official release documentation describe this **logical** layout (the mounted directory may contain an additional `brisc2025/` wrapper):

```text
brisc2025/
├── classification_task/
│   ├── train/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── pituitary/
│   │   └── no_tumor/
│   └── test/
│       ├── glioma/
│       ├── meningioma/
│       ├── pituitary/
│       └── no_tumor/
├── segmentation_task/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   └── test/
│       ├── images/
│       └── masks/
├── manifest.csv
├── manifest.json
├── manifest.csv.sha256
├── manifest.json.sha256
└── README.md
```

The official paper describes a naming convention like:

```text
brisc2025_<original_split>_<index>_<tumor_code>_<plane_code>_<sequence>.<ext>
# Example: brisc2025_test_00010_gl_ax_t1.jpg
```

The *segmentation image and its mask* share a basename (`.jpg` image; `.png` mask), which can help validate pairing **within the segmentation task**. It **does not by itself prove** a segmentation image equals a classification image. The published manifest fields include `relative_path`, `filename`, `task`, `split`, `index`, `tumor_code`, `tumor_label`, `plane_code`, `plane_label`, `sequence`, `width`, `height`, `file_size_bytes`, and `sha256`; mask rows also have `is_mask` and `linked_image` [2].

**Do not assume these field spellings are consistent across every download version.** Inspect actual columns first, then document any renaming. Never infer patient identity from an image index.

---

## 4. Raw-data acquisition and preservation

### 4.1 Download procedure (Google Colab / Kaggle)

1. Read the official dataset license and terms of use; record author(s), publication and dataset URLs.
2. Download from the official source, ideally with Kaggle's supported CLI or `kagglehub` package. The exact command/API can change; record the working command and its version.
3. Store the extracted release under a **read-only** raw directory. Do not overwrite, normalize, crop or resize original images in place.
4. Save the archive's hash, exact dataset edition, archive or extracted file count, local root path, download timestamp (UTC), and script/commit version.
5. Retain manifest and checksum files and confirm that they match the downloaded edition.
6. Record dataset use rights and attribution conditions; do not assume the article's Creative Commons license automatically covers every third-party image.

Recommended storage (the data part of the canonical tree in `master.md` §10.2 and `config.yaml` `paths`):

```text
TFBI-HQML/
├── config.yaml                        # protocol values, including preprocessing
├── data/
│   ├── raw/
│   │   ├── brisc2025/                 # immutable source release
│   │   └── bdneuro_mri_v9/            # separate immutable source
│   ├── audit_output/                  # audit_brisc.py screening outputs
│   ├── manifests/                     # reviewed 03_dataset_audit.csv ledger
│   └── splits/                        # brisc_grouped_v1.csv (+ .sha256, .summary.json)
└── results/                           # audit figures/tables for the paper
```

### 4.2 Reproducibility information to archive

```yaml
primary_dataset_name: BRISC
primary_dataset_source: https://www.kaggle.com/datasets/briscdataset/brisc2025
primary_dataset_paper: https://doi.org/10.1038/s41597-026-06753-y
release_version: PENDING_DOWNLOAD
archive_sha256: PENDING
manifest_sha256: PENDING
inventory_sha256: PENDING
splits_sha256: PENDING
audit_code_commit: PENDING
inspection_date_utc: PENDING
split_seed: 20261105
patient_disjointness: UNVERIFIED
external_source_independence: UNVERIFIED
```

Each `PENDING` must be replaced after execution. Never copy the template into a manuscript as though those checks were completed.

---

## 5. Inventory design: every original file accounted for

### 5.1 Unit of analysis

A **file** is not necessarily a unique **image**, and a unique image is not necessarily an independent **patient**. The ledger and manifest therefore store four separate identifiers (actual column names):

- `relative_path` in the ledger and `sample_id` in the split manifest — stable ID derived from the relative path within the recorded `dataset_version`.
- `decoded_pixel_sha256` — content identity independent of file encoding.
- `duplicate_group_id` (ledger) and `leakage_group_id` (manifest) — connected group of confirmed duplicate/transformed-image relationships, checksum links and verified subject links.
- `source_patient_id` with `patient_identity_status` — optional, namespaced original-source identifier; blank when unavailable.

### 5.2 Required inventory schema

The per-image ledger is `03_dataset_audit.csv` (34 columns), produced by `generate_03_dataset_audit.py` from the `audit_brisc.py` outputs and then completed by human review. The table groups the columns by purpose. The [CSV template](../TFBI_HQML_Supporting_03/03_dataset_audit.csv) defines their order.

| Column group | Columns | Meaning |
|---|---|---|
| Provenance | `relative_path`, `dataset`, `dataset_version`, `original_split`, `class_label`, `mri_plane` | Path relative to the immutable root; recorded release; publisher's `train`/`test`; frozen four-label vocabulary (IDs 0–3 per Section 1); axial/coronal/sagittal/unknown. |
| Integrity | `image_width`, `image_height`, `file_sha256`, `decoded_pixel_sha256`, `image_integrity_status`, `original_filename_integrity_flags` | Decoded size, raw-file and canonical-pixel hashes, readability (`AUTO_READABLE`, `AUTO_FLAGGED`, or reviewer-set `VERIFIED_READABLE`). |
| Mask checks | `mask_candidate_path`, `mask_file_sanity_status`, `cross_task_mask_linkage_status`, `mask_issue_flags`, `mask_foreground_fraction` | Candidate mask path only; linkage starts as `UNVERIFIED_SAME_SCAN` and may become `VERIFIED_SAME_SCAN` only after review. |
| Duplicate grouping | `duplicate_group_id`, `duplicate_group_size`, `duplicate_group_crosses_original_splits`, `duplicate_candidate_pairs`, `duplicate_candidates_needing_review`, `cross_original_split_candidate_pairs`, `conflicting_class_labels_in_group` | Provisional automated groups and the candidate pairs a reviewer must resolve. |
| Patient provenance | `source_patient_id`, `patient_identity_status` | Source-qualified identifier only from documentary evidence; blank otherwise. |
| Review and split | `provisional_split`, `final_split`, `final_split_approved`, `audit_review_status`, `required_manual_actions`, `reviewer`, `review_date`, `review_notes` | `provisional_split` is an algorithmic suggestion; `final_split` (`train`/`validation`/`test`) and `final_split_approved=true` are set by a human; `audit_review_status=APPROVED` for accepted rows. |

Information the ledger does not hold as columns (task, image sequence, source collection such as Cheng/SARTAJ/Br35H, exclusion reason) is recorded in `review_notes` and in the separate exclusions ledger.

### 5.3 Integrity checks

For every original file: test existence, readable format, nonzero bytes, checksum, decoded dimension and channels, valid finite pixel values, and label/metadata consistency. Compare class and plane labels from folder, filename, and manifest. **Disagreements require review; do not silently trust one field.** Preserve the original image and record any corrective decision in a separate ledger.

### 5.4 Counts to produce (currently unknown)

- Unique source files by task, original split, class, plane, and dimensions.
- Missing, unreadable, invalid, or incorrectly referenced files.
- Counts of fully matched segmentation image–mask pairs.
- Class × plane distribution and mask coverage by class/plane.
- Exact/near/transformed candidate pairs and resolved clusters.
- Conflicting labels or source metadata.
- Class counts after exclusions and after final grouped splitting.

---

## 6. Segmentation masks: pairing, quality, and cross-task linkage

### 6.1 Pair a segmentation image with its own mask

1. Read the official `linked_image` manifest field when present.
2. Validate that a linked image exists in the **segmentation image directory**.
3. Check the `.jpg`/`.png` basename convention only as corroboration.
4. Decode both files and verify dimensions/alignment in original coordinates.
5. Inspect unique mask pixel values; convert a verified tumor mask to binary `{0,1}` without inventing foreground.
6. Measure mask foreground fraction and bounding box; flag empty masks, near-full-frame masks, implausible islands and out-of-field markings.
7. Inspect image–mask overlays stratified across tumor classes and imaging planes.
8. Save `segmentation_pair_status` and do not use invalid pairs for mask loss.

**Important:** The segmentation task may contain different images from the classification task or different file copies/derivatives. A segmentation image's direct paired mask is one thing; a classification image's right to use that mask is a **separate linkage question**.

### 6.2 Verify cross-task image-to-mask relationship

Conduct these checks in order:

1. An official manifest/metadata association that specifically links a segmentation image to a classification image (if supplied).
2. Identical decoded pixel hash and identical dimensions.
3. Verified transformed equivalence where geometric transformation can be precisely recovered and the mask can be transformed identically.
4. Source-patient and slice correspondence, where original provenance can be recovered.
5. Visual overlay inspection of every proposed non-exact link accepted for supervision.

**Never accept a cross-task link based only on a convenient similar filename or class name.** A near-duplicate may be a different slice from the same study; its tumor mask cannot simply be copied to the other slice.

Record a verified tumor mask in `mask_candidate_path` relative to the extracted BRISC root. Use `VERIFIED_SAME_SCAN` only after checking the scan and alignment. Record the mask sanity status and the supporting evidence before approving the row. The [split guide](04_DATA_SPLITS_README.md#mask-supervision-caution) describes how the generator carries the accepted path into the manifest.

### 6.3 If segmentation images are not a verified subset of the 6,000 classification images

Use a *partial-label multi-task training design* rather than fabricating links:

- Classification loss on audited classification-training samples.
- Mask-supervision loss on **segmentation-training images with verified internal image–mask pairs and trustworthy tumor labels**.
- Audit the union of both task image collections **before splitting** so a segmentation-training sample cannot duplicate an internal classification test example.
- Assign segmentation images to the same final group as any corresponding classification sample or recovered source patient.
- Report explicitly how many classification images have paired masks and how many auxiliary segmentation-only examples are used.
- Evaluate primary **classification** performance on a frozen classification-only test set; hold out a separate group-disjoint mask subset for auxiliary mask/explanation evaluation where feasible.

If cross-task overlap is substantial, supervised images should not be counted twice as independent observations. Batch sampling and loss normalization must not unintentionally over-weight repeat copies of the same underlying scan.

### 6.4 No-tumor rule

Do **not** manufacture a ground-truth empty tumor mask simply because a file has `no_tumor` label; this class may contain non-neoplastic lesions [2]. No-tumor examples contribute to classification loss. Optional attention sparsity on these images is a **separately evaluated hypothesis** and is disabled by default in the primary protocol unless justified.

---

## 7. Leakage threats and why each matters

| Threat | Typical failure | Preventive measure |
|---|---|---|
| Exact-file duplicate | Same bytes in training and testing | SHA-256 file hash audit. |
| Resaved image | Same pixels, different compression/file extension | Decoded-pixel hash plus near-duplicate screening. |
| Rotated/flipped copy | Same underlying image transformed | Rotation/reflection-aware similarity, manual resolution. |
| Resized/cropped copy | Similar image with different borders/size | Multi-scale perceptual candidate search and region-aware review. |
| Multiple slices from same patient | Train/test are image-disjoint but patient-correlated | Verified patient/source grouping where possible. |
| Cross-task duplication | Segmentation-training image equals classification-test image | Joint task inventory and duplicate graph. |
| External-source contamination | External data reused from BRISC's original sources | Cross-dataset hash, visual, and provenance audit. |
| Preprocessing leakage | Validation/test information informs transform fitting | Fit learned steps using training data only. |
| Augmentation leakage | Augmented copy placed in other partition | Split originals/groups **before** augmentation. |
| Test selection leakage | Many experiments tuned to same test set | Freeze test until final comparison; log every access. |
| Label/plane shortcut | Model learns overlays, borders, acquisition cues | Audit class × plane × source, nuisance robustness testing. |

A dataset can pass exact-hash checks and still contain same-patient overlap. This is why we will **not equate duplicate-group-disjoint with patient-disjoint** unless verified patient identity is available.

---

## 8. Duplicate-detection algorithm (multi-stage)

### 8.1 Level 1 — exact bytes and decoded pixels

For each file compute:

\[
h_{file}(x)=\operatorname{SHA256}(\text{raw bytes}(x)),\quad
h_{pixel}(x)=\operatorname{SHA256}(\text{size}\Vert\text{canonical decoded pixels}(x)).
\]

Canonical decoding must preserve original aspect ratio and not reuse model-training normalization. Exact matches are grouped, subject to class-label review.

### 8.2 Level 2 — perceptual candidates

Compute a 64-bit pHash on a standardized grayscale representation and find candidate pairs with Hamming distance

\[
d_H(h_i,h_j)=\sum_{k=1}^{64}\mathbf 1[h_{ik}\ne h_{jk}].
\]

**Initial screening cutoff:** `d_H ≤ 6` for a candidate (`config.yaml`), **not** an automatic determination of duplication. `audit_brisc.py` defaults to a radius of 8, so run it with `--phash-radius 6`. Candidate search should consider the entire dataset and cross-task/cross-dataset pairs, not only pairs within the same class. Thresholds are implementation starting values and may be adjusted based on a labeled review sample; record every change.

### 8.3 Level 3 — transformation-aware comparison

Evaluate pHash or suitable matching descriptors under the eight dihedral transforms: rotations by 0°, 90°, 180°, 270°, plus horizontal reflection of each rotation. `config.yaml` lists the four rotations plus `consider_horizontal_reflection: true`, which means these same 8 orientations; `audit_brisc.py` searches all 8. Search for resized/recompressed and cropped variants where possible. Use additional image-registration/similarity evidence rather than assuming high global similarity proves duplication: the script confirms a pHash candidate when normalized cross-correlation ≥ 0.97 and SSIM ≥ 0.94, and flags pairs with NCC ≥ 0.90 for manual review (`--ncc-threshold`, `--ssim-threshold`, `--review-ncc`).

### 8.4 Level 4 — manual review

Create a montage for candidate pairs: left image, right image, registered overlay, difference image, provenance metadata, label, plane, and original split. The reviewer records:

- `duplicate_confirmed` — identical source image or reliable transformed copy.
- `same_patient_confirmed` — distinct slice but documentary source patient match.
- `different_image` — similarity caused by anatomy, acquisition conventions, or neighboring but independent subjects.
- `uncertain` — unresolved; **quarantine** if placement across partitions would risk leakage.

False positive near-duplicate merges can destroy sample independence and class balance. Thus *candidate* links do not automatically create final groups; confirmed links do. Ambiguous cross-partition links should be quarantined until resolved.

### 8.5 Label conflicts and review priority

Any confirmed duplicate group containing different class labels is a priority issue. Do not choose a label by majority vote. Inspect source evidence, class definitions and possible non-tumorous abnormalities. Resolve with documented expertise or remove the unresolved group from research analysis. Record provenance of every correction.

### 8.6 Graph grouping

Create an undirected graph: nodes are image records (classification and segmentation images); edges represent **confirmed duplicate/transformation identity** or **verified shared patient identity**. The connected components are the `leakage_group_id` units for splitting. A component may contain multiple files and tasks. Masks inherit their paired image's group; they are not independent graph samples.

Formally, if `G=(V,E)` and `C(v)` is the connected component containing image `v`, then for all pairs `(i,j)` with `C(i)=C(j)`, require `split(i)=split(j)`.

### 8.7 Residual-risk disclosure

The source may lack full patient IDs [2]. Therefore the study can demonstrate **zero confirmed duplicate-group overlap** between partitions but **cannot certify patient-level independence** for unmapped images. Write this limitation prominently in the IEEE paper and reporting checklist.

---

## 9. Cross-task and external-dataset audit

### 9.1 BRISC classification ↔ BRISC segmentation

Compare across every combination of classification `train/test` and segmentation `train/test`. An image in segmentation `train` that corresponds to a classification `test` group is leakage if its mask or label is used to train an N1 module. Resplit or exclude it before any training.

### 9.2 BRISC ↔ BDNeuro-MRI v9

Normalize only for **candidate matching** and compare original source images across collections. Check exact-hash matches, decoded-pixel matches, transformed and near duplicates, filename/patient/source provenance if available, and compatible label definitions. Summarize matches and quarantines. Do not report external results as *independent external testing* when the source's institutional independence is unverified.

### 9.3 Background and annotation artifacts

Record overlaid text, visible arrows, black margins, scanner-specific borders, compression artifacts, non-anatomical watermarks, image orientation and acquisition plane. Compare rates across classes and splits. A model may learn these cues rather than tumors; N1's background invariance is intended to investigate—not assume away—some of this risk.

---

## 10. Final split construction protocol

### 10.1 Primary evaluation design

We will construct **group-disjoint** partitions from the usable, jointly audited BRISC image collections. For *classification evaluation* target approximately:

- **Development training:** 4/6 ≈ **66.7%** of classification examples.
- **Development validation/tuning:** 1/6 ≈ **16.7%**.
- **Locked internal test:** 1/6 ≈ **16.7%**.

The nominal six-fold target is a **proportion**, not permission to assign individual images independently. Final counts will differ due to group sizes and exclusions. If verified patient IDs are available for a subset, all their images must remain within one partition. Stratify by class and, secondarily where feasible, imaging plane and original source, while preserving group integrity.

**Split seed:** `20261105` for initial construction. Archive the exact resulting CSV and its SHA-256; never rely on rerunning a random generator to recover the paper's partition.

### 10.2 Algorithm

1. Filter unreadable, invalid, excluded, or unresolved-conflict records.
2. Build final groups from confirmed duplicate and patient edges across **both BRISC tasks**.
3. Compute class/plane/source composition for each group; identify class-conflicting groups.
4. Allocate groups using a group-aware stratification algorithm, approximating the 4:1:1 classification-image target.
5. Inspect resulting class × plane × source counts and mask availability per split.
6. Reject any proposed allocation with a group spanning multiple partitions.
7. Where necessary, reassign whole groups to repair major class imbalance; document allocation method, not per-image cherry-picking.
8. Freeze the test assignment and write a signed/reviewed split manifest.
9. Apply the same group assignment to segmentation images and masks. Unmatched auxiliary mask examples may be used for **training** only after group-disjointness from all locked evaluation images is established.
10. Produce independent summary files, including any unresolved possible-patient-overlap warning.

### 10.3 Keep publisher's original split for reproducibility comparisons

Store `original_split` and `final_split` as different fields. Optionally report a *separate*, explicitly labeled publisher-split reproduction, without using it to tune the proposed final models. Do not compare publisher-split accuracy directly to audited-split accuracy as though their data distributions are the same. The official BRISC split may be useful for historical comparison, but it is not proof of patient independence.

### 10.4 Test-set access rule

Developers may read test file paths for hashing and integrity checks but **must not run repeated performance experiments on the locked test set to select an architecture, threshold, preprocessing variant or loss weight**. All such decisions must be made with training/development-validation data. Log final test invocation, code revision and model checkpoint IDs.

### 10.5 Nested or grouped cross-validation

If compute permits, conduct group-aware development cross-validation **only on development data**, not by moving the locked test into tuning. If a one-time grouped train/validation split is used due to resources, state its limits. The paper's primary uncertainty interval should respect verified groups when those exist.

---

## 11. Split manifest specification

`generate_04_data_splits.py` writes `data/splits/brisc_grouped_v1.csv` from the approved ledger, with these 22 columns (the header of the `04_data_splits.csv` template):

```csv
sample_id,relative_path,dataset,dataset_version,class_label,mri_plane,original_split,final_split,leakage_group_id,duplicate_group_id,source_patient_id,patient_identity_status,file_sha256,decoded_pixel_sha256,verified_mask_path,mask_supervision_eligible,cross_task_mask_linkage_status,split_seed,split_version,audit_review_status,reviewer,review_date
# real rows inserted only after audit
```

Rules:

- Valid `final_split` values are exactly `train`, `validation`, `test`. Excluded or quarantined images are left out of the manifest and listed in the reviewed exclusions ledger.
- `verified_mask_path` is filled, and `mask_supervision_eligible` true, only for `VERIFIED_SAME_SCAN` links; never a fabricated or filename-inferred path.
- A duplicated image appearing in multiple task directories may be represented by multiple `sample_id`s but **one** `leakage_group_id`.
- The generator writes `brisc_grouped_v1.csv.sha256` and `brisc_grouped_v1.summary.json`; store both with the approval date, reviewer, and any later amendment.
- Any new file added later triggers a **new dataset/split version** and contamination re-audit.

### 11.1 Split acceptance tests

```text
A. No confirmed duplicate-group or leakage-group ID in more than one train/validation/test split.
B. No verified patient ID in more than one split.
C. No segmentation image or paired mask from a locked evaluation group used for training.
D. No quarantined image appears in any reportable model-training split.
E. No label conflicts left unresolved in accepted examples.
F. All model variants use exactly the same accepted classification splits.
G. Class and plane distributions are disclosed, including small or absent cells.
H. Test split and its checksum are frozen before model selection.
```

A/B are necessary but **not a universal proof** of patient independence when identities are missing.

---

## 12. Deterministic preprocessing

### 12.1 Image decoding and model input

1. Decode the original JPEG without overwriting it.
2. Confirm grayscale intensity interpretation; convert to a single-channel intensity image in `[0,1]` using a deterministic, documented method.
3. **Aspect-ratio-preserving resize** (bilinear interpolation) to fit inside `224 × 224`.
4. Pad to `224 × 224` using a fixed documented padding rule (starting choice: zero-intensity in `[0,1]` before ImageNet normalization). Record padding offsets for mask alignment.
5. Replicate the single channel to RGB-equivalent three channels for ImageNet-pretrained EfficientNet-B0, ResNet-50, and MobileNetV2.
6. Normalize each replicated channel using the standard ImageNet means `(0.485, 0.456, 0.406)` and standard deviations `(0.229, 0.224, 0.225)`.
7. Convert to PyTorch tensor of shape `[3,224,224]`, `float32`.

**Why not stretch?** Unequal scaling changes anatomy. **Why not per-image histogram equalization by default?** It could remove or introduce source-related information and needs validation. **Why not normalize using the full dataset?** Any estimated parameters must be computed only from training data. If using fixed ImageNet constants, state that explicitly.

### 12.2 Mask transformations

For a verified training mask, apply **the same geometric transformation parameters** and resize/padding offsets as its image, using **nearest-neighbor interpolation**. Convert to a binary `[1,224,224]` tensor (threshold 0.5 on the mask scaled to `[0,1]`). When the mask is later downsampled (nearest neighbour) to the attention-map grid, a small lesion may vanish; such masks are skipped for the mask loss, logged and counted, never supervised as empty targets. Never apply image-intensity transforms to masks. If you evaluate overlays on transformed images, verify the mask follows the tumor.

If an image is not verified as mask-linked, set `mask_available=False` and skip mask-dependent loss. Do not replace missing with a fictional all-zero mask. Pixel values such as 255 or palette entries must be interpreted after inspecting the actual mask distribution.

### 12.3 Batch record contract

```python
sample = {
    "image": image_tensor,           # float32 [3,224,224]
    "label": class_id,                # int 0..3
    "mask": mask_tensor_or_none,      # float32 [1,224,224] or None
    "mask_available": bool_value,
    "sample_id": immutable_sample_id,
    "leakage_group_id": group_id,
    "source_dataset": dataset_name,
    "plane": plane_or_unknown,
}
```

Use a custom `collate_fn` or a separate `mask_available` tensor if missing masks are represented by a harmless placeholder **inside a batch**. The placeholder must be masked out of the loss so it has no supervision effect.

---

## 13. Training-only augmentations

Initial augmentation proposals (test on a representative stratified sample before use):

| Augmentation | Starting range | Notes |
|---|---|---|
| In-plane rotation | −5° to +5° | Apply image/mask geometry identically. |
| Translation | Up to ±3% of width/height | Ensure tumor is not cut off. |
| Brightness/contrast | Up to ±0.10 (`random_brightness_or_contrast_limit`) | Apply to image only. |
| Gaussian noise | `σ ≤ 0.01` in `[0,1]` intensity | Image only; not segmentation mask. |
| Zoom/crop | **Disabled** | Could remove lesion or change anatomy. |
| Horizontal flip | **Disabled** | Enabling it requires a recorded protocol amendment with medical justification. |
| Vertical flip | **Disabled** | May be anatomically implausible. |
| Elastic warping | **Disabled** | Can distort lesions and brain structure. |

**Operations order:** split → load image/mask → shared geometric augmentation (training only) → image-only photometric augmentation → deterministic resizing/padding/normalization. For the protected branch, construct both views from the same transformed, padded 224 × 224 image before normalization. Compute the protection map on the aligned mask at that resolution. Keep the chosen order fixed across matched runs. All variants use the same augmentation policy and matched seeds.

Augmentations are **generated on the fly from the training subset** and never saved as new independent examples that might accidentally enter evaluation directories. Confirm label preservation with a small expert or well-documented technical review set.

---

## 14. N1 lesion-protection and background perturbations

### 14.1 Purpose

The proposed TFBI-HQML objective asks whether predictions and learned representations remain stable when **selected nuisance characteristics** outside a protected lesion neighborhood change. This is an *empirical hypothesis*, not a claim that all non-lesion tissue is irrelevant.

### 14.2 Perturbation construction

For a valid tumor-mask example, let `M` be the binary tumor mask. Dilate it by a documented radius to define the protected core and taper outside that core to produce a continuous protected map `R∈[0,1]`. Keep `R=1` in the protected core. The starting radius for a `224 × 224` image is approximately **12 pixels**, to be justified through sensitivity tests. Define:

\[
\tilde{x}=R\odot x+(1-R)\odot \mathcal{P}(x),
\]

where \(\mathcal P\) is a mild, fixed-category perturbation (intensity/contrast change and small Gaussian noise; `config.yaml` `loss.background_consistency.transformations`) applied on `[0,1]` intensities **before** ImageNet normalization, not a geometric rearrangement of tissue. This deliberately protects the visible tumor and immediate surroundings; it does not guarantee that all other diagnostically relevant findings are preserved.

### 14.3 Safety/validity gates

- Use only images with a **verified aligned tumor mask**.
- Inspect examples from every class and plane; protect lesion-adjacent edema/mass-effect areas where annotation geometry supports doing so.
- Use small perturbations; pre-register the transformation families and candidate strength levels.
- Reject transformations that erase clinically relevant context, modify tumor shape or lead to uncertain labels.
- Do not use lesion masks at inference and do not evaluate robustness solely on mask-guided perturbations invented from held-out labels.
- Train classical and quantum consistency variants using **the same perturbation samples** and comparable representation dimensions.

### 14.4 No-mask and no-tumor examples

Standard class-preserving augmentation is permitted for images without masks, but the **mask-guided background-consistency loss is skipped**. No-tumor images do not receive a made-up lesion mask. Consider alternative label-preserving consistency for no-tumor cases only as an explicitly controlled secondary ablation, not as an unreported change to the primary objective.

### 14.5 Training loss eligibility matrix

| Sample type | Classification | Mask-attention supervision | Mask-guided background consistency |
|---|---|---|---|
| Classification image, valid linked tumor mask | Yes | If nonempty on attention grid | If protected view is approved |
| Classification image, no verified mask | Yes | No | No |
| Segmentation image, valid mask and trusted class | If included through an approved cohort amendment | If nonempty on attention grid | If protected view is approved |
| Segmentation image, no trustworthy class | No four-class classification loss | Yes if mask verified and in training group | No in the primary objective (the consistency pair needs a trusted class label; Document 04 §9.1) |
| `no_tumor` image, no mask | Yes | No | No |
| Test image | Evaluation only | No training loss | No training loss |

The masking/consistency losses should be normalized by the number of **eligible samples**, not total batch size, to avoid inadvertently changing their strength as mask coverage changes.

---

## 15. Preprocessing validation and quality assurance

### 15.1 Minimum visual inspection

Before any reportable training, review a stratified gallery: all four labels; all three planes; high/low image quality; cases with and without masks; smallest/largest lesion-mask area; random accepted/flagged duplicate pairs. The initial target is **at least 15 unique examples per available class × plane cell** where sufficient examples exist, plus **all unusual mask-link and conflicting-label cases**. This is a procedural target, not a claim that a radiologist has reviewed these files.

### 15.2 Automated image checks

- Dimensions > 0, load succeeds, no NaNs after conversion.
- Every padded/normalized tensor has shape `[3,224,224]`.
- Every verified mask tensor has shape `[1,224,224]` and only 0/1 values.
- Image-mask coordinate transforms share identical geometry.
- No raw image or mask file is modified by preprocessing.
- Class codes are consistent with frozen mapping.
- No test-only information enters learned normalization or augmentation decisions.

### 15.3 Source leakage controls

If the dataset shows strong correlation between class and imaging plane, border style, image origin, or aspect ratio, report it and consider matched-source/grouped evaluation. Do not erase source artifacts after seeing test performance unless that change is evaluated as a predeclared alternative on development data.

### 15.4 Robustness controls

Hold original, mildly perturbed, and stress-test versions of development-validation images; select perturbation magnitudes on development-validation only. For the locked test, compute one pre-specified robustness suite rather than repeatedly searching for whichever perturbations favor N1.

---

## 16. Dataset and mask-coverage diagnostics to report

Produce the following tables/figures *from actual audit outputs*:

1. **Dataset flow diagram:** reported release → counted original files → integrity exclusions → duplicate/patient groups → accepted splits.
2. **Class and plane distribution table** for original release and all final splits.
3. **Segmentation linkage table**: valid pairs within segmentation, verified cross-task matches, unmatched pairs, exclusions by reason.
4. **Duplicate-audit table**: byte-identical, decoded-identical, pHash candidates, confirmed transformed, conflicting labels, quarantine, cross-task, cross-split.
5. **Source-provenance table**: recovered Cheng/SARTAJ/Br35H identifiers and unknowns.
6. **Split-group distribution table**: groups, images, masks, class proportions, planes, possible patient links.
7. **Image preprocessing gallery** with representative images and correctly aligned masks.
8. **External overlap report** for BDNeuro-MRI v9 (if used).

Each figure must state *which split and data level it refers to*. For manuscript results, distinguish number of images from number of patients/examinations when patient IDs are unavailable.

---

## 17. Evaluation boundary and downstream modeling handoff

- **Primary endpoint:** macro-F1 on the frozen BRISC internal test, evaluated on the **classification samples** (not on a mixture that changes across models).
- **Classical/quantum fairness:** identical files, class label map, transforms and split manifests for EfficientNet-B0, ResNet-50 and MobileNetV2 and their VQC/classical matched heads.
- **Mask supervision:** used only for training, never a requirement for prediction.
- **Model selection:** development-validation only; thresholds for abstention and calibration selected without test labels.
- **External test:** BDNeuro-MRI v9 only after independence, label and modality checks. Do not fit or fine-tune using it if reporting zero-shot external evaluation.
- **Statistics:** report mean ± SD across training seeds and paired confidence intervals for the predeclared quantum-vs-classical macro-F1 contrast; resampling should respect confirmed groups where supported.
- **Limits:** do not claim patient-level diagnostic accuracy or clinical deployability from 2D public images.

### 17.1 Required handoff artifacts

```text
# Automated screening (audit_brisc.py --out data/audit_output)
data/audit_output/inventory.csv
data/audit_output/invalid_files.csv
data/audit_output/mask_issues.csv
data/audit_output/manifest_checksum_issues.csv
data/audit_output/duplicate_candidates.csv
data/audit_output/inventory_with_groups.csv
data/audit_output/label_conflict_groups.json
data/audit_output/PROVISIONAL_splits.csv        # never a final split
data/audit_output/provisional_split_counts.csv
data/audit_output/audit_report.json
# Human review (generate_03_dataset_audit.py, then manual completion)
data/manifests/03_dataset_audit.csv              # reviewed ledger, 34 columns
data/manifests/exclusions.csv                    # reviewed exclusions/quarantine ledger
data/manifests/duplicate_review_decisions.csv    # reviewer decisions per candidate pair
data/manifests/cross_task_links_verified.csv     # evidence for every VERIFIED_SAME_SCAN link
# Frozen split (generate_04_data_splits.py)
data/splits/brisc_grouped_v1.csv
data/splits/brisc_grouped_v1.csv.sha256
data/splits/brisc_grouped_v1.summary.json
# Paper tables/figures
results/data_audit/dataset_flow.png
results/data_audit/class_plane_split_table.csv
results/data_audit/segmentation_coverage_table.csv
results/data_audit/external_overlap_report.csv   # if applicable
```

The first ten files are written by the script; the `data/manifests/` review files other than the ledger and the `results/data_audit/` tables are prepared by the reviewers. Preprocessing settings live in `config.yaml`. These are **required future outputs**, not files we claim to have generated already.

---

## 18. Suggested execution sequence in Colab

### Environment setup

```text
1. Create TFBI-HQML repository and clean raw-data directories.
2. Download official BRISC data and make raw folders read-only.
3. Install pinned Python environment (Pillow, pandas, NumPy, imagehash,
   scikit-image, scikit-learn, OpenCV, PyTorch/TorchVision; package versions
   will be pinned and logged when the implementation is executed).
4. Run dataset inventory; compare with official manifest and checksums.
5. Run segmentation-pair validation and cross-task linkage audit.
6. Run exact, near, transformed-duplicate and provenance analyses.
7. Manually review candidate duplicates and mask anomalies; quarantine unknowns.
8. Construct and inspect final group-aware splits; hash and freeze them.
9. Test PyTorch Dataset/DataLoader outputs and transform alignment.
10. Run one **no-training** pass through batch loading and quality controls.
11. Sign off dataset gate; only then begin ResNet-50 baseline training.
```

**Existing starter package:** `TFBI_HQML_Supporting_03/brisc_audit_starter/` (`audit_brisc.py`, `BRISC_Audit_Colab.ipynb`, `requirements.txt`, `README.md`) can initialize inventory and candidate-duplicate generation. It is a **starter**, **not** a completed BRISC audit or patient-independence certificate. Review its outputs manually and ensure its cross-task linkage logic meets Sections 6–10 before accepting splits. Commands for steps 4–8 (from the assembled project root):

```bash
python brisc_audit_starter/audit_brisc.py --root data/raw/brisc2025 \
  --out data/audit_output --phash-radius 6
# If available, append --patient-map VERIFIED_MAP.csv to the audit command.
python generate_03_dataset_audit.py --audit-dir data/audit_output \
  --out data/manifests/03_dataset_audit.draft.csv --version YOUR_ACTUAL_DATASET_VERSION
# Preserve the draft. Save approved rows to 03_dataset_audit.csv after review.
python generate_04_data_splits.py --audit data/manifests/03_dataset_audit.csv \
  --out data/splits/brisc_grouped_v1.csv --split-version brisc_grouped_v1 --seed 20261105
```

### Recommended environment manifest

```yaml
project: TFBI-HQML
stage: dataset_audit
python_version: TO_RECORD
pytorch_version: TO_RECORD
pillow_version: TO_RECORD
scikit_learn_version: TO_RECORD
opencv_version: TO_RECORD
imagehash_version: TO_RECORD
numpy_version: TO_RECORD
code_commit: TO_RECORD
input_archive_sha256: TO_RECORD
split_seed: 20261105
image_size: [224, 224]
resize: preserve_aspect_then_pad
normalized_channels: 3
normalization_mean: [0.485, 0.456, 0.406]
normalization_std: [0.229, 0.224, 0.225]
```

---

## 19. Reproducibility, privacy and dataset ethics

The releases are public research datasets; this does **not** mean they provide full participant-level clinical history, histopathology or permission for new patient-specific medical interpretation. Respect repository licenses and original-source attribution. Do not attempt reidentification of patients or search for private identity information. Source-patient linkage should use **officially available research identifiers only**, stored with source namespaces, not public personal information.

The manuscript should follow the **CLAIM 2024 Update** [6], particularly data provenance, inclusion/exclusion criteria, reference standard, data partitioning, independence level, preprocessing, internal testing and external testing. Use *reference label* or *reference standard* rather than implying image labels are infallible clinical truth.

Record limitations such as incomplete subject identifiers, missing scanner metadata, public-source overlap, 2D sampling, and incomplete tumor-mask linkage. No version of this dataset protocol constitutes prospective clinical validation.

---

## 20. Contingency plans and stop/go decisions

| Scenario found in actual audit | Required action |
|---|---|
| Manifest counts differ from publication | Record exact release/version and discrepancies; verify source or change release. |
| Many missing/corrupt tumor masks | Exclude invalid masks from supervision; quantify remaining mask-eligible examples. |
| Segmentation task images not directly linked to classification images | Use auxiliary mask-supervised training with a **joint union audit**, not guessed labels/masks. |
| Confirmed duplicates span original train/test | Replace original splits with group-aware splits; report the problem. |
| Unable to recover patient IDs for most images | Report duplicate-group-disjoint **image-level** benchmark with residual patient-overlap risk. |
| Cross-class duplicate groups | Manually investigate; quarantine unresolved label conflicts. |
| BDNeuro overlaps BRISC or source provenance is unclear | Do not call it independent external validation; seek another source or downgrade claim. |
| Severe class × plane imbalance | Report; stratify groups where possible and analyze per-plane performance. |
| Protected-region perturbations change clinical evidence | Reduce strength, expand protected area or drop the perturbation condition. |
| Too few valid training mask examples | Reassess N1's feasibility; do not claim mask-supervised learning if it cannot be trained. |
| Test set accidentally used for tuning | Create and document a new strictly held-out set only if a scientifically justified uncontaminated one exists; otherwise disclose limitation. |

---

## 21. What *will not* be written until after execution

Do not insert any invented result such as:

- “The BRISC splits are fully leakage-free.”
- “Our test set includes N patients.” (patient IDs are not yet verified.)
- “All 4,793 masks correspond to classification images.”
- “We identified X duplicates, removed Y cases, and obtained 70/15/15 clean partitions.”
- “Independent external validation on BDNeuro-MRI is confirmed.”
- “N1 has higher accuracy / macro-F1 than classical models.”

Replace placeholders with actual audit logs, and cite the audit script and frozen split file in the Methods/Results sections.

---

## 22. Data audit output table — blank reporting template

| Measure | BRISC classification | BRISC segmentation | Joint dataset | Status |
|---|---:|---:|---:|---|
| Publisher-reported images | 6,000 | 4,793 paired images | Not a verified unique-image count | Published [2] |
| Files decoded successfully | TBD | TBD | TBD | Audit pending |
| Exact duplicate groups | TBD | TBD | TBD | Audit pending |
| Near/transformed confirmed duplicate groups | TBD | TBD | TBD | Audit pending |
| Confirmed cross-task matches | N/A | N/A | TBD | Audit pending |
| Image–mask pairs accepted | N/A | TBD | TBD | Audit pending |
| Verified patient groups recovered | TBD | TBD | TBD | Audit pending |
| Unresolved class-label conflicts | TBD | TBD | TBD | Audit pending |
| Excluded/quarantined images | TBD | TBD | TBD | Audit pending |
| Final training classification images | TBD | Auxiliary counts separate | TBD | Split pending |
| Final development-validation classification images | TBD | Auxiliary counts separate | TBD | Split pending |
| Final internal-test classification images | TBD | Auxiliary counts separate | TBD | Split pending |
| Confirmed group overlap between final splits | Must equal 0 | Must equal 0 | Must equal 0 | Pending |

Do not compute a combined “10,793 independent MRI images” count merely by adding 6,000 and 4,793: task overlap and source/patient relationships must be audited first.

---

## 23. Dataset audit decision log — template

| Date (UTC) | Decision ID | Source evidence | Proposed action | Reviewer | Impacted files/groups | Result |
|---|---|---|---|---|---|---|
| TBD | DATA-001 | Official release and manifest | Confirm exact edition and counts | TBD | Entire collection | Pending |
| TBD | DATA-002 | Image–mask overlays and linked_image | Confirm mask-link policy | TBD | Segmentation task | Pending |
| TBD | DATA-003 | Duplicate candidate report | Resolve duplicate groups | TBD | Candidate clusters | Pending |
| TBD | DATA-004 | Patient provenance records | Define patient-group confidence | TBD | Recovered identities | Pending |
| TBD | DATA-005 | Final split summary and digest | Freeze test partition | TBD | All accepted groups | Pending |
| TBD | DATA-006 | External overlap and provenance | Accept/downgrade BDNeuro external test | TBD | External data | Pending |

All changes made after the first model is trained must be documented with a version increment and impact assessment.

---

## 24. Methods text template for the future IEEE paper

> **Dataset and preprocessing (draft; complete only after actual audit).** We used the BRISC brain MRI dataset [2], consisting of publisher-reported classification and segmentation tasks. The classification task contains 6,000 images across four image labels, while the segmentation task contains 4,793 MRI image–mask pairs. We independently inventoried both tasks, verified mask linkages, and screened exact and transformed duplicate candidates. [Insert accepted-image count, group-resolution method, exclusion reasons and verified patient linkage rate.] Data were partitioned using [insert documented group-aware algorithm] into [insert actual train/validation/internal-test counts]. [State precisely whether patient independence is verified or remains uncertain.] Images were resized with aspect ratio preserved and padded to 224 × 224, converted into three-channel inputs, and normalized using ImageNet constants. Masks underwent identical geometry with nearest-neighbor interpolation. Training-only augmentation comprised [confirm the final values; protocol v1.0: rotation ±5°, translation ≤ 3%, brightness/contrast ±0.10, Gaussian noise σ ≤ 0.01, no flips or crops]. Preprocessing, split assignments and dataset exclusions were versioned before final testing. BDNeuro-MRI v9 was [included/not included] as a [fully qualified designation of external/secondary] testing source after [insert overlap/provenance checks].

Never leave bracketed placeholders in a submitted manuscript.

---

## 25. Handoff to Document 04 and model implementation

Once the dataset acceptance gate passes, the next implementation milestone is a **ResNet-50 classical baseline**. Follow these steps:

1. Load `data/splits/brisc_grouped_v1.csv`, verify its `.sha256`, and assert no confirmed `leakage_group_id` crosses splits (`experiments/manage_experiments.py preflight`).
2. Use the frozen class mapping and `224 × 224` preprocessing in all model branches.
3. Train the ResNet-50 M1 pilot (attention module present, mask and background losses off) and, separately, the standard global-pooling linear reference; capture macro-F1, accuracy, per-class metrics and confusion matrix.
4. Train the attention module with verified training masks; inspect predicted attention maps.
5. Introduce the controlled background perturbation and matched classical consistency loss.
6. Only then add the four-qubit PennyLane VQC and its classical comparator.
7. Preserve checkpoint metadata and result files with the **exact split digest** so every experimental result can be traced to the same data version.

N1 uses the same N1-eligible training records for its quantum and classical comparison; differences in mask availability or sample count are not allowed to confound that contrast.

---

## 26. Final checklist and stage-gate sign-off

### 26.1 Preprocessing protocol — finalized on paper

- [x] Primary dataset and role selected.
- [x] External dataset designated as conditional.
- [x] Four-class mapping frozen.
- [x] Data-integrity and cross-task audit algorithm specified.
- [x] Duplicate/patient grouping principles specified.
- [x] Proposed 4:1:1 grouped split strategy specified.
- [x] Image/mask preprocessing and augmentation starting rules specified.
- [x] Data/reporting templates defined.

### 26.2 Dataset audit — **must be completed on real data**

- [ ] Exact BRISC release downloaded and version recorded.
- [ ] Actual image, mask, class and plane counts reconciled.
- [ ] Manifest/checksums verified and exceptions resolved.
- [ ] Image–mask pair inventory completed.
- [ ] Classification↔segmentation linkage verified or auxiliary-training design explicitly adopted.
- [ ] Exact, transformed and near-duplicate candidate search completed.
- [ ] Candidate pairs manually resolved or quarantined.
- [ ] Recoverable patient/provenance links documented without reidentification.
- [ ] Class conflicts and mask defects resolved/excluded.
- [ ] Group-disjoint train/validation/test partition finalized and frozen.
- [ ] Automated split assertions pass.
- [ ] Preprocessing visual review and image–mask overlay tests pass.
- [ ] Final split digest, audit summary and inspection log saved.
- [ ] BDNeuro external-source suitability decided with written evidence.

**Gate decision:** **NOT YET PASSED**. No actual BRISC image archive was attached or audited in the preparation of this document. The presence of an audit starter script or documented procedure is not equivalent to having executed it.

**Next action:** Download the official BRISC release and run the audit. Once the final split report passes inspection, proceed to the ResNet-50 implementation specified in `04_Mathematical_Methodology_and_System_Architecture.md` with the frozen data manifest.

---

## 27. References and verification links

[1] **BRISC official dataset**, Kaggle, `briscdataset/brisc2025`. https://www.kaggle.com/datasets/briscdataset/brisc2025/ (official source for download; version must be recorded at download time).

[2] A. Fateh, Y. Rezvani, S. Moayedi, S. Rezvani, F. Fateh, M. Fateh, and V. Abolghasemi, **“BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification,”** *Scientific Data*, vol. 13, art. 361, 2026. https://doi.org/10.1038/s41597-026-06753-y (published dataset methods, counts, source caveats, layout, and manifest fields).

[3] **BRISC 2025**, Mendeley Data release (check version correspondence before mixing files). https://data.mendeley.com/datasets/c7dj4pwhcv/3 (alternative release description and logical directory layout).

[4] M. I. K. Hira and collaborators, **“BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification,”** Mendeley Data, version 9, 12 October 2026, DOI `10.17632/zwr4ntf94j.9`. https://data.mendeley.com/datasets/zwr4ntf94j/9 (author-reported counts, provenance and deduplication; patient independence not guaranteed).

[5] **“Does the Quantum Layer Help? A Leakage-Aware Benchmark of Hybrid Quantum–Classical Models for Brain Tumor MRI Classification,”** *Diagnostics*, vol. 16, no. 21, art. 3485, 2026. https://doi.org/10.3390/diagnostics16213485 (duplicate and patient-overlap audit of a *related Nickparvar version*, not a direct audit of BRISC).

[6] **“Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update,”** *Radiology: Artificial Intelligence*, 2024. https://doi.org/10.1148/ryai.240300 and https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/ (data provenance, reference standard, partitioning, reporting).

[7] **Nickparvar Brain Tumor MRI Dataset**, Kaggle (original composite source; do not regard as independent evaluation for BRISC). https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

---

## 28. Change log

| Version | Date | Changes | Experimental data generated? |
|---|---|---|---|
| 1.0 | 2026-11-05 | Detailed primary/external dataset plan, cross-task mask verification, duplicate and patient grouping, split protocol, preprocessing, QC and reporting gates | **No** |
| 1.1 | 2026-11-05 | Aligned with tooling and `config.yaml`: actual 34-column ledger and 22-column manifest schemas; `brisc_grouped_v1.csv` naming; `validation` split value; pHash radius 6 vs script default 8 and NCC/SSIM thresholds; bilinear resize, mask threshold 0.5, skip-and-log for vanished masks; brightness/contrast ±0.10 with flips/crops disabled; perturbation \(\mathcal P\) before normalization; audit commands and real output files; eligibility row for unlabeled segmentation images; M1 pilot wording | **No** |

**Document 03 status:** Prepared for implementation; **audit results and final partitions remain pending**.
