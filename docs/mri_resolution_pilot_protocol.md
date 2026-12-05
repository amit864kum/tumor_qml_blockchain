# Phase 1 R01 — BRISC resolution pilot protocol

**R01 decision:** Proceed to the R02 implementation and CPU preflight. Compare 224 × 224 and 384 × 384 on the same complete screened development cohort. The outcome applies to these mixed-resolution BRISC exports. Model fitting is gated by the R02 preflight.

## Development membership and overlap audit

Verified the file SHA-256 for all 2,184 BRISC development files. Reapplied the recorded exact file and decoded-pixel overlap checks using the protected hash records for 383 historical BRISC test rows, 889 BDNeuro test rows and one previously reported BDNeuro example. Retained the same 1,683 training and 362 validation records as the archived development experiment, with matching IDs, labels and split assignments. The screen excluded 120 training and 19 validation records by leakage group. No recorded file hash, decoded-pixel hash, duplicate group or leakage group crossed the retained train, validation and protected BRISC test partitions. These checks use protected test metadata. Test pixels and predictions are outside the experiment.

The manifest SHA-256 is `cee6b644749a0431a79fdfb29cb92bc76d885906307dc33df3d14df5b482e4af`, matching the frozen selection record. The screened membership SHA-256 is `1e9615b6c21b725b7fd40185170d877aee3481f3e7009e49e1385d581dadeff5`. Patient IDs are absent, so patient independence is unverified. The split has been used for prior development experiments. [Selection record](../data/manifests/test_selection_record.json) · [Screened membership](../output/spatial_pooling_exploratory_20261201/membership.csv) · [Audit receipt](../output/mri_resolution_pilot_r01_20261202/audit.json)

## Source image dimensions

| Class | Train, all | Validation, all | Train, long axis ≥384 | Validation, long axis ≥384 | Validation, both axes ≥384 |
|---|---:|---:|---:|---:|---:|
| Glioma | 524 | 138 | 524 | 138 | 138 |
| Meningioma | 130 | 31 | 48 | 11 | 8 |
| Pituitary tumor | 297 | 13 | 286 | 11 | 11 |
| No tumor | 732 | 180 | 248 | 71 | 71 |
| **Total** | **1,683** | **362** | **1,106** | **231** | **228** |

Validation meningiomas comprise 20 axial, 2 coronal and 9 sagittal slices. The full census records dimensions by split, class and manifest plane for all retained files. A long-axis cutoff at 384 would remove 20 of 31 validation meningiomas and 109 of 180 no-tumor slices. Keep all rows in both arms. Use source long-axis `<384` and `≥384` strata for descriptive results only. Some exports are upsampled at 384, and JPEG dimensions do not establish the original acquisition resolution. Any measured effect combines resampling, input grid and downstream feature-map differences. [Per-slice dimensions](../output/mri_resolution_pilot_r01_20261202/native_dimensions.csv) · [Class and plane dimension counts](../output/mri_resolution_pilot_r01_20261202/audit.json)

## Fixed experimental settings

| Setting | Both arms |
|---|---|
| Model and objective | Existing classical ResNet-50 M1 attention/readout model. Four-class, unweighted cross-entropy only. No auxiliary losses or masks. |
| Inputs | Grayscale rendered as three channels, whole-slice bilinear letterbox and current normalization. The sole varied setting is the target side length, 224 or 384. |
| Initialization | Seed 53 with a common initial model state from Torchvision ImageNet V2 and a seeded classification head. Cached weights SHA-256 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`. |
| Fit budget | Two fits, six epochs each. Freeze the encoder for epochs 1–2, then unfreeze its final stage for epochs 3–6. Use the same epoch row order, microbatch size 4, effective batch size 16 and actual sample count for the final partial window. |
| Optimizer | AdamW, learning rate `0.001` for the head and `0.00001` for the unfrozen encoder stage, weight decay `0.0001`. No scheduler, stochastic augmentation or class resampling. |
| Evaluation | Compare only the final epoch checkpoints on the 362 screened validation slices after both fits. Evaluate all top-ranked classes before any acceptance policy. Report accuracy, macro F1, class precision and recall, counts, confusion matrices, time and peak memory. Record the software versions and artifact digests. |

The R02 preflight must verify exact 224 preprocessing parity, deterministic 384 framing and normalization, the same ordered split membership and finite model outputs and gradients at both sizes. Benchmark steady-state synthetic forward and backward steps at both sizes using four CPU threads and zero dataloader workers. Extrapolate both fits plus validation to the six-epoch budget. Use a combined ceiling of **3 hours** and **1 GiB** of new run artifacts on D:. Require available physical memory to cover the estimated peak process footprint plus **1 GiB** of headroom and stop on memory pressure, nonfinite values or a breached budget. R01 observed about **0.67 GiB** of free physical memory on the 4-core, approximately 8 GiB host. Full-fit resource feasibility awaits a fresh R02 measurement. Keep pilot outputs under `experiments/future_runs`.

## Progression and stopping criteria

Advance the 384 input to a matched-head development comparison only if it meets **all** of the following relative to 224. Apply the criteria once to the paired final outputs.

1. Four-class macro F1 increases by at least **0.02**.
2. At least **two more meningioma slices** are correctly ranked out of 31.
3. Pituitary precision and recall each equal or exceed the control. Use zero precision for zero pituitary predictions and require at least one correctly ranked pituitary slice for progression.
4. Among the 180 no-tumor slices, neither the total ranked as tumor nor the number ranked as pituitary increases.

On failure, record the paired results and close the 384 branch. A passing result supports a further development comparison. Independent four-class performance and the 98–99% target require the separate locked patient-level evaluation described in the roadmap.

## Reproduce the audit

From the project root, run the audit with a Python environment that has Pillow. Use a new output directory.

```powershell
python -B -m experiments.dataset_audit.audit_resolution_pilot --output output/mri_resolution_pilot_r01_recheck
```

[Audit script](../experiments/dataset_audit/audit_resolution_pilot.py) · [Overlap screen](../experiments/dataset_audit/overlap_screen.py) · [Roadmap](mri_accuracy_improvement_roadmap.md)
