# Phase 7 meningioma error analysis

The exploratory training set contained **130 meningioma slices** and validation contained **31**, with 20 axial, 9 sagittal and 2 coronal. The table shows each seed separately. All models predicted the same 31 samples per seed, allowing slice-paired comparisons. [Membership](../output/phase7_fixed_features_v1/run2/development_membership.csv) · [Per-seed and plane counts](../output/phase7_fixed_features_v1/run2/analysis.json)

| Arm | Correct meningioma ranks, seeds 17 / 29 / 53 | Mean recall | Mean precision | Meningioma ranked glioma / pituitary / no tumor over three repeats |
|---|---:|---:|---:|---:|
| Q4 | 7 / 11 / 5 | 24.73% | 59.52% | 25 / 2 / 43 |
| C4 | 11 / 10 / 11 | 34.41% | 62.77% | 23 / 1 / 37 |
| **MLP4** | **9 / 13 / 16** | **40.86%** | 62.84% | 23 / 3 / 29 |
| MLP8 | 11 / 11 / 12 | 36.56% | **67.18%** | 24 / 3 / 32 |
| Fourier4 | 11 / 8 / 13 | 34.41% | 65.51% | 23 / 1 / 37 |

These repeat totals count predictions on the same slices, including repeat errors. For each arm the most common wrong rank for meningioma was no tumor, followed by glioma. For example, MLP4 seed 53 produced **16 meningioma, eight glioma, one pituitary and six no-tumor ranks** on the 31 meningioma slices. MLP4 repaired seven C4 meningioma misses and introduced two new misses in that seed. Across seeds, MLP4 versus C4 repaired 2/3/7 meningioma misses and introduced 4/0/2, respectively. [Confusion matrices](../output/phase7_fixed_features_v1/run2/results.json) · [Matched errors](../output/phase7_fixed_features_v1/run2/analysis.json)

Across three repeats, MLP4 classified 31 of 60 axial, 7 of 27 sagittal and 0 of 6 coronal meningioma observations correctly. Q4 counts were 19, 4 and 0 on those same denominators. All three Q4 seeds ranked seven of nine sagittal meningioma slices as glioma. The two coronal slices offer too little support for a plane-specific conclusion. Plane associations can reflect cohort composition, visible lesion location, acquisition or representation and do not establish a mechanism.

The MLP4 recall gain over C4 came with **25** no-tumor slices ranked as tumor across three repeats, compared with **19** for C4 and **17** for MLP8. MLP4 had higher point estimates of pituitary precision and recall than C4. MLP8 traded some meningioma recall and pituitary precision for higher pituitary recall and fewer no-tumor false positives relative to MLP4. Neither MLP matches the previous MRI-trained M8's **25/31** meningioma recall on the same filtered validation set. The neutral representations and training objectives differ across the studies. No new clinical label review was performed. [Earlier data and readout experiment](mri_generalization_development_followup.md#measured-development-results)

The next focused diagnostic should test whether preserving spatial information before head fitting reduces meningioma-to-no-tumor and meningioma-to-glioma errors. Hold the ResNet feature map, PCA rank, head and optimization fixed, and compare global means with fixed spatial pooling. A patient-linked, clinically adjudicated development cohort would let reviewers assess lesion visibility and separate plane effects from differences in patients or exams. Reserve a fresh locked evaluation before using any result to support a generalization claim. [Patient-level protocol](patient_level_evaluation_protocol.md)
