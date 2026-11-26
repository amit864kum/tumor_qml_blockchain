# Post-study extension results

All analyses below are exploratory and distinct from the frozen minimum study.
Completed jobs: 22/22. Runner status: `ALL_22_POSTSTUDY_JOBS_VERIFIED`.

Patient independence and clinical annotation accuracy remain unverified.

## Held-out validation attention

Threshold 0.5; 199 technically screened publisher masks, two withheld. Deletion replaces 20% of content with mean grayscale. The intervention is artificial and does not establish causal explanation fidelity.

| Run | Dice | Pointing hit | Mask attention mass | Top-minus-bottom deletion drop |
|---|---|---|---|---|
| resnet50_M7_seed17 | 0.1269 | 0.1960 | 0.0754 | +0.1200 |
| resnet50_M8_seed17 | 0.0566 | 0.1658 | 0.0415 | +0.0410 |
| resnet50_M8_aug_ce_only_seed17 | 0.0922 | 0.2211 | 0.0914 | +0.1338 |
| resnet50_M7_seed29 | 0.1307 | 0.2362 | 0.1145 | +0.2808 |
| resnet50_M8_seed29 | 0.0372 | 0.1307 | 0.0364 | +0.0923 |
| resnet50_M8_aug_ce_only_seed29 | 0.0452 | 0.1457 | 0.0392 | +0.0959 |
| resnet50_M7_seed53 | 0.1215 | 0.2563 | 0.1152 | +0.1591 |
| resnet50_M8_seed53 | 0.1054 | 0.2261 | 0.0705 | +0.0890 |
| resnet50_M8_aug_ce_only_seed53 | 0.1017 | 0.2261 | 0.0708 | +0.1548 |

![Attention overlap](../data/extensions/figures/attention_overlap.png)

![Prespecified validation examples](../data/extensions/figures/attention_examples.png)

## Fixed-checkpoint circuit sensitivity

Joint computational-basis samples simulate 128, 1,024, and 8,192 shots. Parameter perturbations use standard deviations 0.01, 0.05, and 0.1. No model is retrained for these diagnostics. Qubit/depth gradient outputs are initialization checks, not architecture-performance ablations.

| Run | Condition | Mean macro-F1 change |
|---|---|---|
| resnet50_M8_seed17 | analytic | +0.0000 |
| resnet50_M8_seed17 | parameter_noise_sigma_0.01 | +0.0029 |
| resnet50_M8_seed17 | parameter_noise_sigma_0.05 | +0.0054 |
| resnet50_M8_seed17 | parameter_noise_sigma_0.1 | -0.0040 |
| resnet50_M8_seed17 | shots_1024 | +0.0173 |
| resnet50_M8_seed17 | shots_128 | -0.0025 |
| resnet50_M8_seed17 | shots_8192 | +0.0000 |
| resnet50_M8_seed29 | analytic | +0.0000 |
| resnet50_M8_seed29 | parameter_noise_sigma_0.01 | -0.0025 |
| resnet50_M8_seed29 | parameter_noise_sigma_0.05 | +0.0072 |
| resnet50_M8_seed29 | parameter_noise_sigma_0.1 | +0.0152 |
| resnet50_M8_seed29 | shots_1024 | -0.0004 |
| resnet50_M8_seed29 | shots_128 | -0.0061 |
| resnet50_M8_seed29 | shots_8192 | +0.0020 |
| resnet50_M8_seed53 | analytic | +0.0000 |
| resnet50_M8_seed53 | parameter_noise_sigma_0.01 | -0.0076 |
| resnet50_M8_seed53 | parameter_noise_sigma_0.05 | -0.0070 |
| resnet50_M8_seed53 | parameter_noise_sigma_0.1 | -0.0046 |
| resnet50_M8_seed53 | shots_1024 | -0.0125 |
| resnet50_M8_seed53 | shots_128 | -0.0127 |
| resnet50_M8_seed53 | shots_8192 | -0.0051 |

## External publisher-test images

221 images retained after conservative cross-source screening. Of 5941 external images across all publisher splits, 4483 were conservatively quarantined as overlap candidates, duplicates, or label conflicts; candidate status does not prove duplication. No external training, threshold tuning, or model selection was performed. Publisher label equivalence and patient independence have not been clinically verified. The embedded README retains consent/attribution and license placeholders; hosting metadata lists CC BY 4.0. See the acquisition review JSON for provenance limits.

| Run | N | Accuracy | Macro-F1 |
|---|---|---|---|
| resnet50_M7_seed17 | 221 | 0.7557 | 0.7033 |
| resnet50_M8_seed17 | 221 | 0.7014 | 0.6011 |
| resnet50_M8_aug_ce_only_seed17 | 221 | 0.6290 | 0.5302 |
| resnet50_M7_seed29 | 221 | 0.7828 | 0.7220 |
| resnet50_M8_seed29 | 221 | 0.7330 | 0.6654 |
| resnet50_M8_aug_ce_only_seed29 | 221 | 0.6923 | 0.6260 |
| resnet50_M7_seed53 | 221 | 0.7104 | 0.6556 |
| resnet50_M8_seed53 | 221 | 0.6697 | 0.6220 |
| resnet50_M8_aug_ce_only_seed53 | 221 | 0.6833 | 0.6442 |

![External performance](../data/extensions/figures/external_macro_f1.png)

### Paired external image-level comparison

| Seed | M8 minus M7 | Descriptive 95% interval |
|---|---|---|
| 17 | -0.1023 | [-0.1860, -0.0178] |
| 29 | -0.0567 | [-0.1269, +0.0055] |
| 53 | -0.0336 | [-0.1042, +0.0302] |

Intervals use 2,000 paired image resamples with seed 20261120. Patient correlation is unaccounted for; these are descriptive image-level intervals, with no multiplicity correction or clinical confirmation.

## Remaining evidence

The 72-cell training queue is tracked separately. A complete post-study diagnostic batch does not mean all expanded training has finished. Clinical expert review, recoverable patient identities, and author/institutional declarations cannot be inferred from model files.
