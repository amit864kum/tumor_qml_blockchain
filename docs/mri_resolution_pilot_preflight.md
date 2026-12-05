# Phase 1 R02 — Resolution pilot preflight

**R02 complete.** The experimental 224 × 224 and 384 × 384 input paths passed verification. **R03 is blocked by available physical memory** under the fixed R01 protocol. No MRI training started.

## Input and release verification

- The experimental loader uses the same 1,683 training and 362 validation rows in the same manifest order at both resolutions. It verifies the R01 membership and manifest SHA-256 digests. Both arms use the existing grayscale conversion, bilinear letterbox and normalization.
- The 224 tensors and content boxes matched the pinned release implementation exactly across all 2,045 screened development slices. All 384 tensors had the expected dimensions, aspect-preserving content box, label and empty mask placeholder for this classification-only pilot. A separate synthetic regression checked 384 pixel normalization, deterministic framing and mask alignment.
- Targeted tests reported **3 passed, 0 failed, 0 skipped, 9 deselected**. Both synthetic CPU arms completed the forward and backward checks with finite outputs and gradients. The final research release passed all manifest checksum checks, including the seed-53 checkpoint and uncertainty policy. [Input verification receipt](../output/mri_resolution_pilot_r02_20261202/tensors.json) · [Preprocessing source](../src/tfbi_hqml/data.py)

## CPU feasibility

| Measurement | 224 × 224 | 384 × 384 |
|---|---:|---:|
| Frozen-encoder training window, median seconds | 1.93 | 5.50 |
| Fine-tuning training window, median seconds | 2.51 | 11.75 |
| Validation batch, median seconds | 0.59 | 1.86 |
| Peak process working set | 0.72 GiB | 0.73 GiB |
| Peak private committed memory | 1.23 GiB | 1.42 GiB |
| Estimated six-epoch fit and validation | 26 min | 106 min |

The Windows CPU run used four Torch threads, four samples per batch and zero loader workers. Each stage used one unmeasured warm-up window and three timed windows of four batches. Validation used one warm-up and five timed batches. Estimates scale the medians to 106 training windows per epoch and 91 validation batches per arm, including measured development-image verification and loading time. The short runs give a planning estimate of **2 h 12 min** combined against a three-hour cap. The two final model state dictionaries are estimated at **180 MiB** combined, and D: had about **29.8 GiB** free against a 1 GiB artifact budget.

The R01 memory gate uses the higher measured process peak plus 1 GiB of headroom. The 384 arm peaked at 1.42 GiB of private committed memory, putting the host requirement at **2.42 GiB available physical memory**. The post-benchmark check showed **1.06 GiB** available. Check available memory again before launching R03, or use a CPU host that meets the memory gate. The short synthetic timing is not an accuracy measurement or a guarantee of full-run throughput. [224 benchmark](../output/mri_resolution_pilot_r02_20261202/benchmark_224.json) · [384 benchmark](../output/mri_resolution_pilot_r02_20261202/benchmark_384.json) · [Feasibility calculation](../output/mri_resolution_pilot_r02_20261202/feasibility.json)

## Reproduce the preflight

Run from the project root in the verified CPU study environment with the R01 ImageNet V2 file in the Torch cache. Use a new evidence directory. The benchmarks measure memory through Windows process counters.

```powershell
$env:PYTHONPATH = (Resolve-Path '.\src').Path
$preflightDir = Join-Path 'output' ('mri_resolution_preflight_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $preflightDir | Out-Null
python -B -u -m experiments.dataset_audit.resolution_pilot_preflight verify --output (Join-Path $preflightDir 'tensors.json')
python -B -u -m experiments.dataset_audit.resolution_pilot_preflight 224 --output (Join-Path $preflightDir 'benchmark_224.json')
python -B -u -m experiments.dataset_audit.resolution_pilot_preflight 384 --output (Join-Path $preflightDir 'benchmark_384.json')
```

[Preflight runner](../experiments/dataset_audit/resolution_pilot_preflight.py) · [Fixed protocol](mri_resolution_pilot_protocol.md) · [Status tracker](mri_accuracy_improvement_roadmap.md)
