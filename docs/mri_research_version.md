# Frozen MRI research version

Version `mri-research-2026-11-28` freezes the installed research application, its uncertainty policy, six matched comparison checkpoints, and the evidence behind the measured results. The [freeze record](../reproducibility/mri_research_freeze.json) lists the exact SHA-256 of each included artifact. The [independent-evaluation protocol](independent_mri_evaluation.md) is the path to a patient-level evaluation.

| Component | Frozen setting |
|---|---|
| Installed classifier | `experiments/runs/resnet50_M8_seed53/best.pt` |
| Checkpoint SHA-256 | `bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce` |
| Study partition | Audited BRISC manifest with 1,803 training, 381 validation and 383 historical test slices |
| Class indices | `0 glioma`, `1 meningioma`, `2 pituitary`, `3 no_tumor` |
| JPEG/PNG preprocessing | Decode into Pillow `L`, resize longest side to 224 with bilinear interpolation, center on a black 224 × 224 canvas, repeat grayscale into three equal channels, scale by 255, normalize with mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]` |
| Inference | ResNet-50 spatial features, attention-aware pooling, projection to four angles, analytic four-qubit PennyLane `default.qubit` circuit with two trainable entangling layers, and a linear class head |
| Temperature | Divide logits by **0.6371225080051024** before softmax |
| Abstention | Accept when the highest validation-scaled score is at least **0.6886108776539789**, otherwise display **Uncertain—specialist review required** |
| Policy fit | Clean 381-slice development validation set. Fit temperature by minimizing multiclass negative log likelihood. Select maximum coverage subject to a nominal one-sided Wilson upper error bound of 5%, at least 50% coverage, and at least 20 accepted cases |

The four circuit outputs are Pauli-Z expectation values, computed on a classical CPU. M7 uses a matched classical representation in the same pipeline. The equal-weight three-seed M8 ensemble is a development candidate. It reached **96.33%** validation accuracy versus **94.75%** for the installed M8 checkpoint, while meningioma recall fell from **80.65% to 74.19%**. The installed checkpoint and its uncertainty rule remain the frozen baseline.

### Interpreting the evidence

- **Historical test.** The installed M8 achieved **90.86%** accuracy over 383 BRISC slices. Across three seeds, the hybrid averaged **91.04%** and the matched classical model **93.99%**. The comparison does not demonstrate a quantum accuracy advantage.
- **Training example.** The **98.6%** glioma model score came from an exact BRISC training image. **99% accuracy and generalization to unseen patients remain unverified.**
- **Historical selective prediction.** The frozen rule accepted **361 of 383** slices and abstained on **22**. Accepted-case accuracy was **334/361 (92.52%)**, leaving **27 errors** among accepted predictions. The app’s per-image values are model scores. Reliable calibration on new patients has not been established.
- **Clinical scope.** The app is a research prototype. The medicine panel presents educational NCI information after an independently supplied clinician-confirmed diagnosis.

The [evaluation report](mri_app_evaluation.md) provides the class-level results and matrices. The [generalization review](mri_generalization_review.md) provides seed variation, calibration metrics, and the external screening and paired uncertainty estimate.

### Environment and commands

The reference environment is Windows x86-64, Python **3.12.3**, PyTorch **2.10.0+cpu**, TorchVision **0.25.0+cpu**, and PennyLane **0.45.1**. The [dependency lock](../reproducibility/runtime-win-cpu.txt) pins the recorded installed dependencies. The historical training-environment export remains under `data/runtime_checks/`. The application source in the archive is the pinned project version.

From the extracted archive in PowerShell:

```powershell
py -3.12 -m venv .venv
$python = Join-Path (Get-Location).Path '.venv/Scripts/python.exe'
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu' 'torchvision==0.25.0+cpu'
& $python -m pip install -r reproducibility/runtime-win-cpu.txt
& $python -m pip install --no-deps --no-build-isolation -e .
& $python -m pip check
& $python experiments/freeze_mri_research.py --verify
& $python -m tfbi_hqml.mri_app
```

The first command requires a registered Python 3.12 installation. Use Python 3.12.3 to match the verified reference exactly. Open [the local application](http://127.0.0.1:8501/) while the server is running. Run the following commands in another shell with the same environment:

```powershell
$python = Join-Path (Get-Location).Path '.venv/Scripts/python.exe'
& $python experiments/audit_mri_generalization.py --archived-only --out-dir output/reproduced_archived_evidence
& $python -m tfbi_hqml.calibration fit --predictions data/app_validation/resnet50_M8_seed53/predictions.csv --evaluation data/app_validation/resnet50_M8_seed53/evaluation.json --manifest data/splits/brisc_grouped_v3_e02_masks.csv --out-dir output/reproduced_app_policy --max-error 0.05
$testScratch = Join-Path (Get-Location).Path 'tmp/test-scratch'
New-Item -ItemType Directory -Path $testScratch -Force | Out-Null
$env:TEMP = $testScratch
$env:TMP = $testScratch
$env:MPLCONFIGDIR = Join-Path $testScratch 'matplotlib'
& $python -m pytest -q
```

The archived-evidence command reproduces the metrics without opening source images. The package contains the original full audit, excluded-case list, abstention list, study manifests, policy-fit logits, nine archived historical external evaluations, and 33 historical internal evaluations. It includes the six matched M7/M8 weights and the app’s experimental segmentation checkpoint. Software test results are recorded independently in [the software test log](../reproducibility/software_tests.txt). They measure software behavior.

Raw MRI files are obtained from the original publishers under their terms. The package includes source and version records for BRISC v6 and BDNeuro v9. Restore the matching images under `data/raw/brisc2025/brisc2025/` and `data/raw/bdneuro_mri_v9/` to repeat the raw-image audit. Omit `--archived-only` to verify source image hashes and reproduce native image-size and encoding summaries. The [evaluation report](mri_app_evaluation.md#uncertainty-policy) shows the command that re-exports the validation logits from the original images. Historical test claims in this release come from the saved predictions. The independent test workflow uses a new locked patient cohort.
