# Final research release for Windows

**Build** · `mri-final-research-v1`  
**Verified URL** · [http://127.0.0.1:8510/](http://127.0.0.1:8510/)  
**Research Use Only — Not for Clinical Diagnosis**

## Launch from the project or packaged directory

Use 64-bit Windows and Python **3.12.3**, the tested version. The runtime is CPU-only. The lock lists every pinned Python dependency, including Torch 2.10.0+cpu, TorchVision 0.25.0+cpu, PennyLane 0.45.1 and Pillow 12.3.0. Use your existing pinned environment or create a new virtual environment on the project drive. Initial installation requires access to the package indexes. The live verification used the existing pinned study environment. [Full Windows CPU lock](../output/mri_final_working/reproducibility/runtime-win-cpu.txt)

```powershell
$repo = 'D:/Tumor_quantam_machine_learning'
$appRoot = $repo
$venv = "$repo/tmp/final-v1-venv"
py -3.12 -m venv $venv
$studyPython = "$venv/Scripts/python.exe"
& $studyPython --version
& $studyPython -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r "$appRoot/output/mri_final_working/reproducibility/runtime-win-cpu.txt"
& $studyPython -m pip check
```

If using the existing study environment, set `$studyPython` to its Python executable and skip environment creation. Set `$appRoot` to the extracted release root to run a portable copy. The launcher can be called from any working directory.

```powershell
& $studyPython -B "$appRoot/research_release/final_v1/launch.py" --verify-only
& $studyPython -B "$appRoot/research_release/final_v1/launch.py"
```

In a second terminal, run `Invoke-RestMethod 'http://127.0.0.1:8510/status'`. Expect `mri-final-research-v1`, `guard_build=mri-input-staging-v1`, `input_guard=1`, `run_id=resnet50_M8_seed53` and both frozen-match flags true. The temperature is `0.6371225080051024` and cutoff `0.6886108776539789`. The JSON includes actual launcher, guard and frozen module paths. [Release asset digests](../research_release/final_v1/release.json)

| Artifact | Expected SHA-256 |
|---|---|
| Seed-53 checkpoint | `bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce` |
| Frozen score policy | `b898bb2ae151343d50a7e398e569232dc9f687b979b03bbdec8fe56dfeac6116` |

## Rebuild the portable folder and examples

```powershell
$release = "$repo/output/final_year_research_v1"
& $studyPython -B "$repo/research_release/final_v1/build.py" $release
& $studyPython -B "$release/research_release/final_v1/verify_browser.py" "$release/examples" --examples-only
& $studyPython -B "$release/research_release/final_v1/launch.py" --verify-only
```

Choose an unused directory for a new build, and use the already built folder as-is where available. The explicit allowlist copies program files, weights and policy, audit metadata needed to bind those weights, locked dependencies, documentation and browser checks. The split metadata include no source patient IDs. The packaging operation excludes raw dataset images, patient records, credentials, user-upload files, restricted metadata and unrelated archives. Supporting research evidence is linked from the full project checkout. [Builder](../research_release/final_v1/build.py) · [Demo guide](final_project_demo_guide.md)

## Inputs and troubleshooting

- JPEG/PNG, one raster frame and at most **8 MiB** each. Input edges must be **16–4,096 pixels**. Single slices and crops must retain at least 16 pixels on the short edge after the 224-pixel resize. Batch and montage limits are **12 items**. Choose opaque original exports. A recognizable grid requires reviewed source-resolution panel bounds, and a failed panel does not block its siblings.
- A blank, corrupt or unsupported upload receives a structured notice with no prediction. The gate cannot authenticate MRI modality, sequence, anatomy, complete study coverage or diagnostic quality. DICOM and NIfTI are outside this browser workflow. Files are processed locally in memory unless an extracted-panel download is deliberately saved.
- If the port is occupied, launch with `--port 8511` and use the printed URL. Stop the local server with **Ctrl+C**. The application binds only to loopback.
- If startup rejects a missing or changed asset, restore an intact final release or rebuild from the verified source. Keep the package byte-for-byte intact. If Python imports fail, confirm the selected interpreter and the pinned environment. The historical launch command for port 8503 remains documented separately. [Historical reproduction](phase1_reproduction.md)
- If Playwright cannot find Chrome, set `CHROME_EXECUTABLE` to an installed Chromium-based browser executable. Set `PLAYWRIGHT_MODULE` to the pinned Playwright package directory. The browser fixtures include no real patients. [Test commands and results](final_project_test_results.md)
