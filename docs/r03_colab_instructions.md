# Run the paired R03 pilot on Google Colab

Use the [R03 notebook](../experiments/r03_colab.ipynb) and the local `output/r03_colab/r03_colab_input.zip` input bundle. This is a fresh, development-only replication of the 224 × 224 and 384 × 384 classical ResNet-50 M1 arms on the same Colab hardware. Both fit six epochs on the same 1,683 screened training slices and then score the same 362 validation slices. The notebook applies the existing [R03 comparison criteria](mri_resolution_pilot_protocol.md#progression-and-stopping-criteria). Patient independence remains unverified.

## Run the notebook

1. Upload `r03_colab_input.zip` directly into **My Drive** in Google Drive. Keep that filename. The ZIP contains the selected public BRISC images, code and checksums needed for the run.
2. Open [Google Colab](https://colab.research.google.com/). Select **File → Upload notebook** and upload `r03_colab.ipynb`.
3. Open **Runtime → Change runtime type**, choose **GPU** under **Hardware accelerator**, then save. For a CPU-only run, choose **None** and set `DEVICE = "cpu"` in the first cell. The notebook uses a separate result folder for each backend.
4. Choose **Runtime → Run all** and approve Google Drive access when prompted. The notebook verifies the ZIP and all screened inputs, downloads the checksum-pinned ImageNet initialization from PyTorch if needed, then times synthetic steps on the assigned hardware before training.
5. Leave the notebook connected while it runs. The results cell prints both validation accuracies, both macro F1 scores and the progression decision. The saved `comparison.json` also contains per-class counts, precision, recall, F1 scores and confusion matrices. With the default GPU settings, the output folder is **My Drive → R03_Colab_Results → r03_cuda_v1**.

Free Colab sessions can disconnect or change hardware. Run the same notebook again with the same Drive output folder and matching runtime to continue from the last saved epoch. Each epoch includes a recovery checkpoint containing the model, optimizer and training order state. Use one notebook session per output folder. If Colab assigns incompatible hardware or package versions, reconnect with the previous setup or use a new `RUN_NAME` and run the pair from the start. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) · [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)

## Input provenance

The ZIP uses original image bytes for the screened BRISC 2025 development subset and includes the frozen manifest, membership and image-size records. The classification role comes from the project's frozen split fields. Some source filenames retain the publisher's `test` name even though the project's manifest assigns those rows to development. The project's historical test image files, BDNeuro images, and frozen model weights are outside this bundle.

BRISC data attribution goes to Amirreza Fateh, Yasin Rezvani, Sara Moayedi, Sadjad Rezvani, Fatemeh Fateh, Mansoor Fateh and Vahid Abolghasemi. The package selects existing BRISC slices without altering the files. The publisher's public dataset record lists CC BY 4.0. [BRISC dataset record](https://doi.org/10.6084/m9.figshare.30533120.v1) · [BRISC paper](https://doi.org/10.1038/s41597-026-06753-y) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
