# Figures

The collector writes `<split>/<run_id>_confusion.png`, `<split>/<run_id>_calibration.png`, and `<split>/<run_id>_risk_coverage.png` after import. They summarize the probabilities supplied with the run.

Confusion matrices use the four BRISC classification labels, Glioma, Meningioma, Pituitary, and No tumor. Rows show reference labels and columns show predictions. Each cell includes the image count and its percentage within the reference row. The color scale spans 0–100% for every run, and row labels include class support. A class with zero reference images has an undefined row percentage, displayed as N/A. Titles identify the run, partition, and sample count.

Verified E02 development figures can be regenerated from the workspace root with `python data/e02/generate_validation_figures.py`. This writes `data/e02/validation_figures/` and its ZIP archive, including a provenance record of the verified runs and any pending runs.

See the [results guide](../../README.md) for the import and comparison workflow.
