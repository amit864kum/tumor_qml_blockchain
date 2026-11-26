# Supporting Component 06 — File Index

This index covers the experiment tracker. See the [master guide](master.md#4-authoritative-inventory-6-documents-and-10-support-components) for the complete workspace inventory.

| File | Description |
| --- | --- |
| `experiments/README.md` | Complete beginners' guide and research constraints |
| `experiments/experiment_plan.csv` | 72 predeclared run settings (not results) |
| `experiments/experiment_registry.csv` | 72 `PLANNED` status entries; metric cells blank |
| `experiments/manage_experiments.py` | CLI to init, preflight, prepare, sync, approve, summarize |
| `experiments/protocol_scope.json` | Snapshot of hypotheses and scope restrictions |
| `experiments/templates/experiment_notes.md` | Human reproducibility review checklist |
| `experiments/templates/epoch_metrics_template.csv` | Header-only per-epoch metric log schema |
| `experiments/templates/decision_log.csv` | Header-only protocol-change audit log |
| `experiments/tests/test_experiment_tracker.py` | 8 local synthetic unit tests |
| `experiments/runs/.gitkeep` | Empty run-output folder placeholder |

**No BRISC data, clinical conclusions, trained checkpoints, or measured research results are included.**

To install into Source Code 05, copy the `experiments/` folder to the same directory that contains `config.yaml` and `src/`. If running from a different path, always pass the existing approved manifest and actual BRISC root paths explicitly.
