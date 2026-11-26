# TFBI-HQML — Supporting File 02: Experiment configuration

This bundle includes the **same settings** in `config.yaml` (the filename scripts should load) and `02_config.yaml` (the numbered archive copy). Do not edit them independently. Prefer `config.yaml` in the project root.

## What is covered
- BRISC primary / BDNeuro-MRI conditional external datasets.
- Joint classification–segmentation audit and grouped split safety checks.
- 224×224 preprocessing and controlled augmentations.
- EfficientNet-B0, ResNet-50, MobileNetV2, an attention layer, a four-qubit VQC and 24-parameter classical representation control.
- N1 classification, mask and background consistency losses.
- Eight ablation variants, three seeds, primary M8-versus-M7 comparison.
- Validation-only model selection, test-set isolation, uncertainty assessment and educational clinical-information safeguards.

## Usage
```python
import yaml
from pathlib import Path
config = yaml.safe_load(Path('config.yaml').read_text(encoding='utf-8'))
print(config['model']['cnn_backbones'])
```

## Important limitations
- This is a **declarative protocol**, not an executable training script. Code for the audit, loader, model and evaluator must explicitly apply these settings.
- The dataset directory tree and hashes must be checked after downloading the actual BRISC release; no audit has been run here.
- The BRISC segmentation pairs and classification images are separate tasks. Filename resemblance is not evidence of verified cross-task pairing. Train-time mask supervision may only use audited, approved records.
- `splitting.target_ratios` are targets. Final group-aware counts are determined from real audited data.
- Dataset metrics, novelty, quantum benefit, and clinical efficacy have **not** been demonstrated.
- Record any protocol changes before locked-test access. Archive the exact config and SHA-256 with each run. The tracker’s v1 plan expects the existing three backbones, eight variants, and three seeds.
