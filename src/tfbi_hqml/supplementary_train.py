"""Train optional baselines and matched circuit architectures without changing core runs."""

import argparse
from pathlib import Path

from .extended_models import HEADS, ModelSpec, build_model
from .models import BACKBONES
from .research_io import digest, write_json
from .train import QUANTUM_VARIANTS, train


def run(args):
    spec = ModelSpec(args.backbone, args.head, args.wires, args.layers, args.hidden)
    if (spec.head == "quantum") != (args.variant in QUANTUM_VARIANTS):
        raise ValueError("Quantum heads require M2/M4/M6/M8; classical heads require M1/M3/M5/M7")
    if spec.head == "global_linear" and args.variant != "M1":
        raise ValueError("Standard pooling is a classification-only M1 baseline")
    run_id = f"{spec.tag}_{args.variant}_seed{args.seed}"
    identity = {"extension_schema": 1, "model_spec": spec.to_dict(), "run_id": run_id}
    train(args, model_factory=lambda **kwargs: build_model(spec, **kwargs), extension_identity=identity)
    write_json(args.run_dir / "run_spec.json", {
        **identity, "backbone": args.backbone, "variant": args.variant, "seed": args.seed,
        "config_sha256": digest(args.config), "manifest_sha256": digest(args.manifest),
        "training_split": "train", "evaluation_split": "validation",
        "scope": "Exploratory supplementary architecture study; no automatic test access",
        "pretrained": not args.no_pretrained,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "data-root", "run-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="resnet50")
    parser.add_argument("--variant", choices=tuple(f"M{i}" for i in range(1, 9)), required=True)
    parser.add_argument("--head", choices=HEADS, required=True)
    parser.add_argument("--wires", type=int, choices=(2, 4, 6), default=4)
    parser.add_argument("--layers", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--perturbation-review", type=Path)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--save-last-epoch", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dataloader-workers", type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
