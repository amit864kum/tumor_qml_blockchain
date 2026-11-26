"""Fixed-checkpoint circuit noise/shot sensitivity and architecture gradient diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BRISCDataset
from .research_io import digest, load_selected_model, write_csv, write_json
from .train import validation_metrics


def sampled_z_expectations(probabilities, shots, seed):
    """Draw joint computational-basis measurements, retaining Z correlations."""
    if shots < 1:
        raise ValueError("Shots must be positive")
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 16:
        raise ValueError("Expected four-qubit basis probabilities")
    if not np.isfinite(probabilities).all() or (probabilities < -1e-10).any():
        raise ValueError("Invalid basis probabilities")
    probabilities = probabilities.clip(0)
    if not np.allclose(probabilities.sum(1), 1, atol=1e-6):
        raise ValueError("Basis probabilities must sum to one")
    probabilities /= probabilities.sum(1, keepdims=True)
    rng = np.random.default_rng(seed)
    signs = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
    return np.stack([rng.multinomial(shots, p) @ signs / shots for p in probabilities])


def architecture_gradients():
    import pennylane as qml
    rows = []
    # Initialization diagnostics only: these architectures are not trained models.
    for wires in (2,4,6):
        for layers in (1,2,4):
            for seed in (17,29,53):
                generator = torch.Generator().manual_seed(seed)
                weights = (torch.rand(layers,wires,3,generator=generator,dtype=torch.float64)*.2-.1).requires_grad_()
                angles = torch.linspace(-1,1,wires,dtype=torch.float64)
                device = qml.device("default.qubit",wires=wires,shots=None)
                @qml.qnode(device,interface="torch",diff_method="backprop")
                def circuit(x,w):
                    qml.AngleEmbedding(x,wires=range(wires),rotation="Y")
                    qml.StronglyEntanglingLayers(w,wires=range(wires),ranges=[1]*layers)
                    return qml.expval(qml.PauliZ(0))
                output = circuit(angles,weights)
                gradient, = torch.autograd.grad(output,weights)
                rows.append({"wires": wires,"layers": layers,"seed": seed,"parameters": weights.numel(),
                             "expectation": float(output.detach()),"gradient_l2": float(gradient.norm()),
                             "gradient_finite": bool(torch.isfinite(gradient).all())})
    return rows


def evaluate_circuit(checkpoint, selection, manifest, data_root, output):
    import pennylane as qml
    if output.exists():
        raise FileExistsError(output)
    model, run_id = load_selected_model(checkpoint,selection,manifest)
    if not model.quantum:
        raise ValueError("Circuit sensitivity requires a quantum checkpoint")
    dataset = BRISCDataset(manifest,data_root,"validation",load_masks=False)
    angles, labels, original = [], [], []
    hook = model.projection.register_forward_hook(lambda _m,_i,value: angles.append(torch.pi*value.detach().tanh()))
    with torch.inference_mode():
        for batch in DataLoader(dataset,batch_size=4):
            original.append(model(batch["image"]).softmax(1))
            labels.extend(batch["label"].tolist())
    hook.remove()
    angles = torch.cat(angles)
    original = torch.cat(original).numpy()
    labels = np.asarray(labels)
    weights = model.representation.weights.detach()
    device = qml.device("default.qubit",wires=4,shots=None)
    @qml.qnode(device,interface="torch",diff_method="backprop")
    def probabilities(x,w):
        qml.AngleEmbedding(x,wires=range(4),rotation="Y")
        qml.StronglyEntanglingLayers(w,wires=range(4),ranges=[1,1])
        return qml.probs(wires=range(4))
    rows = []
    baseline = validation_metrics(labels,original)
    def record(name, seed, representation):
        with torch.inference_mode():
            probability = model.classifier(torch.as_tensor(representation,dtype=angles.dtype)).softmax(1).numpy()
        metrics = validation_metrics(labels,probability)
        rows.append({"condition": name,"replicate_seed": seed,"macro_f1": metrics["macro_f1"],
                     "macro_f1_minus_analytic": metrics["macro_f1"]-baseline["macro_f1"],
                     "mean_absolute_probability_change": float(np.abs(probability-original).mean()),
                     "prediction_change_fraction": float((probability.argmax(1)!=original.argmax(1)).mean())})
    with torch.inference_mode():
        analytic = model.representation(angles).numpy()
        record("analytic",0,analytic)
        basis = probabilities(angles,weights).numpy()
        for seed in (17,29,53):
            for shots in (128,1024,8192):
                record(f"shots_{shots}",seed,sampled_z_expectations(basis,shots,seed))
            for sigma in (.01,.05,.1):
                generator = torch.Generator().manual_seed(seed)
                noisy = weights + sigma*torch.randn(weights.shape,generator=generator)
                record(f"parameter_noise_sigma_{sigma}",seed,
                       torch.stack(model.representation.circuit(angles,noisy),dim=-1).to(angles).numpy())
    output.mkdir(parents=True)
    write_csv(output/"sensitivity.csv",rows)
    write_csv(output/"architecture_gradient_diagnostics.csv",architecture_gradients())
    write_json(output/"summary.json",{"run_id":run_id,"checkpoint_sha256":digest(checkpoint),
        "manifest_sha256":digest(manifest),"n_validation_images":len(dataset),"analytic_metrics":baseline,
        "sensitivity_sha256":digest(output/"sensitivity.csv"),
        "scope":"Post-study fixed-checkpoint inference sensitivity on validation; no noise-aware retraining. Joint finite-shot simulation is not hardware execution. Qubit/depth gradient diagnostics use initialization only and cannot establish trained architecture effects."})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","selection","manifest","data-root","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    evaluate_circuit(**vars(parser.parse_args()))


if __name__=="__main__":
    main()
