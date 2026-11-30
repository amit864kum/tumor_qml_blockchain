"""Supplementary baselines and matched qubit/depth models, outside the frozen study."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .models import BACKBONES, ResNetM1


HEADS = ("matched_classical", "quantum", "larger_mlp", "global_linear")


@dataclass(frozen=True)
class ModelSpec:
    backbone: str = "resnet50"
    head: str = "matched_classical"
    wires: int = 4
    layers: int = 2
    hidden: int = 16

    def __post_init__(self):
        if self.backbone not in BACKBONES or self.head not in HEADS:
            raise ValueError("Unknown supplementary architecture")
        if (type(self.wires) is not int or type(self.layers) is not int
                or self.wires not in (2, 4, 6) or self.layers not in (1, 2, 4)):
            raise ValueError("Supported qubit/depth grid is 2/4/6 wires and 1/2/4 layers")
        if type(self.hidden) is not int or self.hidden < 1:
            raise ValueError("MLP width must be a positive integer")
        if self.head in ("global_linear", "larger_mlp") and self.layers != 2:
            raise ValueError("Circuit depth is not a variable for the non-circuit baselines")
        if self.head == "global_linear" and self.wires != 4:
            raise ValueError("The pooling baseline uses the canonical specification, without a qubit axis")
        if self.head != "larger_mlp" and self.hidden != 16:
            raise ValueError("Hidden width is configurable only for the larger MLP")

    def to_dict(self):
        return asdict(self)

    @property
    def tag(self):
        return f"{self.backbone}_{self.head}_w{self.wires}_d{self.layers}_h{self.hidden}"


class ConfigurableQuantumRepresentation(nn.Module):
    def __init__(self, wires, layers):
        super().__init__()
        import pennylane as qml

        self.version = qml.__version__
        self.weights = nn.Parameter(torch.empty(layers, wires, 3).uniform_(-.1, .1))
        device = qml.device("default.qubit", wires=wires, shots=None)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(angles, weights):
            qml.AngleEmbedding(angles, wires=range(wires), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(wires), ranges=[1] * layers)
            return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(wires))

        self.circuit = circuit

    def forward(self, angles):
        values = self.circuit(angles.cpu(), self.weights.cpu())
        return torch.stack(values, dim=-1).to(angles)


class BudgetMatchedRepresentation(nn.Module):
    """Deterministic classical feature bank with exactly the circuit's parameter budget.

    Bias, affine, then sinusoidal features receive trainable scalar coefficients.
    Matching parameter count is not a claim of equal expressive power.
    """

    def __init__(self, dimensions, budget):
        super().__init__()
        self.dimensions = dimensions
        self.coefficients = nn.Parameter(torch.empty(budget).uniform_(-.1, .1))

    def forward(self, angles):
        outputs = []
        for output in range(self.dimensions):
            terms = []
            for index in range(output, self.coefficients.numel(), self.dimensions):
                group = index // self.dimensions
                if group == 0:
                    feature = torch.ones_like(angles[..., 0])
                elif group <= self.dimensions:
                    feature = angles[..., (group - 1 + output) % self.dimensions]
                else:
                    order = group - self.dimensions - 1
                    frequency = order // (2 * self.dimensions) + 1
                    source = (order // 2 + output) % self.dimensions
                    value = frequency * angles[..., source]
                    feature = value.sin() if order % 2 == 0 else value.cos()
                terms.append(self.coefficients[index] * feature)
            outputs.append(torch.stack(terms, dim=-1).sum(-1))
        return torch.stack(outputs, dim=-1).tanh()


class SupplementaryClassifier(ResNetM1):
    """Shared CNN/attention design with explicit supplementary architecture metadata."""

    def __init__(self, spec, *, pretrained):
        nn.Module.__init__(self)
        # Construct the same base before replacing the heads so shared initialization
        # consumes the same RNG sequence for paired classical/quantum architectures.
        base = ResNetM1(pretrained=pretrained, backbone=spec.backbone, quantum=False)
        self.encoder = base.encoder
        self.pretrained_weights = base.pretrained_weights
        self.quantum = spec.head == "quantum"
        self.spec = spec
        channels = base.attention.in_channels
        if spec.head == "global_linear":
            self.classifier = nn.Linear(channels, 4)
            return
        self.attention = base.attention
        self.projection = base.projection if spec.wires == 4 else nn.Linear(channels * 2 + 1, spec.wires)
        # Initialize the common readout before head-specific RNG consumption.
        self.classifier = base.classifier if spec.wires == 4 else nn.Linear(spec.wires, 4)
        if self.quantum:
            self.representation = ConfigurableQuantumRepresentation(spec.wires, spec.layers)
        elif spec.head == "larger_mlp":
            self.representation = nn.Sequential(nn.Linear(spec.wires, spec.hidden), nn.Tanh(),
                                                nn.Linear(spec.hidden, spec.wires), nn.Tanh())
        elif spec.wires == 4 and spec.layers == 2:
            self.representation = base.representation
            self.diagonal = base.diagonal
        else:
            self.representation = BudgetMatchedRepresentation(spec.wires, 3 * spec.wires * spec.layers)

    def forward(self, images):
        if self.spec.head == "global_linear":
            return self.classifier(self.encoder(images).mean((-2, -1)))
        return self.forward_with_attention(images)[0]

    def forward_with_attention(self, images):
        if self.spec.head == "global_linear":
            raise ValueError("The global pooling baseline has no attention or mask objective")
        features = self.encoder(images)
        attention_logits = self.attention(features)
        attention = attention_logits.sigmoid()
        weighted = (features * attention).sum((-2, -1)) / (attention.sum((-2, -1)) + 1e-6)
        pooled = torch.cat((features.mean((-2, -1)), weighted, attention.mean((-2, -1))), 1)
        angles = math.pi * self.projection(pooled).tanh()
        representation = self.representation(angles)
        if hasattr(self, "diagonal"):
            representation = (representation + self.diagonal * angles).tanh()
        return self.classifier(representation), attention_logits, representation


def build_model(spec, *, pretrained=False):
    if isinstance(spec, dict):
        spec = ModelSpec(**spec)
    return SupplementaryClassifier(spec, pretrained=pretrained)
