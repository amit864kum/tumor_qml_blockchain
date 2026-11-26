"""Spatial CNN features with matched classical and quantum heads."""

import math

import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights, MobileNet_V2_Weights, ResNet50_Weights,
    efficientnet_b0, mobilenet_v2, resnet50,
)


BACKBONES = ("resnet50", "efficientnet_b0", "mobilenet_v2")


class QuantumRepresentation(nn.Module):
    def __init__(self):
        super().__init__()
        import pennylane as qml

        self.version = qml.__version__
        self.weights = nn.Parameter(torch.empty(2, 4, 3).uniform_(-0.1, 0.1))
        wires = range(4)
        device = qml.device("default.qubit", wires=wires, shots=None)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(angles, weights):
            qml.AngleEmbedding(angles, wires=wires, rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=wires, ranges=[1, 1])
            return tuple(qml.expval(qml.PauliZ(wire)) for wire in wires)

        self.circuit = circuit

    def forward(self, angles):
        # Keep the analytic simulator on CPU while preserving autograd through
        # the transfers when the rest of the model runs on a GPU.
        expectations = self.circuit(angles.cpu(), self.weights.cpu())
        return torch.stack(expectations, dim=-1).to(angles)


class ResNetM1(nn.Module):
    def __init__(self, *, pretrained: bool, quantum: bool = False, backbone="resnet50"):
        super().__init__()
        if backbone == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            encoder = resnet50(weights=weights)
            self.encoder = nn.Sequential(*list(encoder.children())[:-2])
            channels = 2048
        elif backbone == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.encoder = efficientnet_b0(weights=weights).features
            channels = 1280
        elif backbone == "mobilenet_v2":
            weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
            self.encoder = mobilenet_v2(weights=weights).features
            channels = 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.pretrained_weights = weights.name if weights else None
        self.attention = nn.Conv2d(channels, 1, kernel_size=1)
        self.projection = nn.Linear(channels * 2 + 1, 4)
        self.quantum = quantum
        if quantum:
            self.representation = QuantumRepresentation()
        else:
            self.representation = nn.Linear(4, 4)
            self.diagonal = nn.Parameter(torch.zeros(4))
        self.classifier = nn.Linear(4, 4)

    def train_stage(self, *, fine_tune: bool):
        self.train()
        self.encoder.requires_grad_(False).eval()
        if fine_tune:
            self.encoder[-1].requires_grad_(True).train()

    def forward(self, images):
        logits, _, _ = self.forward_with_attention(images)
        return logits

    def forward_with_attention(self, images):
        features = self.encoder(images)
        attention_logits = self.attention(features)
        attention = attention_logits.sigmoid()
        weighted = (features * attention).sum((-2, -1)) / (
            attention.sum((-2, -1)) + 1e-6
        )
        pooled = torch.cat(
            (features.mean((-2, -1)), weighted, attention.mean((-2, -1))), dim=1
        )
        angles = math.pi * self.projection(pooled).tanh()
        representation = self.representation(angles)
        if not self.quantum:
            representation = (representation + self.diagonal * angles).tanh()
        return self.classifier(representation), attention_logits, representation
