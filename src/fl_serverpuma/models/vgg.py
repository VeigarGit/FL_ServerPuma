# Responsabilidade: Define VGG para classificação e construção idêntica no servidor/cliente.
# Referência: TsingZ0/PFLlib, system/flcore/trainmodel/models.py (bloco VGG comentado).

import torch
from torch import nn
from torch.nn import functional as F


class VGG(nn.Module):
    """VGG com BatchNorm e cabeça 512->512->512->classes, sem pesos pré-treinados."""

    def __init__(self, variant="vgg11", in_channels=3, num_classes=10):
        super().__init__()
        depths = {
            "vgg": (1, 1, 2, 2, 2),
            "vgg11": (1, 1, 2, 2, 2),
            "vgg13": (2, 2, 2, 2, 2),
            "vgg16": (2, 2, 3, 3, 3),
            "vgg19": (2, 2, 4, 4, 4),
        }
        if variant not in depths:
            raise ValueError(f"Variante VGG inválida: {variant}")
        if in_channels < 1 or num_classes < 1:
            raise ValueError("in_channels e num_classes devem ser positivos")
        layers = []
        for channels, depth in zip((64, 128, 256, 512, 512), depths[variant]):
            for _ in range(depth):
                layers.extend([
                    nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ])
                in_channels = channels
            layers.append(nn.MaxPool2d(2, 2))
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(inplace=True),
            nn.Linear(512, 512), nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        # MNIST 28×28 precisa de padding antes das cinco reduções espaciais.
        if x.shape[-2] < 32 or x.shape[-1] < 32:
            x = F.pad(x, (0, max(0, 32 - x.shape[-1]), 0, max(0, 32 - x.shape[-2])))
        return self.classifier(torch.flatten(self.features(x), 1))


def build_vgg(variant, dataset):
    """Resolve canais/classes dos datasets de imagens suportados pelo fluxo CNN."""
    dimensions = {"MNIST": (1, 10), "Cifar10": (3, 10), "Cifar100": (3, 100)}
    if dataset not in dimensions:
        raise ValueError(f"Dataset não suportado pelo VGG: {dataset}")
    channels, classes = dimensions[dataset]
    return VGG(variant, channels, classes)
