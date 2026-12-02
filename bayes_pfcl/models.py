"""Shared classifiers with one unmasked output per global class."""
from contextlib import contextmanager
from math import prod

from torch import nn


def build_model(input_shape, num_classes, name="auto"):
    shape = tuple(input_shape)
    if name == "auto":
        name = "resnet18" if len(shape) == 3 else "mlp"
    if name == "mlp":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(prod(shape), 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )
    if len(shape) != 3:
        raise ValueError(f"{name} expects a C x H x W image, got {shape}")
    if name == "cnn":
        return nn.Sequential(
            nn.Conv2d(shape[0], 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(32, num_classes),
        )
    if name == "resnet18":
        from torchvision.models import resnet18

        model = resnet18(weights=None, num_classes=num_classes)
        # Preserve spatial resolution for the paper's 28–64 pixel images.
        model.conv1 = nn.Conv2d(shape[0], 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model
    raise ValueError(f"Unknown classifier: {name}")


@contextmanager
def evaluation_mode(*models):
    modes = [model.training for model in models]
    try:
        for model in models:
            model.eval()
        yield
    finally:
        for model, mode in zip(models, modes):
            model.train(mode)
