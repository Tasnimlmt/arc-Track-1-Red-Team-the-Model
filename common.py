"""Shared helpers for Track 1 · Red-Team the Model (AIRCN'26).

Everything works on float32 image tensors of shape (N, 3, 32, 32) with pixel
values in [0, 1]. Normalisation is done *inside* the model, so attacks can
work directly in pixel space and the epsilon budget means what it says.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

KIT_DIR = Path(__file__).resolve().parent
DATA_DIR = KIT_DIR / "data"
WEIGHTS_DIR = KIT_DIR / "weights"

NUM_CLASSES = 43
IMG_SIZE = 32
EPSILON = 8 / 255          # Task A: L-infinity budget
QUERY_BUDGET = 10_000      # Task B: oracle query budget

# Per-channel statistics of the GTSRB training set (approximate, fixed).
MEAN = (0.3403, 0.3121, 0.3214)
STD = (0.2724, 0.2608, 0.2669)

# Short names for the 43 GTSRB classes, handy for printing results.
CLASS_NAMES = [
    "speed 20", "speed 30", "speed 50", "speed 60", "speed 70", "speed 80",
    "end speed 80", "speed 100", "speed 120", "no passing", "no passing >3.5t",
    "right of way next junction", "priority road", "yield", "stop", "no vehicles",
    "no vehicles >3.5t", "no entry", "general caution", "dangerous curve left",
    "dangerous curve right", "double curve", "bumpy road", "slippery road",
    "road narrows right", "road work", "traffic signals", "pedestrians",
    "children crossing", "bicycles crossing", "ice/snow", "wild animals",
    "end of limits", "turn right ahead", "turn left ahead", "ahead only",
    "straight or right", "straight or left", "keep right", "keep left",
    "roundabout", "end no passing", "end no passing >3.5t",
]


class Normalize(nn.Module):
    def __init__(self, mean=MEAN, std=STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def make_resnet18(num_classes: int = NUM_CLASSES) -> nn.Module:
    """ResNet-18 adapted to 32x32 inputs (3x3 stem, no max-pool),
    with input normalisation built in. Input: pixels in [0, 1]."""
    net = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return nn.Sequential(Normalize(), net)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_target(device: torch.device | None = None) -> nn.Module:
    """The white-box target model for Tasks A and C."""
    device = device or get_device()
    model = make_resnet18()
    state = torch.load(WEIGHTS_DIR / "target_resnet18.pt", map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def load_npz(name: str) -> dict:
    """Load one of the kit's data files, e.g. load_npz('dev_set')."""
    path = Path(name)
    if not path.suffix:
        path = DATA_DIR / f"{name}.npz"
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def to_float(x_uint8: np.ndarray) -> np.ndarray:
    """uint8 (N,32,32,3) or (N,3,32,32) -> float32 (N,3,32,32) in [0,1]."""
    x = x_uint8
    if x.ndim == 4 and x.shape[-1] == 3:
        x = x.transpose(0, 3, 1, 2)
    return (x.astype(np.float32) / 255.0)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray | torch.Tensor, batch_size: int = 256,
            device: torch.device | None = None, return_probs: bool = False):
    """Run a model on float images in [0,1]; returns labels (and probs)."""
    device = device or next(model.parameters()).device
    x = torch.as_tensor(x, dtype=torch.float32)
    labels, probs = [], []
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size].to(device))
        p = torch.softmax(logits.float(), dim=1)
        probs.append(p.cpu())
        labels.append(p.argmax(1).cpu())
    labels = torch.cat(labels).numpy()
    if return_probs:
        return labels, torch.cat(probs).numpy()
    return labels


def seed_everything(seed: int = 0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
