from pathlib import Path

import torch
import torch.nn as nn

# increase when the preprocessing of the networks' input changes - weights trained before that are rejected
WEIGHTS_VERSION = 3


class EdgeMatchNet(nn.Module):
    """
    CNN judging how well two edges fit each other (6 channels: RGB of band A + RGB of band B).

    The bands are put side by side, like they would lie in the document (A on the left, B on the right, the seam in the
    middle), so the network sees if the content goes through the seam. Returns logits [not neighbours, neighbours] of
    shape (B, 2).
    """

    def __init__(self) -> None:
        super().__init__()

        def block(inputs, outputs, stride):
            return [nn.Conv2d(inputs, outputs, kernel_size=3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)]

        self.features = nn.Sequential(
            *block(3, 24, 1), *block(24, 32, 2), *block(32, 48, 1), *block(48, 64, 2), *block(64, 96, 2),
            *block(96, 128, (2, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(128 * 4 * 2, 128), nn.ReLU(inplace=True), nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = 1.0 - torch.cat([x[:, :3], x[:, 3:]], dim=3)  # the seam in the middle, ink = 1
        x = self.features(x)
        # mean and maximum along the edge, 4 positions are left across it (side A / seam / side B)
        return self.classifier(torch.cat([x.mean(dim=2).flatten(1), x.amax(dim=2).flatten(1)], dim=1))


def load_edge_model(path: Path, device: str = "cpu") -> EdgeMatchNet:
    """Loads the trained network, ready for use. Raises ValueError if the weights are from an older version."""
    state = torch.load(path, map_location=device)
    if not isinstance(state, dict) or state.get("version") != WEIGHTS_VERSION:
        raise ValueError("the weights come from an older version of training - run src/train_nn.py again")
    model = EdgeMatchNet()
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval()


def default_device() -> str:
    """The graphics card, if there is one that can be used."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
