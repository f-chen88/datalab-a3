from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.preact_resnet import PreActResNet18


class Net(nn.Module):
    model_file = "models/default_model.pth"

    def __init__(self):
        super().__init__()
        self.network = PreActResNet18(num_classes=10)

    def forward(self, x):
        return F.log_softmax(self.network(x), dim=1)

    def save(self, model_file):
        path = Path(model_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, model_file):
        try:
            state = torch.load(model_file, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(model_file, map_location="cpu")
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        self.load_state_dict(state, strict=True)

    def load_for_testing(self, project_dir="./"):
        self.load(Path(project_dir) / self.model_file)