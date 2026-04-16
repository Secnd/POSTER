import torch
import torch.nn as nn


class CleanHead(nn.Module):
    def __init__(self, input_dim: int = 1536, hidden_dim: int = 1024, output_dim: int = 1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
