import torch
import torch.nn as nn


class ThreatStudentModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 1536,
        hidden_dim: int = 1536,
        output_dim: int = 1536,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        self.fc6 = nn.Linear(hidden_dim, output_dim)

        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        self.skip1_proj = nn.Identity() if input_dim == hidden_dim else nn.Linear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Skip connection at layer 1.
        h1 = self.dropout(self.act(self.fc1(x)))
        h1 = h1 + self.skip1_proj(x)

        h2 = self.dropout(self.act(self.fc2(h1)))
        h3 = self.dropout(self.act(self.fc3(h2)))

        # Skip connection at layer 4.
        h4 = self.dropout(self.act(self.fc4(h3)))
        h4 = h4 + h3

        h5 = self.dropout(self.act(self.fc5(h4)))
        out = self.fc6(h5)
        return out
