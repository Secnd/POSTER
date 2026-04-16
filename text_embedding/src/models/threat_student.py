import torch
import torch.nn as nn


class ThreatStudentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1536, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 512)
        self.fc4 = nn.Linear(512, 1024)
        self.fc5 = nn.Linear(1024, 1536)
        self.fc6 = nn.Linear(1536, 1536)

        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        h1 = self.dropout(self.act(self.fc1(x)))
        h2 = self.dropout(self.act(self.fc2(h1)))
        h3 = self.dropout(self.act(self.fc3(h2)))

        h4 = self.dropout(self.act(self.fc4(h3))) + h2
        h5 = self.dropout(self.act(self.fc5(h4))) + h1

        return self.fc6(h5)