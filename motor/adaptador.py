"""Red residual del adaptador. PyTorch se carga solo al usar el modelo."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualAdapter(nn.Module):
    """Adaptador ligero residual sobre embeddings L2-normalizados de Mistral 1B (1024-d)."""

    def __init__(self, dim=1024, hidden=256, dropout=0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.alpha = nn.Parameter(torch.tensor(0.25))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        delta = self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))
        out = x + torch.clamp(self.alpha, 0.0, 0.85) * delta
        return F.normalize(out, p=2, dim=-1)
