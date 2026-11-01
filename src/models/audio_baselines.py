# src/models/audio_baselines.py
import torch.nn as nn


class ASTHead(nn.Module):
    """Classifier on top of frozen AST pooled features (768-d).

    hidden > 0 gives a two-layer MLP; hidden = 0 gives a linear probe.
    """

    def __init__(self, n_classes, in_dim=768, hidden=256, dropout=0.3):
        super().__init__()
        if hidden > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, n_classes),
            )
        else:
            self.net = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.net(x)