# src/models/audio_baselines.py
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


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


class ResNetBaseline(nn.Module):
    """ImageNet-pretrained ResNet-50 fine-tuned on log-Mel spectrograms.

    Input: [batch, 1, mel_bins, time_frames]. The single channel is repeated
    three times to match the ImageNet weights.
    """

    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.net = resnet50(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)

    def forward(self, x):
        return self.net(x.repeat(1, 3, 1, 1))