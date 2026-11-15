# src/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss: down-weights easy examples so training focuses on hard ones.

    weight: optional per-class weights (rarer classes count more).
    """

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits, target):
        log_p = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        loss = -((1 - log_pt.exp()) ** self.gamma) * log_pt
        if self.weight is not None:
            w = self.weight[target]
            return (w * loss).sum() / w.sum()
        return loss.mean()


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., 2020), one view per sample.

    Pulls embeddings of the same class together and pushes other classes apart.
    """

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z, labels):
        z = F.normalize(z, dim=1)
        sim = z @ z.T / self.temperature
        n = z.size(0)
        self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(self_mask, -1e9)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

        positives = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask
        n_pos = positives.sum(dim=1)
        has_pos = n_pos > 0
        if not has_pos.any():
            return z.sum() * 0.0
        mean_log_pos = (log_prob * positives).sum(dim=1)[has_pos] / n_pos[has_pos]
        return -mean_log_pos.mean()