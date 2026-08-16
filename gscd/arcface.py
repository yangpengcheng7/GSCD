import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """ArcFace angular margin classification head.

    Replaces the standard MLP + NLL loss in CLPLS. Embeddings and class
    centers are L2-normalized and classification is done via cosine
    similarity with an additive angular margin *m* and scale factor *s*.
    """

    def __init__(self, in_features: int, n_classes: int,
                 s: float = 16.0, m: float = 0.3):
        super().__init__()
        self.s = s
        self.m = m
        self.W = nn.Parameter(torch.empty(n_classes, in_features))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=1)
        W_norm = F.normalize(self.W, p=2, dim=1)

        cosine = (x_norm @ W_norm.T).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cosine)

        target_logits = torch.cos(
            theta[torch.arange(len(labels), device=labels.device), labels]
            + self.m)

        one_hot = F.one_hot(labels, cosine.shape[1]).float()
        logits = cosine * (1 - one_hot) + target_logits.unsqueeze(1) * one_hot
        return F.cross_entropy(logits * self.s, labels)
