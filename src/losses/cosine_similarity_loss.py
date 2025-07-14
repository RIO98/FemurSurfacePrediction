import torch.nn as nn
import torch.nn.functional as F


class CosineSimilarityLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super(CosineSimilarityLoss, self).__init__()
        self.reduction = reduction

    def forward(self, output, target):
        cosine_loss = 1 - F.cosine_similarity(output, target, dim=1)

        if self.reduction == 'sum':
            return cosine_loss.sum()
        elif self.reduction == 'mean':
            return cosine_loss.mean()
        elif self.reduction == 'none':
            return cosine_loss
        else:
            raise ValueError(f"Invalid reduction: {self.reduction}. Supported values are 'sum', 'mean', or 'none'.")
