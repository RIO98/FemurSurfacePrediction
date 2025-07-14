# import torch.nn as nn
# from cosine_similarity_loss import cosine_similarity_loss
#
#
# class CombinedLoss(nn.Module):
#     def __init__(self, huber_reduction='mean', cosine_reduction='mean', alpha=1.0):
#         super(CombinedLoss, self).__init__()
#         self.huber_loss_fn = nn.HuberLoss(reduction=huber_reduction)
#         self.cosine_reduction = cosine_reduction
#         self.alpha = alpha
#
#         self.huber_loss_val = 0
#         self.cosine_loss_val = 0
#
#     def forward(self, output, target):
#         self.huber_loss_val = self.huber_loss_fn(output, target)
#         self.cosine_loss_val = cosine_similarity_loss(output, target, reduction=self.cosine_reduction)
#
#         combined_loss = self.huber_loss_val + self.alpha * self.cosine_loss_val
#         return combined_loss
