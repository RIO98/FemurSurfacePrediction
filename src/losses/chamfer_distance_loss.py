import torch
import numpy as np

from .nn_distance import nn_distance, nn_distance_np


def chamfer_distance(pc1, pc2):
    dist1, _, dist2, _ = nn_distance(pc1, pc2)
    return torch.mean(dist1) + torch.mean(dist2)


def chamfer_distance_np(pc1, pc2):
    dist1, _, dist2, _ = nn_distance_np(pc1, pc2)
    return np.mean(dist1) + np.mean(dist2)
