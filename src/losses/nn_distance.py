import numpy as np
import torch
from scipy.spatial import cKDTree


def nn_distance(pc1, pc2):
    """Compute squared nearest-neighbor distances between two batched point clouds.

    Args:
        pc1: Float tensor of shape (B, N, C).
        pc2: Float tensor of shape (B, M, C).

    Returns:
        Tuple (dist1, idx1, dist2, idx2) with squared L2 distances and indices.
    """
    # Use GEMM expansion to avoid allocating a (B, N, M, C) intermediate tensor.
    pc1_sq = (pc1 ** 2).sum(dim=-1, keepdim=True)
    pc2_sq = (pc2 ** 2).sum(dim=-1).unsqueeze(1)
    pc_dist = (pc1_sq + pc2_sq - 2.0 * torch.bmm(pc1, pc2.transpose(1, 2))).clamp_min(0.0)
    dist1, idx1 = pc_dist.min(dim=2)
    dist2, idx2 = pc_dist.min(dim=1)
    return dist1, idx1, dist2, idx2


def nn_distance_np(pc1, pc2):
    """Compute squared nearest-neighbor distances between batched NumPy point clouds.

    Args:
        pc1: Float array of shape (B, N, C).
        pc2: Float array of shape (B, M, C).

    Returns:
        Tuple (dist1, idx1, dist2, idx2) with squared L2 distances and indices.
    """
    batch_size, n_pts, _ = pc1.shape
    m_pts = pc2.shape[1]
    dist1 = np.empty((batch_size, n_pts), dtype=pc1.dtype)
    idx1 = np.empty((batch_size, n_pts), dtype=np.int64)
    dist2 = np.empty((batch_size, m_pts), dtype=pc2.dtype)
    idx2 = np.empty((batch_size, m_pts), dtype=np.int64)

    for b in range(batch_size):
        tree1 = cKDTree(pc1[b])
        tree2 = cKDTree(pc2[b])
        d1, i1 = tree2.query(pc1[b], k=1, workers=-1)
        d2, i2 = tree1.query(pc2[b], k=1, workers=-1)
        dist1[b] = d1 ** 2
        idx1[b] = i1
        dist2[b] = d2 ** 2
        idx2[b] = i2

    return dist1, idx1, dist2, idx2
