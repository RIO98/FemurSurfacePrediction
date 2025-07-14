import numpy as np


def nn_distance(pc1, pc2):
    '''
    Input:
        pc1: float PyTorch tensor in shape (B,N,C) the first point cloud
        pc2: float PyTorch tensor in shape (B,M,C) the second point cloud
    Output:
        dist1: float PyTorch tensor in shape (B,N) distance from first to second
        idx1: int PyTorch tensor in shape (B,N) nearest neighbor from first to second
        dist2: float PyTorch tensor in shape (B,M) distance from second to first
        idx2: int PyTorch tensor in shape (B,M) nearest neighbor from second to first
    '''
    B, N, _ = pc1.shape
    _, M, _ = pc2.shape
    pc1_expand_tile = pc1.unsqueeze(2).expand(-1, -1, M, -1)
    pc2_expand_tile = pc2.unsqueeze(1).expand(-1, N, -1, -1)
    pc_diff = pc1_expand_tile - pc2_expand_tile
    pc_dist = (pc_diff ** 2).sum(dim=-1)
    dist1, idx1 = pc_dist.min(dim=2)
    dist2, idx2 = pc_dist.min(dim=1)
    return dist1, idx1, dist2, idx2


def nn_distance_np(pc1, pc2):
    """
    Input:
        pc1: float NumPy array in shape (B,N,C) the first point cloud
        pc2: float NumPy array in shape (B,M,C) the second point cloud
    Output:
        dist1: float NumPy array in shape (B,N) distance from first to second
        idx1: int NumPy array in shape (B,N) nearest neighbor from first to second
        dist2: float NumPy array in shape (B,M) distance from second to first
        idx2: int NumPy array in shape (B,M) nearest neighbor from second to first
    """
    B, N, _ = pc1.shape
    _, M, _ = pc2.shape
    pc1_expand_tile = np.tile(pc1[:, :, np.newaxis, :], (1, 1, M, 1))
    pc2_expand_tile = np.tile(pc2[:, np.newaxis, :, :], (1, N, 1, 1))
    pc_diff = pc1_expand_tile - pc2_expand_tile
    pc_dist = (pc_diff ** 2).sum(axis=-1)
    dist1 = np.min(pc_dist, axis=2)
    idx1 = np.argmin(pc_dist, axis=2)
    dist2 = np.min(pc_dist, axis=1)
    idx2 = np.argmin(pc_dist, axis=1)
    return dist1, idx1, dist2, idx2
