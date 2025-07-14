import numpy as np
import torch
from torch.utils.data import Dataset
from ..utils.VtkHelper import VtkHelper


class PointDataset(Dataset):
    def __init__(self,
                 point_clouds,
                 preprocessing=True,
                 augmentations=False):
        self.preprocessing = preprocessing
        self.augmentations = augmentations
        self.data = self._load_data(point_clouds)

    @staticmethod
    def normalize_point_cloud(points):
        centroid = np.mean(points, axis=0)
        points -= centroid
        furthest_distance = np.max(np.sqrt(np.sum(abs(points) ** 2, axis=-1)))
        points /= furthest_distance
        return points

    @staticmethod
    def _augment_point_cloud(points, jitter=True, rotation=True, scaling=True):
        if jitter:
            sigma, clip = 0.001, 0.005  # Example values
            points += np.clip(sigma * np.random.randn(*points.shape), -1 * clip, clip)

        if rotation:
            theta = np.random.uniform(0, np.pi * 2)
            rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                                        [np.sin(theta), np.cos(theta)]])
            points[:, [0, 1]] = points[:, [0, 1]].dot(rotation_matrix)  # Rotate around z-axis

        if scaling:
            scale = np.random.uniform(0.9, 1.1)  # Example values
            points *= scale

        return points

    def _load_data(self, point_clouds):
        data = []
        all_points = []
        for i, path in enumerate(point_clouds):
            points = VtkHelper.read_ply_vtk(path)
            data.append(points)
            all_points.append(points)

        if self.preprocessing or self.augmentations:
            for i in range(len(data)):
                if self.preprocessing:
                    data[i] = self.normalize_point_cloud(data[i])
                if self.augmentations:
                    data[i] = self._augment_point_cloud(data[i])

        return data

    def __getitem__(self, index):
        return torch.tensor(self.data[index], dtype=torch.float32)

    def __len__(self):
        return len(self.data)
