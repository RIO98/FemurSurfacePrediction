import numpy as np
from typing import List, Union


def calculate_z_score(data: Union[List, np.ndarray]) -> np.ndarray:
    if isinstance(data, list):
        data = np.array(data)

    mean = np.mean(data)
    std = np.std(data)

    z_scores = (data - mean) / std
    return z_scores


def normalize_pcd_into_unit_sphere(pc):
    n, c = pc.shape
    assert c == 3, "Only support 3D point cloud"
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    furthest_distance = np.max(np.sqrt(np.sum(abs(pc) ** 2, axis=-1)))
    pc = pc / furthest_distance
    return pc, centroid, furthest_distance


def denormalize_pcd_from_unit_sphere(pc, centroid, furthest_distance):
    return pc * furthest_distance + centroid


class SDFNormalizer:
    def __init__(self):
        self._sdf = None
        self._mean = None
        self._std = None

    @property
    def sdf(self):
        return self._sdf

    @property
    def mean(self):
        return self._mean

    @property
    def std(self):
        return self._std

    def fit(self, sdf):
        assert self._mean is None and self._std is None, "The SDF has already been normalized"
        self._sdf = sdf.copy()
        self._mean = np.mean(self._sdf)
        self._std = np.std(self._sdf)
        self._sdf = None

    def fit_normalize(self, sdf):
        assert self._mean is None and self._std is None, "The SDF has already been normalized"
        self._sdf = sdf.copy()
        self._mean = np.mean(self._sdf)
        self._std = np.std(self._sdf)
        self._sdf = (self._sdf - self._mean) / self._std

        return self._sdf

    def normalize(self, new_sdf):
        assert self._mean is not None and self._std is not None, "The SDF has not been normalized yet"
        new_sdf = new_sdf.copy()
        new_sdf = (new_sdf - self._mean) / self._std

        return new_sdf

    def denormalize(self, new_sdf):
        assert self._mean is not None and self._std is not None, "The SDF has not been normalized yet"
        new_sdf = new_sdf.copy()
        new_sdf = new_sdf * self._std + self._mean

        return new_sdf


class PointCloudNormalizer:
    def __init__(self):
        self._points = None
        self._centroid = None
        self._scale = None

    @property
    def points(self):
        return self._points

    @property
    def centroid(self):
        return self._centroid

    @property
    def scale(self):
        return self._scale

    @staticmethod
    def _input_check(points):
        assert isinstance(points, np.ndarray), "points should be a numpy array"
        assert points.ndim == 2 and points.shape[1] == 3, \
            "points should be a numpy array with shape Nx3"

    def fit(self, points):
        assert self._centroid is None and self._scale is None, \
            "The point cloud has already been normalized"
        self._input_check(points)
        self._points = points.copy()

        self._centroid = np.mean(self._points, axis=0)
        self._points -= self._centroid
        self._scale = np.max(np.sqrt(np.sum(abs(self._points) ** 2, axis=-1)))

    def fit_normalize(self, points):
        assert self._centroid is None and self._scale is None, \
            "The point cloud has already been normalized"
        self._input_check(points)
        self._points = points.copy()

        self._centroid = np.mean(self._points, axis=0)
        self._points -= self._centroid
        self._scale = np.max(np.sqrt(np.sum(abs(self._points) ** 2, axis=-1)))
        self._points /= self._scale

        return self._points

    def normalize(self, new_points):
        assert self._centroid is not None and self._scale is not None, \
            "The point cloud has not been normalized yet"
        self._input_check(new_points)
        new_points = new_points.copy()

        new_points -= self._centroid
        new_points /= self._scale

        return new_points

    def denormalize(self, new_points):
        assert self._centroid is not None and self._scale is not None, \
            "The point cloud has not been normalized yet"
        self._input_check(new_points)
        new_points = new_points.copy()

        new_points *= self._scale
        new_points += self._centroid

        return new_points
