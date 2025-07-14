import numpy as np
from sklearn.preprocessing import StandardScaler


# class PointCloudNormalizer:
#     def __init__(self):
#         self.scaler = StandardScaler()
# 
#     @staticmethod
#     def _input_check(points):
#         assert isinstance(points, np.ndarray), "points should be a numpy array"
#         assert points.ndim == 2 and points.shape[1] == 3, \
#             "points should be a numpy array with shape Nx3"
# 
#     def fit_normalize(self, points):
#         self._input_check(points)
#         normalized_points = self.scaler.fit_transform(points)
#         return normalized_points
# 
#     def normalize(self, new_points):
#         self._input_check(new_points)
#         normalized_points = self.scaler.transform(new_points)
#         return normalized_points
# 
#     def denormalize(self, normalized_points):
#         self._input_check(normalized_points)
#         original_points = self.scaler.inverse_transform(normalized_points)
#         return original_points
    

class PointCloudNormalizer:
    def __init__(self):
        self.points = None
        self.centroid = None
        self.furthest_distance = None

    @staticmethod
    def _input_check(points):
        assert isinstance(points, np.ndarray), "points should be a numpy array"
        assert points.ndim == 2 and points.shape[1] == 3, \
            "points should be a numpy array with shape Nx3"

    def fit_normalize(self, points):
        assert self.centroid is None and self.furthest_distance is None, \
            "The point cloud has already been normalized"

        self.points = points.copy()

        self.centroid = np.mean(self.points, axis=0)
        self.points -= self.centroid
        self.furthest_distance = np.max(np.sqrt(np.sum(abs(self.points) ** 2, axis=-1)))
        self.points /= self.furthest_distance

        return self.points

    def normalize(self, new_points):
        assert self.centroid is not None and self.furthest_distance is not None, \
            "The point cloud has not been normalized yet"

        new_points -= self.centroid
        new_points /= self.furthest_distance

        return new_points

    def denormalize(self, new_points):
        assert self.centroid is not None and self.furthest_distance is not None, \
            "The point cloud has not been normalized yet"

        new_points *= self.furthest_distance
        new_points += self.centroid

        return new_points
