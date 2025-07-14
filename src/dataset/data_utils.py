import numpy as np

from dataclasses import dataclass
from typing import Optional


def read_particles(file_path):
    """
    Read coordinates from a file and return them as a numpy array.
    """
    with open(file_path, 'r') as file:
        data = file.readlines()

    coordinates = [list(map(float, line.strip().split())) for line in data]

    return np.array(coordinates)


def read_sdf(file_path):
    """
    Read SDF values from a file and return them as a numpy array.
    """
    return np.load(file_path)


@dataclass
class ParticleData:
    pid: int
    age: int
    sex: int
    side: int
    height: float
    weight: float
    kl: int
    crowe: int
    disease_cat: int
    aff_state: int
    particle: np.ndarray


@dataclass
class SimplifiedParticleData:
    pid: int
    age: int
    sex: int
    side: int
    kl: int
    crowe: int
    disease_cat: int
    aff_state: int
    particle: np.ndarray


@dataclass
class SdfData:
    pid: int
    age: int
    sex: int
    side: int
    height: float
    weight: float
    kl: int
    crowe: int
    disease_cat: int
    aff_state: int
    sdf: Optional[float] = None
    sdf_path: Optional[str] = None

    def __post_init__(self):
        if self.sdf is None and self.sdf_path is None:
            raise ValueError("Either 'sdf' or 'sdf_path' must be provided.")
