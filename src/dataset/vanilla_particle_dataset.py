import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .data_utils import read_particles, ParticleData
from ..utils import multiprocess_agent

_PATIENT_DATA_KEYS = ["pid", "age", "sex", "side", "height", "weight", "kl",
                      "crowe", "disease_cat", "vertex_id", "aff_state"]


def disease_collate_fn(batch):
    if len(batch) == 1:
        return batch[0]
    batch_x = {key: [] for key in batch[0][0].keys()}  # batch[0][0].keys() == _PATIENT_DATA_KEYS
    batch_y = []

    for x, y in batch:
        for key in batch_x.keys():
            batch_x[key].append(x[key])
        batch_y.append(y)

    for key in batch_x.keys():
        batch_x[key] = torch.cat(batch_x[key], dim=0)  # batch_size * n_vertex x 1
    batch_y = torch.cat(batch_y, dim=0)  # batch_size * n_vertex x 3

    return batch_x, batch_y


class VanillaParticleDataset(Dataset):
    def __init__(self,
                 info_lists,
                 info_df=None,
                 normalizer=None,
                 augmentor=None,
                 mode="train",
                 inner_shuffle=False,
                 debug=False):

        self._mode = mode
        self._normalizer = normalizer
        self._augmentor = augmentor
        self._info_df = info_df
        self._shapes = []
        self._center = {}
        self._scale = {}
        self._inner_shuffle = inner_shuffle
        self._debug = debug

        self._load_data(info_lists)

    @property
    def mode(self):
        return self._mode

    @property
    def normalization_scale(self):
        return self._scale

    @property
    def normalization_center(self):
        return self._center

    @staticmethod
    def _load_worker(info, df, distributions, mode, normalizer, debug):
        assert mode in ["train", "val", "test"], f"Invalid mode received! {mode}"

        name = info["name"]
        particles = read_particles(info["particle_path"])  # N x 3

        # Normalization
        if normalizer is not None:
            particles, center, scale = normalizer(particles)
        else:
            center, scale = None, None

        # Z-score normalization
        age = (info["age"] - distributions["age"][0]) / distributions["age"][1]
        height = (info["height"] - distributions["height"][0]) / distributions["height"][1]
        weight = (info["weight"] - distributions["weight"][0]) / distributions["weight"][1]

        side = info["side"]
        kl = info["kl"]
        crowe = info["crowe"]
        aff_state = info["aff_state"]
        if aff_state == 0:
            disease_cat = 0
        else:
            disease_cat = info["disease_cat"]

        if mode == "test" and not debug:
            kl = df["KL_Affected"]
            crowe = df["Crowe_Affected"]
            side = 0 if side == 1 else 1
            assert aff_state == 0, f"Input {name} should be unaffected"
            aff_state = 1
            disease_cat = info["disease_cat"]

            print(f"change testing data {name}")

        shape = ParticleData(
            pid=info["pid"],
            age=age,
            sex=info["sex"],
            side=side,
            height=height,
            weight=weight,
            kl=kl,
            crowe=crowe,
            disease_cat=disease_cat,
            aff_state=aff_state,
            particle=particles,
        )

        return shape, {name: center}, {name: scale}

    def _load_data(self, info_lists):
        info_list = [ele for sublist in info_lists for ele in sublist]
        print(f"Loading {len(info_list)} objects from {len(info_lists)} lists")

        # Normalize age, height, and weight
        ages, heights, weights = [], [], []
        for info in info_list:
            ages.append(info["age"])
            heights.append(info["height"])
            weights.append(info["weight"])

        age_mean, age_std = np.mean(ages), np.std(ages)
        height_mean, height_std = np.mean(heights), np.std(heights)
        weight_mean, weight_std = np.mean(weights), np.std(weights)

        distributions = {
            "age": (age_mean, age_std),
            "height": (height_mean, height_std),
            "weight": (weight_mean, weight_std)
        }

        args = []
        for info in info_list:
            name = info["name"]
            tmp_df = self._info_df.loc[name]
            args.append([info, tmp_df, distributions, self._mode, self._normalizer, self._debug])

        outputs = multiprocess_agent(self._load_worker, args, n_workers=4, show_progress=True)

        for shape, center_dict, scale_dict in outputs:
            self._shapes.append(shape)
            self._center.update(center_dict)
            self._scale.update(scale_dict)

        del outputs

    def __getitem__(self, index):
        shape = self._shapes[index]
        particles = shape.particle
        n_vertex = particles.shape[0]

        if self._inner_shuffle:
            # Shuffle index and particles
            indices = list(range(n_vertex))
            random.shuffle(indices)
            particles = particles[indices]
        else:
            indices = list(range(n_vertex))

        x = {
            "pid": torch.tensor([shape.pid] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "age": torch.tensor([shape.age] * n_vertex, dtype=torch.float64).unsqueeze(-1),
            "sex": torch.tensor([shape.sex] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "side": torch.tensor([shape.side] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "height": torch.tensor([shape.height] * n_vertex, dtype=torch.float64).unsqueeze(-1),
            "weight": torch.tensor([shape.weight] * n_vertex, dtype=torch.float64).unsqueeze(-1),
            "aff_state": torch.tensor([shape.aff_state] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "kl": torch.tensor([shape.kl] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "crowe": torch.tensor([shape.crowe] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "disease_cat": torch.tensor([shape.disease_cat] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "vertex_id": torch.tensor(indices, dtype=torch.long).unsqueeze(-1),
        }  # n x 1

        if self._mode == "test":
            return x

        return x, torch.tensor(particles, dtype=torch.float64)

    def __len__(self):
        return len(self._shapes)
