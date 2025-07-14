import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .data_utils import read_particles, ParticleData
from ..utils import multiprocess_agent
from ..utils.ct_utils import disease_category_to_int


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


class PositionShapeDataset(Dataset):
    def __init__(self,
                 info_lists,
                 info_df=None,
                 normalizer=None,
                 augmentor=None,
                 distributions=None,
                 mode="train",
                 inner_shuffle=False,
                 n_vertex=8192,
                 diseased2healthy=False,
                 debug=False):

        if distributions is None:
            distributions = {}
        self._mode = mode
        self._normalizer = normalizer
        self._augmentor = augmentor
        self._info_df = info_df
        self._shapes = []
        self._distributions = distributions
        self._inner_shuffle = inner_shuffle
        self._n_vertex = n_vertex
        self._diseased2healthy = diseased2healthy
        self._debug = debug

        self._info_list = [ele for sublist in info_lists for ele in sublist]
        print(f"\nLoading {len(self._info_list)} objects from {len(info_lists)} lists")
        self._load_data()

    @property
    def mode(self):
        return self._mode

    @property
    def distributions(self):
        return self._distributions

    @property
    def num_shapes(self):
        return len(self._shapes)

    @property
    def debug(self):
        return self._shapes[1]

    @staticmethod
    def _load_worker(info, df, distributions, mode, debug):
        assert mode in ["train", "val", "test"], f"Invalid mode received! {mode}"

        name = info["name"]
        particles = read_particles(info["particle_path"])  # N x 3

        # Z-score normalization
        age = (info["age"] - distributions["age"][0]) / distributions["age"][1]
        height = (info["height"] - distributions["height"][0]) / distributions["height"][1]
        weight = (info["weight"] - distributions["weight"][0]) / distributions["weight"][1]

        side = info["side"]
        kl = info["kl"]
        crowe = info["crowe"]
        aff_state = info["aff_state"]
        disease_cat = info["disease_cat"]
        if aff_state == 0:
            assert disease_cat == 0, f"Input {name} should be unaffected"

        # if mode == "test" and not debug:
        #     check_name = f"{name}_affected"
        #     kl = df.loc[check_name, "kl"]
        #     crowe = df.loc[check_name, "crowe"]
        #     disease_cat = df.loc[check_name, "disease_cat"]
        #     disease_cat = disease_category_to_int(disease_cat, name)
        #     side = 0 if side == 1 else 1
            # assert aff_state == 0, f"Input {name} should be unaffected"
            # aff_state = 1

            # print(f"change testing data {name}")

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

        return shape, particles.copy()

    def _calculate_info_distribution(self):
        # Normalize age, height, and weight
        ages, heights, weights = [], [], []
        for info in self._info_list:
            ages.append(info["age"])
            heights.append(info["height"])
            weights.append(info["weight"])

        age_mean, age_std = np.mean(ages), np.std(ages)
        height_mean, height_std = np.mean(heights), np.std(heights)
        weight_mean, weight_std = np.mean(weights), np.std(weights)

        self._distributions = {
            "age": (age_mean, age_std),
            "height": (height_mean, height_std),
            "weight": (weight_mean, weight_std)
        }

    def _load_data(self):
        # Normalize age, height, and weight
        if len(self._distributions) == 0:
            self._calculate_info_distribution()

        args = []
        for info in self._info_list:
            name = info["name"]
            tmp_df = self._info_df.loc[[f"{name}_affected", f"{name}_unaffected"]]
            args.append([info, tmp_df, self._distributions, self._mode, self._debug])

        outputs = multiprocess_agent(self._load_worker, args, n_workers=8, show_progress=True)
        shapes, particles = zip(*outputs)

        paired_shapes = {}

        # normalize the particles
        if self._normalizer is not None:
            if self._mode == "train":
                particles = np.concatenate(particles, axis=0)
                self._normalizer.fit(particles)

            for shape in shapes:
                particles = np.array(shape.particle)
                shape.particle = self._normalizer.normalize(particles)
                if paired_shapes.get(shape.pid) is None:
                    paired_shapes[shape.pid] = {shape.aff_state: shape}
                else:
                    paired_shapes[shape.pid][shape.aff_state] = shape
            self._shapes = paired_shapes
            self._indices = list(paired_shapes.keys())
            print(f"Loaded {len(self._shapes)} shapes")
        else:
            print("No normalizer is provided")
            self._shapes = list(shapes)

    def __getitem__(self, index):
        shape = self._shapes[self._indices[index]]
        unaff_shape = shape[0]
        aff_shape = shape[1]
        unaff_particles = unaff_shape.particle
        aff_particles = aff_shape.particle
        n_vertex = unaff_particles.shape[0]
        assert self._n_vertex == n_vertex, f"Invalid number of vertices {n_vertex}"

        if self._inner_shuffle:
            # Shuffle index and particles
            indices = list(range(n_vertex))
            random.shuffle(indices)
            unaff_particles = unaff_particles[indices]
            aff_particles = aff_particles[indices]
        else:
            indices = list(range(n_vertex))

        kl_diff = aff_shape.kl - unaff_shape.kl
        crowe_diff = aff_shape.crowe - unaff_shape.crowe

        if self._diseased2healthy:
            unaff_particles, aff_particles = aff_particles, unaff_particles

        x = {
            "pid": torch.tensor([aff_shape.pid] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "age": torch.tensor([aff_shape.age] * n_vertex, dtype=torch.float32).unsqueeze(-1),
            "sex": torch.tensor([aff_shape.sex] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "side": torch.tensor([aff_shape.side] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "height": torch.tensor([aff_shape.height] * n_vertex, dtype=torch.float32).unsqueeze(-1),
            "weight": torch.tensor([aff_shape.weight] * n_vertex, dtype=torch.float32).unsqueeze(-1),
            "aff_state": torch.tensor([aff_shape.aff_state] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "kl": torch.tensor([aff_shape.kl] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "kl_diff": torch.tensor([kl_diff] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "crowe": torch.tensor([aff_shape.crowe] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "crowe_diff": torch.tensor([crowe_diff] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "disease_cat": torch.tensor([aff_shape.disease_cat] * n_vertex, dtype=torch.long).unsqueeze(-1),
            "coords": torch.tensor(unaff_particles, dtype=torch.float32),
            "vertex_id": torch.tensor(indices, dtype=torch.long).unsqueeze(-1),
        }  # n x 1

        if self._mode == "test":
            return x

        return x, torch.tensor(aff_particles, dtype=torch.float32)

    def __len__(self):
        return len(self._shapes)
