import numpy as np
import torch
from torch.utils.data import Dataset

from .data_utils import ParticleData, read_particles
from ..utils import multiprocess_agent


def disease_collate_fn(batch):
    """Concatenate per-patient vertex dictionaries into a single batch."""
    if len(batch) == 1:
        return batch[0]

    keys = batch[0][0].keys()
    batch_x = {key: torch.cat([x[key] for x, _ in batch], dim=0) for key in keys}
    batch_y = torch.cat([y for _, y in batch], dim=0)
    return batch_x, batch_y


class PositionShapeDataset(Dataset):
    """Paired unaffected/affected femur point cloud dataset with clinical metadata."""

    def __init__(
        self,
        info_lists,
        info_df=None,
        normalizer=None,
        augmentor=None,
        distributions=None,
        mode="train",
        inner_shuffle=False,
        n_vertex=8192,
        diseased2healthy=False,
        debug=False,
    ):
        self._mode = mode
        self._normalizer = normalizer
        self._augmentor = augmentor
        self._info_df = info_df
        self._shapes = []
        self._indices = []
        self._distributions = {} if distributions is None else distributions
        self._inner_shuffle = inner_shuffle
        self._n_vertex = n_vertex
        self._diseased2healthy = diseased2healthy
        self._debug = debug

        self._info_list = [ele for sublist in info_lists for ele in sublist]
        print(f"Loading {len(self._info_list)} objects from {len(info_lists)} lists")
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
        if mode not in ("train", "val", "test"):
            raise ValueError(f"Invalid mode received: {mode}")

        name = info["name"]
        particles = read_particles(info["particle_path"])

        # Z-score normalize continuous clinical attributes using training statistics.
        age = (info["age"] - distributions["age"][0]) / distributions["age"][1]
        height = (info["height"] - distributions["height"][0]) / distributions["height"][1]
        weight = (info["weight"] - distributions["weight"][0]) / distributions["weight"][1]

        aff_state = info["aff_state"]
        disease_cat = info["disease_cat"]
        if aff_state == 0 and disease_cat != 0:
            raise AssertionError(f"Input {name} should be unaffected")

        shape = ParticleData(
            pid=info["pid"],
            age=age,
            sex=info["sex"],
            side=info["side"],
            height=height,
            weight=weight,
            kl=info["kl"],
            crowe=info["crowe"],
            disease_cat=disease_cat,
            aff_state=aff_state,
            particle=particles,
        )
        return shape, particles.copy()

    def _calculate_info_distribution(self):
        ages = [info["age"] for info in self._info_list]
        heights = [info["height"] for info in self._info_list]
        weights = [info["weight"] for info in self._info_list]
        self._distributions = {
            "age": (np.mean(ages), np.std(ages)),
            "height": (np.mean(heights), np.std(heights)),
            "weight": (np.mean(weights), np.std(weights)),
        }

    def _load_data(self):
        if not self._distributions:
            self._calculate_info_distribution()

        args = [
            [
                info,
                self._info_df.loc[[f"{info['name']}_affected", f"{info['name']}_unaffected"]],
                self._distributions,
                self._mode,
                self._debug,
            ]
            for info in self._info_list
        ]
        outputs = multiprocess_agent(self._load_worker, args, n_workers=8, show_progress=True)
        shapes, particles_list = zip(*outputs)

        if self._normalizer is not None:
            if self._mode == "train":
                self._normalizer.fit(np.concatenate(particles_list, axis=0))

            paired_shapes = {}
            for shape in shapes:
                shape.particle = self._normalizer.normalize(np.asarray(shape.particle))
                paired_shapes.setdefault(shape.pid, {})[shape.aff_state] = shape
            self._shapes = paired_shapes
            self._indices = list(paired_shapes.keys())
            print(f"Loaded {len(self._shapes)} paired shapes")
        else:
            print("No normalizer provided")
            self._shapes = list(shapes)

    def __getitem__(self, index):
        shape_pair = self._shapes[self._indices[index]]
        unaff_shape = shape_pair[0]
        aff_shape = shape_pair[1]
        unaff_particles = unaff_shape.particle
        aff_particles = aff_shape.particle
        n_vertex = unaff_particles.shape[0]
        if self._n_vertex != n_vertex:
            raise AssertionError(f"Expected {self._n_vertex} vertices, got {n_vertex}")

        if self._inner_shuffle:
            indices = np.random.permutation(n_vertex)
            unaff_particles = unaff_particles[indices]
            aff_particles = aff_particles[indices]
        else:
            indices = np.arange(n_vertex)

        if self._diseased2healthy:
            unaff_particles, aff_particles = aff_particles, unaff_particles

        kl_diff = aff_shape.kl - unaff_shape.kl
        crowe_diff = aff_shape.crowe - unaff_shape.crowe

        # Use torch.full to avoid allocating repeated Python lists per vertex.
        x = {
            "pid": torch.full((n_vertex, 1), aff_shape.pid, dtype=torch.long),
            "age": torch.full((n_vertex, 1), aff_shape.age, dtype=torch.float32),
            "sex": torch.full((n_vertex, 1), aff_shape.sex, dtype=torch.long),
            "side": torch.full((n_vertex, 1), aff_shape.side, dtype=torch.long),
            "height": torch.full((n_vertex, 1), aff_shape.height, dtype=torch.float32),
            "weight": torch.full((n_vertex, 1), aff_shape.weight, dtype=torch.float32),
            "aff_state": torch.full((n_vertex, 1), aff_shape.aff_state, dtype=torch.long),
            "kl": torch.full((n_vertex, 1), aff_shape.kl, dtype=torch.long),
            "kl_diff": torch.full((n_vertex, 1), kl_diff, dtype=torch.long),
            "crowe": torch.full((n_vertex, 1), aff_shape.crowe, dtype=torch.long),
            "crowe_diff": torch.full((n_vertex, 1), crowe_diff, dtype=torch.long),
            "disease_cat": torch.full((n_vertex, 1), aff_shape.disease_cat, dtype=torch.long),
            "coords": torch.as_tensor(unaff_particles, dtype=torch.float32),
            "vertex_id": torch.from_numpy(indices).long().unsqueeze(-1),
        }

        if self._mode == "test":
            return x
        return x, torch.as_tensor(aff_particles, dtype=torch.float32)

    def __len__(self):
        return len(self._shapes)
