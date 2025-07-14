import numpy as np
import torch
from torch.utils.data import Dataset
from .data_utils import read_particles


class DiseaseParticleDataset(Dataset):
    def __init__(self,
                 info_lists,
                 normalizer=None,
                 file_df=None,
                 info_df=None,
                 dtype=torch.float32,
                 mode="train",
                 debug=False):

        self.embeddings = {key: [] for key in ["pid", "age", "sex", "side", "height", "weight", "bmi", "kl", "crowe",
                                               "disease_cat1", "disease_cat2", "vertex", "aff_state"]}
        self.mode = mode
        self.normalizer = normalizer
        self.file_df = file_df
        self.info_df = info_df
        self.dtype = dtype
        self.y_features = []
        self.debug = debug

        self._load_data(info_lists)

    def _load_data(self, info_lists):
        info_list = [ele for sublist in info_lists for ele in sublist]
        print(f"Loading {len(info_list)} objects from {len(info_lists)} lists")

        for i, info in enumerate(info_list):
            x = {}
            data = read_particles(info["particle_path"])
            num_of_vertices = data.shape[0]
            self.y_features.append(data)

            for key in self.embeddings.keys():
                if key == "vertex":
                    x[key] = list(range(num_of_vertices))
                else:
                    try:
                        x[key] = [info[key]] * num_of_vertices
                    except:
                        print(f"Key {key} not found in {info['particle_path']}")

            assert x["pid"][0] < 50, f"The pid should be less than 50, get {x['pid']}"

            if self.mode == 'test' and not self.debug:
                name = info['name']
                x["kl"] = [self.info_df.loc[name, "KL_Affected"]] * num_of_vertices
                x["crowe"] = [self.info_df.loc[name, "Crowe_Affected"]] * num_of_vertices
                x["side"] = [0] * num_of_vertices if x["side"][0] == 1 else [1] * num_of_vertices
                assert x["aff_state"][0] == 0, f"Input {name} should be unaffected"
                x["aff_state"] = [1] * num_of_vertices  # Predict the affected side
                print(f"change testing data")

            for key in self.embeddings.keys():
                self.embeddings[key].extend(x[key])

        self.y_features = np.concatenate(self.y_features, axis=0)
        if self.mode == 'train':
            self.y_features = self.normalizer.fit_normalize(self.y_features)
        elif self.mode == 'val':
            self.y_features = self.normalizer.normalize(self.y_features)
        elif self.mode == 'test':
            pass
        else:
            raise ValueError(f"Unsupported mode '{self.mode}'. Expected 'train', 'val', or 'test'.")

    def __getitem__(self, index):
        x = {k: torch.tensor(v[index], dtype=torch.long) for k, v in self.embeddings.items()}

        if self.mode == "test":
            return x

        return x, torch.tensor(self.y_features[index], dtype=self.dtype)

    def __len__(self):
        return len(self.embeddings["pid"])
