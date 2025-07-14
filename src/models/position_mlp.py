from typing import Tuple, Callable

import torch
import torch.nn as nn
from torch import Tensor

from ..layers import dense_layer


class CoordsEncoder:
    def __init__(
            self,
            input_dims: int = 3,
            include_input: bool = True,
            max_freq_log2: int = 9,
            num_freqs: int = 10,
            log_sampling: bool = True,
            periodic_fns: Tuple[Callable, Callable] = (torch.sin, torch.cos),
    ) -> None:
        self.input_dims = input_dims
        self.include_input = include_input
        self.max_freq_log2 = max_freq_log2
        self.num_freqs = num_freqs
        self.log_sampling = log_sampling
        self.periodic_fns = periodic_fns
        self.create_embedding_fn()

    def create_embedding_fn(self) -> None:
        embed_fns = []
        d = self.input_dims
        out_dim = 0
        if self.include_input:
            embed_fns.append(lambda x: x)
            out_dim += d

        if self.log_sampling:
            freq_bands = 2.0 ** torch.linspace(0.0, self.max_freq_log2, steps=self.num_freqs)
        else:
            freq_bands = torch.linspace(2.0 ** 0.0, 2.0 ** self.max_freq_log2, steps=self.num_freqs)

        for freq in freq_bands:
            for p_fn in self.periodic_fns:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))
                out_dim += d

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs: Tensor) -> Tensor:
        return torch.cat([fn(inputs) for fn in self.embed_fns], -1)


class PositionMlp(nn.Module):
    def __init__(self,
                 embeddings_config,
                 init_vars,
                 view_vars,
                 d=8,
                 w=512,
                 embedding_dim=32,
                 skips=[4],
                 dropout=0.0,
                 use_instance_norm=False,
                 device=None):
        super(PositionMlp, self).__init__()
        # torch.set_default_dtype(torch.float64)

        # Initialize embedding dictionary and register each embedding layer
        self.embeddings = nn.ModuleDict()  # Using ModuleDict to automatically register layers
        self.coords_enc = CoordsEncoder(input_dims=3)
        self.coords_dim = self.coords_enc.out_dim
        for name, n_embedding in embeddings_config.items():
            if name in ["age", "height", "weight"]:
                self.embeddings[name] = self._create_continuous_embedding(embedding_dim).to(device)
            # elif name == "vertex_id":
            #     self.embeddings[name] = self._create_category_embedding(n_embedding, embedding_dim * 2).to(device)
            else:
                self.embeddings[name] = self._create_category_embedding(n_embedding, embedding_dim).to(device)

        self.init_vars = init_vars
        self.view_vars = view_vars
        self.d = d
        self.w = w
        self.input_ch = embedding_dim * len(init_vars + view_vars) + self.coords_dim
        self.skips = skips

        self.in_layer = nn.Sequential(nn.Linear(self.input_ch, w), nn.LeakyReLU())
        self.skip_proj = nn.Sequential(nn.Linear(self.input_ch, w), nn.LeakyReLU())
        before_skip = []
        for _ in range(skips[0]):
            before_skip.append(dense_layer(w, w, use_instance_norm=use_instance_norm, dropout=dropout, activation_fn=nn.LeakyReLU))
        self.before_skip = nn.Sequential(*before_skip)

        after_skip = []
        for _ in range(d - skips[0]):
            after_skip.append(dense_layer(w, w, use_instance_norm=use_instance_norm, dropout=dropout, activation_fn=nn.LeakyReLU))
        after_skip.append(nn.Linear(w, 3))
        self.after_skip = nn.Sequential(*after_skip)

    @staticmethod
    def _create_category_embedding(n_embedding, embedding_dim):
        return nn.Sequential(nn.Embedding(num_embeddings=n_embedding, embedding_dim=embedding_dim), nn.LeakyReLU())

    @staticmethod
    def _create_continuous_embedding(embedding_dim):
        return nn.Sequential(nn.Linear(1, embedding_dim), nn.LeakyReLU())

    def forward(self, inputs):
        # Utilize the registered embeddings
        # embeddings (B, D1)
        embeddings = {
            name: emb_layer(inputs[name]).squeeze(1) if name not in ["age", "height", "weight"] else emb_layer(
                inputs[name]) for name, emb_layer in self.embeddings.items()}

        # coords (B, D2)
        coords = self.coords_enc.embed(inputs["coords"])

        # Concatenate along the last dimension
        input_feature = torch.cat([embeddings[name] for name in self.init_vars + self.view_vars] + [coords], dim=-1)
        h = self.in_layer(input_feature)
        h = self.before_skip(h)

        inp_proj = self.skip_proj(input_feature)
        h = h + inp_proj
        coord = self.after_skip(h)

        return coord  # [B * N_vertex, 3]
