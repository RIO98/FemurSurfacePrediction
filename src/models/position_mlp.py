from typing import Callable, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from ..layers import dense_layer


class CoordsEncoder(nn.Module):
    """Vectorized sinusoidal positional encoder for 3D coordinates."""

    def __init__(
        self,
        input_dims: int = 3,
        include_input: bool = True,
        max_freq_log2: int = 9,
        num_freqs: int = 10,
        log_sampling: bool = True,
        periodic_fns: Tuple[Callable, Callable] = (torch.sin, torch.cos),
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.include_input = include_input
        self.max_freq_log2 = max_freq_log2
        self.num_freqs = num_freqs
        self.log_sampling = log_sampling
        self.periodic_fns = periodic_fns

        if log_sampling:
            freq_bands = 2.0 ** torch.linspace(0.0, max_freq_log2, steps=num_freqs)
        else:
            freq_bands = torch.linspace(1.0, 2.0 ** max_freq_log2, steps=num_freqs)
        self.register_buffer("freq_bands", freq_bands, persistent=False)

        self.out_dim = input_dims * (int(include_input) + num_freqs * len(periodic_fns))

    def embed(self, inputs: Tensor) -> Tensor:
        """Encode coordinates preserving [x, sin(x*f0), cos(x*f0), ...] order."""
        freq_bands = self.freq_bands.to(device=inputs.device, dtype=inputs.dtype)
        # Shape: (..., num_freqs, input_dims)
        scaled = inputs.unsqueeze(-2) * freq_bands.view(*([1] * (inputs.ndim - 1)), -1, 1)
        # Stack periodic functions per frequency band to match legacy channel order.
        encoded = torch.stack([fn(scaled) for fn in self.periodic_fns], dim=-2)
        encoded = encoded.reshape(*inputs.shape[:-1], -1)
        if self.include_input:
            return torch.cat([inputs, encoded], dim=-1)
        return encoded

    def forward(self, inputs: Tensor) -> Tensor:
        return self.embed(inputs)


class PositionMlp(nn.Module):
    """Coordinate-based MLP conditioned on clinical and vertex embeddings."""

    def __init__(
        self,
        embeddings_config,
        init_vars,
        view_vars,
        d=8,
        w=512,
        embedding_dim=32,
        skips=None,
        dropout=0.0,
        use_instance_norm=False,
        device=None,
    ):
        super().__init__()
        skips = [4] if skips is None else skips

        self.embeddings = nn.ModuleDict()
        self.coords_enc = CoordsEncoder(input_dims=3)
        self.coords_dim = self.coords_enc.out_dim
        self._continuous_vars = {"age", "height", "weight"}

        for name, n_embedding in embeddings_config.items():
            if name in self._continuous_vars:
                layer = self._create_continuous_embedding(embedding_dim)
            else:
                layer = self._create_category_embedding(n_embedding, embedding_dim)
            self.embeddings[name] = layer.to(device) if device is not None else layer

        self.init_vars = init_vars
        self.view_vars = view_vars
        self.d = d
        self.w = w
        self.input_ch = embedding_dim * len(init_vars + view_vars) + self.coords_dim
        self.skips = skips

        self.in_layer = nn.Sequential(nn.Linear(self.input_ch, w), nn.LeakyReLU())
        self.skip_proj = nn.Sequential(nn.Linear(self.input_ch, w), nn.LeakyReLU())

        before_skip = [
            dense_layer(
                w,
                w,
                use_instance_norm=use_instance_norm,
                dropout=dropout,
                activation_fn=nn.LeakyReLU,
            )
            for _ in range(skips[0])
        ]
        self.before_skip = nn.Sequential(*before_skip)

        after_skip = [
            dense_layer(
                w,
                w,
                use_instance_norm=use_instance_norm,
                dropout=dropout,
                activation_fn=nn.LeakyReLU,
            )
            for _ in range(d - skips[0])
        ]
        after_skip.append(nn.Linear(w, 3))
        self.after_skip = nn.Sequential(*after_skip)

    @staticmethod
    def _create_category_embedding(n_embedding, embedding_dim):
        return nn.Sequential(
            nn.Embedding(num_embeddings=n_embedding, embedding_dim=embedding_dim),
            nn.LeakyReLU(),
        )

    @staticmethod
    def _create_continuous_embedding(embedding_dim):
        return nn.Sequential(nn.Linear(1, embedding_dim), nn.LeakyReLU())

    def forward(self, inputs):
        embeddings = {
            name: emb_layer(inputs[name])
            if name in self._continuous_vars
            else emb_layer(inputs[name]).squeeze(1)
            for name, emb_layer in self.embeddings.items()
        }
        coords = self.coords_enc.embed(inputs["coords"])
        input_feature = torch.cat(
            [embeddings[name] for name in self.init_vars + self.view_vars] + [coords],
            dim=-1,
        )

        h = self.in_layer(input_feature)
        h = self.before_skip(h)
        h = h + self.skip_proj(input_feature)
        return self.after_skip(h)
