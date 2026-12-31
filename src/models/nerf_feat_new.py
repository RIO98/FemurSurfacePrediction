import torch
import torch.nn as nn

from ..layers import dense_layer


class NerfFeatureNewModel(nn.Module):
    """INR decoder conditioned on clinical embeddings, global features, and view variables."""

    def __init__(
        self,
        embeddings_config,
        init_vars,
        view_vars,
        d=8,
        w=256,
        embedding_dim=16,
        feature_dim=512,
        skips=None,
        use_bn=False,
        dropout=0.0,
        device=None,
    ):
        super().__init__()
        skips = [4] if skips is None else skips

        # Use ModuleDict so embedding weights are registered in parameters() and state_dict().
        self.embeddings = nn.ModuleDict()
        for key, num_embeddings in embeddings_config.items():
            if key == "vertex":
                emb_dim = embedding_dim * 4
            elif key in view_vars:
                emb_dim = embedding_dim * 2
            else:
                emb_dim = embedding_dim
            layer = self._create_embedding(num_embeddings, emb_dim)
            self.embeddings[key] = layer.to(device) if device is not None else layer

        self.init_vars = init_vars
        self.view_vars = view_vars
        self.d = d
        self.w = w
        self.feature_dim = feature_dim
        self.input_ch = embedding_dim * (len(init_vars) + 3) + feature_dim
        self.skips = skips

        self.pts_linears = nn.ModuleList(
            [dense_layer(self.input_ch, w, use_bn=use_bn, dropout=dropout)]
            + [
                dense_layer(w, w, use_bn=use_bn, dropout=dropout)
                if i not in self.skips
                else dense_layer(w + self.input_ch, w, use_bn=use_bn, dropout=dropout)
                for i in range(d - 1)
            ]
        )
        self.views_linears = nn.ModuleList(
            [
                dense_layer(
                    w + embedding_dim * 2 * len(view_vars),
                    w,
                    use_bn=use_bn,
                    dropout=dropout,
                )
            ]
        )
        self.feature_linear = dense_layer(w, w // 2, use_bn=use_bn, dropout=dropout)
        self.coord_linear = nn.Linear(w // 2, 3)

    @staticmethod
    def _create_embedding(num_embeddings, embedding_dim):
        return nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)

    def forward(self, inputs):
        embeddings = {name: emb_layer(inputs[name]) for name, emb_layer in self.embeddings.items()}
        features = inputs["feature"]

        input_feature = torch.cat([embeddings[name] for name in self.init_vars] + [features], dim=-1)
        h = input_feature
        for i, layer in enumerate(self.pts_linears):
            h = layer(h)
            if i in self.skips:
                h = torch.cat([input_feature, h], dim=-1)

        h = torch.cat([h] + [embeddings[name] for name in self.view_vars], dim=-1)
        for layer in self.views_linears:
            h = layer(h)

        h = self.feature_linear(h)
        return self.coord_linear(h)
