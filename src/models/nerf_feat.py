import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import dense_layer


class NerfFeatureModel(nn.Module):
    def __init__(self,
                 embeddings_config,
                 init_vars,
                 view_vars,
                 d=8,
                 w=256,
                 embedding_dim=16,
                 feature_dim=512,
                 skips=[4],
                 use_bn=False,
                 dropout=0.,
                 device=None):
        super(NerfFeatureModel, self).__init__()

        self.embeddings = {}
        self.embeddings = nn.ModuleDict()  # Using ModuleDict to automatically register layers
        for name, num_embeddings in embeddings_config.items():
            self.embeddings[name] = self._create_embedding(num_embeddings, embedding_dim).to(device)

        self.init_vars = init_vars
        self.view_vars = view_vars
        self.d = d
        self.w = w
        self.feature_dim = feature_dim
        self.input_ch = embedding_dim * len(init_vars) + feature_dim
        self.skips = skips

        self.pts_linears = nn.ModuleList(
            [dense_layer(self.input_ch, w, use_bn=use_bn, dropout=dropout)] +
            [dense_layer(w, w, use_bn=use_bn, dropout=dropout) if i not in self.skips
             else dense_layer(w + self.input_ch, w, use_bn=use_bn, dropout=dropout)
             for i in range(d - 1)]
        )
        self.views_linears = nn.ModuleList(
            [dense_layer(w + embedding_dim * len(view_vars), w // 2,
                         use_bn=use_bn,
                         dropout=dropout)]
        )
        self.feature_linear = dense_layer(w, w, use_bn=use_bn, dropout=dropout)
        self.coord_linear = nn.Linear(w // 2, 3)

    @staticmethod
    def _create_embedding(num_embeddings, embedding_dim):
        return nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)

    def forward(self, inputs):
        embeddings = {name: emb_layer(inputs[name]) for name, emb_layer in self.embeddings.items()}
        features = inputs['feature']

        # Concatenate along the last dimension
        input_feature = torch.cat([embeddings[name] for name in self.init_vars] + [features], dim=-1)
        h = input_feature
        for i, l in enumerate(self.pts_linears):
            h = self.pts_linears[i](h)
            if i in self.skips:
                h = torch.cat([input_feature, h], -1)

        feature = self.feature_linear(h)
        h = torch.cat([feature] + [embeddings[name] for name in self.view_vars], dim=-1)

        for i, l in enumerate(self.views_linears):
            h = self.views_linears[i](h)

        coord = self.coord_linear(h)

        return coord
