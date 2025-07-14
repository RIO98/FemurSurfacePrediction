import torch
import torch.nn as nn

from ..layers import dense_layer


def get_disease_embeddings_config(n_patient, n_vertex):
    return {
        "pid": int(n_patient),
        "age": None,
        "sex": 2,
        "side": 2,
        "height": None,
        "weight": None,
        "aff_state": 2,
        "kl": 5,
        "crowe": 4,
        "disease_cat": 4,
        "vertex_id": int(n_vertex),
    }


class VanillaMLP(nn.Module):
    def __init__(self,
                 embeddings_config,
                 init_vars,
                 view_vars,
                 d=8,
                 w=512,
                 embedding_dim=32,
                 skips=[4],
                 use_bn=False,
                 dropout=0.,
                 device=None):
        super(VanillaMLP, self).__init__()
        # torch.set_default_dtype(torch.float64)

        # Initialize embedding dictionary and register each embedding layer
        self.embeddings = nn.ModuleDict()  # Using ModuleDict to automatically register layers
        for name, n_embedding in embeddings_config.items():
            if name in ["age", "height", "weight"]:
                self.embeddings[name] = self._create_continuous_embedding(embedding_dim).to(device)
            elif name == "vertex_id":
                self.embeddings[name] = self._create_category_embedding(n_embedding, embedding_dim * 2).to(device)
            else:
                self.embeddings[name] = self._create_category_embedding(n_embedding, embedding_dim).to(device)

        self.init_vars = init_vars
        self.view_vars = view_vars
        self.d = d
        self.w = w
        self.input_ch = embedding_dim * len(init_vars)
        self.skips = skips

        self.pts_linears = nn.ModuleList(
            [dense_layer(self.input_ch, w, use_bn=use_bn, dropout=dropout)] +
            [dense_layer(w, w, use_bn=use_bn, dropout=dropout) if i not in self.skips
             else dense_layer(w + self.input_ch, w, use_bn=use_bn, dropout=dropout)
             for i in range(d - 1)]
        )
        self.views_linears = nn.ModuleList(
            [dense_layer(w + 2 * embedding_dim * len(view_vars), w // 2,
                         use_bn=use_bn,
                         dropout=dropout)]
        )
        self.feature_linear = dense_layer(w, w, use_bn=use_bn, dropout=dropout)
        self.coord_linear = nn.Linear(w // 2, 3)

    @staticmethod
    def _create_category_embedding(n_embedding, embedding_dim):
        return nn.Sequential(nn.Embedding(num_embeddings=n_embedding, embedding_dim=embedding_dim), nn.ReLU())

    @staticmethod
    def _create_continuous_embedding(embedding_dim):
        return nn.Sequential(nn.Linear(1, embedding_dim), nn.ReLU())

    def forward(self, inputs):
        # Utilize the registered embeddings
        embeddings = {
            name: emb_layer(inputs[name]).squeeze(1) if name not in ["age", "height", "weight"] else emb_layer(
                inputs[name]) for name, emb_layer in self.embeddings.items()}

        # Concatenate along the last dimension
        input_feature = torch.cat([embeddings[name] for name in self.init_vars], dim=-1)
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

        return coord  # [B * N_vertex, 3]
