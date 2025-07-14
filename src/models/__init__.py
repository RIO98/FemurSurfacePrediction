from .nerf_embedding import NerfEmbeddingModel
from .nerf_feat import NerfFeatureModel
from .nerf_feat_new import NerfFeatureNewModel
from .position_mlp import PositionMlp, CoordsEncoder
from .vanilla_mlp import VanillaMLP, get_disease_embeddings_config

NerfModels = {
    'nerf_embedding': NerfEmbeddingModel,
    'nerf_feature': NerfFeatureModel,
    'nerf_feature_new': NerfFeatureNewModel,
    'vanilla_mlp': VanillaMLP,
    'position_mlp': PositionMlp,
}

