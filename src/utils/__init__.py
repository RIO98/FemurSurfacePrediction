import contextlib
import warnings
import numpy as np

from .VtkHelper import VtkHelper
from .ct_utils import extract_data_from_paths, split_train_test, extract_data_from_df, disease_category_to_int
from .image_file_handler import ImageFileHandler
from .multiprocess_agent import multiprocess_agent
from .normalizer import (PointCloudNormalizer, calculate_z_score, normalize_pcd_into_unit_sphere,
                         denormalize_pcd_from_unit_sphere, SDFNormalizer)


@contextlib.contextmanager
def fixed_seed(seed, strict=False):
    """Fix random seed to improve the reproducibility.

    Args:
        seed (float): Random seed
        strict (bool, optional): If True, cuDNN works under deterministic mode.
            Defaults to False.

    TODO: Even if `strict` is set to True, the reproducibility cannot be guaranteed under the `MultiprocessIterator`.
          If your dataset has stochastic behavior, such as data augmentation, you should use the `SerialIterator` or `MultithreadIterator`.
    """

    import random
    import torch
    import copy

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    if strict:
        warnings.warn('Even if `strict` is set to True, the reproducibility cannot be guaranteed under the `MultiprocessIterator`. \
          If your dataset has stochastic behavior such as data augmentation, you should use the `SerialIterator` or `MultithreadIterator`.')

        _deterministic = copy.copy(torch.backends.cudnn.deterministic)
        _benchmark = copy.copy(torch.backends.cudnn.benchmark)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    yield

    if strict:
        torch.backends.cudnn.deterministic = _deterministic
        torch.backends.cudnn.benchmark = _benchmark
