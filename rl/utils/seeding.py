import torch
import numpy as np
import random


def set_seed(seed: int):
    """
    Sets the seed for reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # The following two lines are for deterministic results on CUDA.
    # They can have a performance impact, so they are often disabled.
    # For full reproducibility, they should be enabled.
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
