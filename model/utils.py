import torch
import random
import numpy as np

class EarlyStopper:
    def __init__(self, patience=50, threshold=1e-2, min_delta=1e-3):
        self.patience = patience
        self.threshold = threshold
        self.min_delta = min_delta
        self.counter = 0
        self.loss_min = float('inf')

    def early_stop(self, loss):
        if loss < self.threshold:
            return True
        if loss < self.loss_min:
            self.loss_min = loss
            self.counter = 0
        elif loss > (self.loss_min + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

def set_seed(seed, seed_torch = True):
    if seed is None:
        seed = np.random.choice(2 ** 32)
    random.seed(int(seed))
    np.random.seed(seed)
    if seed_torch:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True