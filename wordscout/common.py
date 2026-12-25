"""Small numerical helpers."""
import numpy as np


def unit(x):
    """Scale vectors to length one."""
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def log_softmax(z):
    """Row-wise log of the softmax."""
    top = z.max(-1, keepdims=True)
    return z - top - np.log(np.exp(z - top).sum(-1, keepdims=True))


def softmax(z):
    return np.exp(log_softmax(z))
