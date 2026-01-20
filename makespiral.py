from typing import Tuple

import numpy as np
from numpy.typing import NDArray


def make_spiral(
    rng, N: int, D: int = 2, K: int = 3
) -> Tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Make spiral dataset.
    Source: https://cs231n.github.io/neural-networks-case-study/
    Parameters:
        N (int): Number of samples per class
        D (int): Dimention of each samples
        K (int): Number of classes
    Returns:
        X(NDArray), y(NDArray)
    """
    N = 100  # number of points per class
    D = 2  # dimensionality
    K = 3  # number of classes
    X = np.zeros((N * K, D))  # data matrix (each row = single example)
    y = np.zeros(N * K, dtype=np.uint8)  # class labels
    for j in range(K):
        ix = range(N * j, N * (j + 1))
        r = np.linspace(0.0, 1, N)  # radius
        t = np.linspace(j * 4, (j + 1) * 4, N) + rng.standard_normal(N) * 0.2  # theta
        X[ix] = np.stack([r * np.sin(t), r * np.cos(t)], axis=1)
        y[ix] = j

    return X, y
