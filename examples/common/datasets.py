"""Local image inputs for the TNEQ applications. No dataset downloads."""

import numpy as np


def load_mnist(path):
    """Read one 28 x 28 image exported as a numeric .npy file."""
    return np.load(path, allow_pickle=False).astype(float)


def digits():
    """Return disjoint train and test splits of scikit-learn's 8 x 8 digits."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    data = load_digits()
    rows = np.flatnonzero(np.isin(data.target, [3, 5]))
    train, test = train_test_split(
        rows, test_size=0.25, random_state=42, stratify=data.target[rows]
    )
    return [(data.images[idx], data.target[idx]) for idx in (train, test)]
