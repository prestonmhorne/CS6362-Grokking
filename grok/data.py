"""Modular addition dataset: all pairs (a, b) in Z_p x Z_p with label (a + b) mod p."""
import numpy as np
import torch

P = 113


def all_pairs(p: int = P):
    """Return (pairs, labels): pairs is (p*p, 2) int64 in row-major order (a, b); labels = (a+b) mod p."""
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    pairs = np.stack([a.ravel(), b.ravel()], axis=1).astype(np.int64)
    labels = (pairs[:, 0] + pairs[:, 1]) % p
    return pairs, labels


def split_indices(n: int, train_frac: float, seed: int):
    """Random train/test split of n indices. Uses its own RNG so it does not depend on torch state.

    The same seed gives the same split in every arm (seeds are shared across arms).
    """
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train = int(train_frac * n)  # floor: 5,107 of 12,769 at 40% (as in the proposal)
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


def one_hot_inputs(pairs: np.ndarray, p: int = P, dtype=torch.float64):
    """Concatenated one-hot encoding [onehot(a); onehot(b)] in R^{2p}."""
    n = pairs.shape[0]
    x = torch.zeros(n, 2 * p, dtype=dtype)
    rows = torch.arange(n)
    x[rows, torch.from_numpy(pairs[:, 0])] = 1.0
    x[rows, p + torch.from_numpy(pairs[:, 1])] = 1.0
    return x


def make_split(p: int = P, train_frac: float = 0.4, seed: int = 0, dtype=torch.float64):
    """Full-batch tensors for one seed: dict with x_train, y_train, x_test, y_test, and raw indices."""
    pairs, labels = all_pairs(p)
    tr, te = split_indices(len(pairs), train_frac, seed)
    x = one_hot_inputs(pairs, p, dtype)
    y = torch.from_numpy(labels)
    return dict(
        x_train=x[tr], y_train=y[tr], x_test=x[te], y_test=y[te],
        train_idx=tr, test_idx=te, pairs=pairs, labels=labels,
    )
