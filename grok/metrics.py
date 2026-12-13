"""Fourier-sparsity metrics for the first-layer weights (proposal Sec. 3, "Metric").

W1 has shape (width, 2p). Split into the a-block and b-block (each p x width after transposing),
take the DFT over the token index, fold frequency f with p - f, drop the constant term, and sum the
energy over neurons and over both blocks: e_f for f = 1..floor(p/2) (for even p, f = p/2 has no partner).
k_q = the fewest frequencies holding a fraction q of the total energy (lower = sparser).
"""
import numpy as np


def _as_np(W):
    try:
        return W.detach().cpu().numpy().astype(np.float64)
    except AttributeError:
        return np.asarray(W, dtype=np.float64)


def project_out(W, W0):
    """Remove the component of W along its initialization: W - <W,W0>/||W0||^2 * W0."""
    W, W0 = _as_np(W), _as_np(W0)
    return W - (np.sum(W * W0) / np.sum(W0 * W0)) * W0


def freq_energy(W, p: int = 113):
    """Energy e_f for f = 1..p//2 (array of length p//2, index 0 is f = 1). Odd p: f is folded with p - f.
    Even p: likewise, except f = p/2, which is its own partner and is counted once."""
    W = _as_np(W)
    assert W.shape[1] == 2 * p, W.shape
    blocks = (W[:, :p].T, W[:, p:].T)  # each (p, width)
    half = p // 2
    f = np.arange(1, half + 1)
    partner = np.where(p - f == f, 0, p - f)  # index 0 (constant term) is never otherwise used here
    e = np.zeros(half)
    for B in blocks:
        F = np.fft.fft(B, axis=0)
        pw = np.sum(np.abs(F) ** 2, axis=1)  # (p,)
        e += pw[f] + np.where(p - f == f, 0.0, pw[partner])  # f and p - f
    return e


def k_frac(e, q: float = 0.9):
    """Fewest frequencies whose energies sum to >= q of the total. NaN if total energy is zero."""
    tot = e.sum()
    if tot <= 0:
        return float("nan")
    c = np.cumsum(np.sort(e)[::-1]) / tot
    return int(np.searchsorted(c, q - 1e-12) + 1)


def k90(W, W0=None, p: int = 113, q: float = 0.9):
    """k_q of first-layer weights, after projecting out the initialization if W0 is given."""
    if W0 is not None:
        W = project_out(W, W0)
    return k_frac(freq_energy(W, p), q)


def top_freqs(W, W0=None, p: int = 113, n: int = 8):
    """The n highest-energy frequencies (1-based) and their energy shares."""
    if W0 is not None:
        W = project_out(W, W0)
    e = freq_energy(W, p)
    order = np.argsort(e)[::-1][:n]
    return [(int(f + 1), float(e[f] / e.sum())) for f in order]


def filter_W1(W, keep, p: int = 113):
    """Keep only the constant term and the listed frequencies (1-based, folded with p - f) of the
    a- and b-blocks of W1 (shape (width, 2p)); every other Fourier component is zeroed."""
    W = _as_np(W)
    mask = np.zeros(p, bool)
    mask[0] = True
    for f in keep:
        mask[f] = mask[p - f] = True
    out = np.empty_like(W)
    for s in (slice(0, p), slice(p, 2 * p)):
        F = np.fft.fft(W[:, s].T, axis=0)
        F[~mask] = 0
        out[:, s] = np.real(np.fft.ifft(F, axis=0)).T
    return out


def k_func(model, x_all, y_all, p: int = 113, W0=None, thresh: float = 0.99):
    """Functional sparsity: the fewest top-energy first-layer frequencies that, with all other
    first-layer frequencies removed, keep accuracy >= thresh on all p^2 pairs.

    Frequencies are ranked by energy of W1 after projecting out W0 (if given), but the filter is
    applied to the actual W1. This is a first-layer version of Nanda et al.'s restricted loss
    (they restrict the logits); returns (k, accuracy curve over k = 1..p//2).
    """
    import torch
    W = model.W1.detach().cpu().numpy().copy()  # .numpy() shares memory with the weights
    order = np.argsort(freq_energy(project_out(W, W0) if W0 is not None else W, p))[::-1] + 1
    accs, k_hit = [], float("nan")
    orig = model.W1.detach().clone()
    try:
        for k in range(1, p // 2 + 1):
            with torch.no_grad():
                model.W1.copy_(torch.from_numpy(filter_W1(W, order[:k], p)).to(orig))
                acc = (model(x_all).argmax(1) == y_all).double().mean().item()
            accs.append(acc)
            if acc >= thresh and k_hit != k_hit:
                k_hit = k
    finally:
        with torch.no_grad():
            model.W1.copy_(orig)
    return k_hit, accs
