"""Model, losses and the orthogonal-gradient optimizer wrapper (our own implementations).

Matches the anchor paper's modular-arithmetic MLP: input 2p one-hot, two hidden ReLU layers of
width 200, p output logits, no bias terms (a setting the paper leaves implicit).
"""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, d_in: int = 226, width: int = 200, d_out: int = 113, depth: int = 2):
        super().__init__()
        sizes = [d_in] + [width] * depth + [d_out]
        self.layers = nn.ModuleList(
            nn.Linear(sizes[i], sizes[i + 1], bias=False) for i in range(len(sizes) - 1)
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x

    @property
    def W1(self):
        """First-layer weight, shape (width, 2p)."""
        return self.layers[0].weight


# ---------------------------------------------------------------- losses

def _s(x):
    """StableMax ramp: s(x) = x + 1 for x >= 0, 1 / (1 - x) for x < 0 (Prieto et al. Eq. 6)."""
    return torch.where(x >= 0, x + 1, 1.0 / (1.0 - torch.clamp(x, max=0.0)))


def log_stablemax(z, dim=-1):
    sz = _s(z)
    return torch.log(sz) - torch.log(sz.sum(dim=dim, keepdim=True))


def stablemax_ce(logits, y, reduction="mean"):
    lp = log_stablemax(logits.to(torch.float64)).gather(-1, y[:, None]).squeeze(-1)
    return -lp.mean() if reduction == "mean" else -lp


def stablemax_ce_exact(logits, y, reduction="mean"):
    """StableMax cross-entropy written as log(1 + R), R = sum_{c != y} s(z_c) / s(z_y).

    Mathematically equal to stablemax_ce. stablemax_ce computes log s(z_y) - log sum_c s(z_c); once the other
    classes hold less than ~1e-16 of the sum, the sum rounds to s(z_y), the loss becomes exactly 0, and the
    gradient on the correct logit cancels to exactly 0. Here R is formed directly (no 1 + tiny), and log1p keeps
    it, so the loss and every logit gradient stay nonzero and accurate until R underflows (~1e-308).
    """
    z = logits.to(torch.float64)
    s = _s(z)
    sy = s.gather(-1, y[:, None])
    other = torch.ones_like(s, dtype=torch.bool).scatter_(-1, y[:, None], False)
    R = torch.where(other, s / sy, torch.zeros_like(s)).sum(-1)
    loss = torch.log1p(R)
    return loss.mean() if reduction == "mean" else loss


def softmax_ce(logits, y, reduction="mean"):
    lp = torch.log_softmax(logits.to(torch.float64), dim=-1).gather(-1, y[:, None]).squeeze(-1)
    return -lp.mean() if reduction == "mean" else -lp


LOSSES = {"stablemax": stablemax_ce, "stablemax_exact": stablemax_ce_exact, "softmax": softmax_ce}


# ---------------------------------------------------------------- optimizer

class OrthoAdamW(torch.optim.AdamW):
    """⊥AdamW: before each AdamW step, replace each parameter tensor's gradient g by its component
    orthogonal to the weights w (Prieto et al. Def. 7), then restore the original gradient norm
    so that only the direction changes.
    """

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                weight = p.detach().flatten()
                grad = p.grad.flatten()
                sq_norm_w = torch.dot(weight, weight)
                if sq_norm_w == 0:  # zero weights: nothing to project out
                    continue
                radial_coef = torch.dot(weight, grad) / sq_norm_w
                tangential = grad - radial_coef * weight
                tangential_norm = torch.linalg.vector_norm(tangential)
                if tangential_norm > 0:
                    tangential = tangential * (torch.linalg.vector_norm(grad) / tangential_norm)
                p.grad = tangential.reshape(p.shape)
        return super().step(closure)


def make_optimizer(model, lr=0.01, weight_decay=0.0, beta2=0.999, eps=1e-25, ortho=False):
    cls = OrthoAdamW if ortho else torch.optim.AdamW
    return cls(model.parameters(), lr=lr, betas=(0.9, beta2), eps=eps, weight_decay=weight_decay)
