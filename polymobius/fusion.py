"""Fusion of the block updates into the generators at the block centres of a level.

Variant A blends the per-block generators with a Gaussian kernel. Variant B first regresses one Möbius transformation per
neighbourhood (a block and its neighbours) onto the matched point pairs of its blocks (Neighbourhoods, in each engine), then blends those.
"""
import numpy as np
from scipy.spatial import ConvexHull

from .arrays import arange, index_add, library, like, to_numpy
from .mesh import adjacency, rings
from .mobius import xi
from .sampling import Neighbors, kernel


def _pos(x):
    """x floored to a tiny positive number (1e-300 in double precision, the smallest normal number otherwise)."""
    xp = library(x)
    return x.clip(min=1e-300 if x.dtype == xp.float64 else float(xp.finfo(x.dtype).tiny))


class BlockKernel:
    """Normalised Gaussian blending between the centres of a level: sum_j K_ij w_j L_j / (sum_j K_ij w_j + eps)."""

    def __init__(self, centres, sigma, cutoff=3.0):
        self.n = centres.shape[0]
        self.q, self.j, d2 = Neighbors(centres, cutoff * sigma).pairs(centres)
        self.K = kernel(d2, sigma, cutoff)

    def __call__(self, L, weights=None, eps=0.0):
        K = self.K if weights is None else self.K * weights[self.j]
        return index_add(self.n, self.q, K[:, None] * L[self.j]) / _pos(index_add(self.n, self.q, K) + eps)[:, None]


def welsch(L, fused, lam, sigma_o=3.0):
    """Robust re-weighting: down-weight updates far from the fused value (scale sigma_o times the weighted mean error)."""
    e = ((L - fused) ** 2).sum(1)
    ebar = (lam * e).sum() / _pos(lam.sum())
    return lam * library(L).exp(-e / _pos(sigma_o * ebar))


def fuse(blend, L, lam, eps=0.05, sigma_o=3.0, passes=1):
    dL = blend(L, lam, eps)
    for _ in range(passes):
        lam = welsch(L, dL, lam, sigma_o)
        dL = blend(L, lam, eps)
    return dL, lam


def update_norm(centres, L):
    return library(L).linalg.norm(xi(L[:, :3], L[:, 3:], centres), axis=1)


def neighbourhoods(centres):
    """The number of each centre and of its neighbours, padded, and the mask of the valid ones."""
    F = like(ConvexHull(to_numpy(centres)).simplices.astype(np.int64), centres)
    return rings(adjacency(F, len(centres)), arange(len(centres), centres), 1)
