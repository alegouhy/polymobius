"""Block matching, the part common to both engines: each block is the k-ring of its centre on the working mesh, moved rigidly on the
sphere by a 3-dof local transformation (two translations in the tangent plane and a spin about the centre), matched by a similarity of
metrics.py: discrete search on a hexagonal grid, then Levenberg-Marquardt."""
import math
from dataclasses import dataclass

import numpy as np

from .arrays import arange, library, median

DOF = 3
AMAX, BOX_FACTOR, LM_ITERS = math.radians(30), 0.5, 8


def hexgrid(r, n=3, a=None):
    a = np.zeros(1) if a is None else a.reshape(-1)[:1]
    xp, g = library(a), arange(n + 1, a, -n)
    i, j = xp.meshgrid(g, g, indexing='ij')
    keep = abs(i + j) <= n
    i, j = i[keep] * xp.ones_like(a), j[keep] * xp.ones_like(a)
    return (r / n) * xp.stack([i + 0.5 * j, 0.75 ** 0.5 * j], -1)


def candidates(r, spins=(0,), a=None):
    t = hexgrid(r, a=a)
    xp = library(t)
    s = xp.concatenate([xp.zeros_like(t[:, :1]) + math.radians(s) for s in spins])
    return xp.concatenate([xp.concatenate([t] * len(spins)), s], 1)


def contrast(a, mask, alpha=0.3, used=None):
    """Blocks whose feature standard deviation is at least alpha times the median over blocks (over those used, if given)."""
    a = a if a.ndim == 3 else a[..., None]
    m = mask[..., None] * library(a).ones_like(a[..., :1])
    q = m.sum(1).clip(min=1)
    mu = (m * a).sum(1) / q
    sd = library(a).sqrt((m * (a - mu[:, None]) ** 2).sum(1) / q).mean(-1)
    return sd >= alpha * median(sd) if used is None else (sd >= alpha * median(sd[used])) & used


@dataclass
class Match:
    theta: np.ndarray
    conf: np.ndarray
    boxed: np.ndarray
    weight: np.ndarray
    loss: np.ndarray
