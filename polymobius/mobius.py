"""Möbius transformations of the unit sphere, written as 4x4 Lorentz matrices acting on homogeneous coordinates.

A generator is a pair (ω, β) of a rotation vector ω and a dilation vector β. Its infinitesimal action on a point x of the
sphere is the tangent vector ξ(x) = ω × x + β − (β·x) x.
"""
import scipy.linalg

from .arrays import cross, eye, is_torch, library, like

ETA = (1.0, 1.0, 1.0, -1.0)


def unit(X):
    return X / library(X).linalg.norm(X, axis=-1, keepdims=True)


def skew(w):
    xp = library(w)
    x, y, z, o = w[..., 0], w[..., 1], w[..., 2], xp.zeros_like(w[..., 0])
    return xp.stack([xp.stack([o, -z, y], -1), xp.stack([z, o, -x], -1), xp.stack([-y, x, o], -1)], -2)


def generator(omega, beta):
    """Lie algebra element of the Lorentz group for the rotation vector ω and the dilation vector β."""
    xp = library(omega)
    top = xp.concatenate([skew(omega), beta[..., :, None]], -1)
    return xp.concatenate([top, xp.concatenate([beta, xp.zeros_like(beta[..., :1])], -1)[..., None, :]], -2)


def expm(omega, beta):
    A = generator(omega, beta)
    if is_torch(A) and A.device.type != 'mps':
        return library(A).linalg.matrix_exp(A)
    return series(A) if is_torch(A) else scipy.linalg.expm(A)


def series(A, terms=12, squarings=3):
    """Matrix exponential by scaling and squaring, for the devices without one."""
    A = A / 2 ** squarings
    E = T = eye(A.shape[-1], A) + 0 * A
    for k in range(1, terms):
        T = T @ A / k
        E = E + T
    for _ in range(squarings):
        E = E @ E
    return E


def rodrigues(w):
    """Rotation by the rotation vector w, as a 4x4 matrix (closed form, stable for small angles)."""
    xp = library(w)
    t2 = (w * w).sum(-1)[..., None, None]
    small = t2 < 1e-8
    t = xp.sqrt(xp.where(small, xp.ones_like(t2), t2))
    A = xp.where(small, 1 - t2 / 6, xp.sin(t) / t)
    B = xp.where(small, 0.5 - t2 / 24, (1 - xp.cos(t)) / xp.where(small, xp.ones_like(t2), t2))
    K = skew(w)
    R = eye(3, w) + A * K + B * (K @ K)
    top = xp.concatenate([R, xp.zeros_like(R[..., :1])], -1)
    bottom = xp.concatenate([xp.zeros_like(R[..., :1, :]), xp.ones_like(R[..., :1, :1])], -1)
    return xp.concatenate([top, bottom], -2)


def inverse(E):
    eta = like(ETA, E)
    return eta[:, None] * E.swapaxes(-1, -2) * eta


def apply(E, X):
    """Apply the Möbius transformation E to the points X of the unit sphere."""
    H = (X[..., None, :] * E[..., None, :3, :3]).sum(-1) + E[..., None, :3, 3]
    T = (X * E[..., None, 3, :3]).sum(-1, keepdims=True) + E[..., None, 3, 3:]
    return unit(H / T)


def xi(omega, beta, X):
    """Tangent vector of the generator (ω, β) at the points X."""
    return cross(library(X).broadcast_to(omega, X.shape), X) + beta - (beta * X).sum(-1, keepdims=True) * X


def frames(n, ref=None):
    """Orthonormal frames (e1, e2, n) around the unit normals n."""
    xp = library(n)
    if ref is None:
        ref = xp.where(abs(n[..., 2:]) < 0.9, like([0.0, 0.0, 1.0], n), like([1.0, 0.0, 0.0], n))
    e1 = unit(ref - (ref * n).sum(-1, keepdims=True) * n)
    return xp.stack([e1, cross(n, e1), n], -2)


def theta_to_generator(theta, fr):
    """Generator (ω, β) of the local parameters theta: translation (two components in the tangent plane), spin about the normal
    and dilation along the normal."""
    e1, e2, n = (fr[..., i, :] for i in range(3))
    t = theta[..., 0:1] * e1 + theta[..., 1:2] * e2
    return cross(n, t) + theta[..., 2:3] * n, theta[..., 3:4] * n
