"""Velocities of transformations, and log-Euclidean operations on them.

A transformation is written phi = exp(xi) ∘ exp(v): xi = (ω, β) is the generator of its global Möbius transformation and v a
stationary velocity field in the space of the reference sphere, sampled on an icosphere. Velocities of transformations
that share their reference can be combined linearly, each part separately.
"""
import math

import numpy as np
import scipy.linalg

from . import engines
from .arrays import cast, eye, like, library, through, to_numpy
from .mesh import icosphere
from .mobius import apply, expm, inverse, unit
from .sampling import Locator, interp, sample
from .transform import Transform, read, velocity, write

ORDER = 7        # icosphere on which the velocity fields are sampled


def mobius_log(G):
    """Generator (ω, β), as 6 values, of a Möbius transformation (principal logarithm: rotation below 180 degrees)."""
    M = to_numpy(G).astype(np.float64)
    A = np.asarray(scipy.linalg.logm(M)).real
    x = np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1], *(A[:3, 3] + A[3, :3])]) / 2
    if not np.allclose(expm(x[:3], x[3:]), M, atol=1e-6):
        raise ValueError('the global transformation has no well-defined logarithm (rotation of 180 degrees)')
    return like(x, G)


def push(A, X, p):
    """Images under the Möbius transformation A of the points X and of the tangent vectors p at X."""
    t = (X @ A[3, :3] + A[3, 3])[:, None]
    Y = (X @ A[:3, :3].T + A[:3, 3]) / t
    return unit(Y), (p @ A[:3, :3].T - Y * (p @ A[3, :3])[:, None]) / t


class Velocity:
    """phi = exp(xi) ∘ exp(v). Maps points like a Transform: v(X) from the reference to the moving sphere, v.inverse(Y) back.

    xi: the 6 values (ω, β) of the global generator; v: tangent vectors at the vertices of the icosphere of the given order.
    Supports a + b, a - b, s * a and a / s; inverted() is the velocity of the inverse transformation."""

    def __init__(self, xi, v, steps=8):
        self.xi, self.v, self.steps = xi, v, steps
        self.order = round(math.log((v.shape[0] - 2) / 10, 4))
        self._locator = None

    @classmethod
    def from_transform(cls, T, order=ORDER):
        """Velocity of a Transform G ∘ exp(v) ∘ pre, for which phi = (G pre) ∘ exp(v moved by the inverse of pre)."""
        if isinstance(T, cls):
            return T
        if isinstance(T, SampledTransform):
            raise ValueError('an exponentiated transformation has no velocity any more: use the velocity it was computed from')
        ref = T.fields[0].anchors if T.fields else T.G
        X = icosphere(order, ref).V
        G, pre = (eye(4, X) if E is None else E for E in (T.G, T.pre))
        Y = apply(pre, X)
        return cls(mobius_log(G @ pre), push(inverse(pre), Y, velocity(Y, T.fields))[1], T.steps)

    def _flow(self, X, t):
        if self._locator is None:
            S = icosphere(self.order, self.v)
            self._locator = Locator(S.V, S.F, tiled=True)
        loc, f = self._locator, None

        def v(Y):
            nonlocal f
            f = loc.faces(Y, hint=f)
            p = interp(self.v, loc.F, f, loc.bary(f, Y))
            return p - (p * Y).sum(1, keepdims=True) * Y
        h = t / self.steps
        for _ in range(self.steps):
            k1 = v(X); k2 = v(unit(X + h / 2 * k1)); k3 = v(unit(X + h / 2 * k2)); k4 = v(unit(X + h * k3))
            X = unit(X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        return X

    def __call__(self, X):
        """Map points of the reference sphere to the moving sphere."""
        return through(lambda X: apply(expm(self.xi[:3], self.xi[3:]), self._flow(X, 1.0)), X, self.v)

    def inverse(self, Y):
        """Map points of the moving sphere to the reference sphere."""
        return through(lambda Y: self._flow(apply(expm(-self.xi[:3], -self.xi[3:]), Y), -1.0), Y, self.v)

    def inverted(self):
        """Velocity of the inverse transformation, whose reference is the moving sphere: phi⁻¹ = exp(-xi) ∘ exp(-v moved by
        exp(xi))."""
        S = icosphere(self.order, self.v)
        loc = Locator(S.V, S.F)
        G = expm(self.xi[:3], self.xi[3:])
        Y = apply(inverse(G), S.V)
        f, lam = loc.locate(Y)
        p = interp(self.v, S.F, f, lam)
        p = p - (p * Y).sum(1, keepdims=True) * Y
        return Velocity(-self.xi, -push(G, Y, p)[1], self.steps)

    def __add__(self, o):
        if not isinstance(o, Velocity):
            return NotImplemented
        if o.order != self.order:
            raise ValueError(f'velocities sampled on different icospheres (orders {self.order} and {o.order})')
        return Velocity(self.xi + o.xi, self.v + o.v, max(self.steps, o.steps))

    def __mul__(self, s):
        return Velocity(s * self.xi, s * self.v, max(self.steps, math.ceil(abs(s) * self.steps)))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + -o

    def __truediv__(self, s):
        return self * (1 / s)

    def to(self, device=None, dtype=None):
        return Velocity(cast(self.xi, device, dtype), cast(self.v, device, dtype), self.steps)

    def save(self, path):
        write(path, 'velocity', xi=self.xi, v=cast(self.v, dtype='float32'), steps=self.steps)

    @classmethod
    def load(cls, path, engine=None):
        T = load_transform(path, engine)
        if not isinstance(T, cls):
            raise ValueError(f'{path}: a transform, not a velocity')
        return T


class SampledTransform:
    """phi = G ∘ d, with G a Möbius transformation and d a diffeomorphism of the sphere given by the images of the vertices of
    an icosphere under d and d⁻¹, interpolated linearly. Maps points like a Transform."""

    def __init__(self, G, forward, backward):
        self.G, self.forward, self.backward = G, forward, backward
        S = icosphere(round(math.log((forward.shape[0] - 2) / 10, 4)), forward)
        self.F, self._locator = S.F, Locator(S.V, S.F)

    def __call__(self, X):
        """Map points of the reference sphere to the moving sphere."""
        return through(lambda X: apply(self.G, unit(sample(self._locator, self.forward, X))), X, self.G)

    def inverse(self, Y):
        """Map points of the moving sphere to the reference sphere."""
        return through(lambda Y: unit(sample(self._locator, self.backward, apply(inverse(self.G), Y))), Y, self.G)

    def flipped(self):
        """Numbers of icosphere triangles flipped by d and by d⁻¹ (0 if both are one-to-one)."""
        return tuple(int((library(x).linalg.det(x[self.F]) <= 0).sum()) for x in (self.forward, self.backward))

    def to(self, device=None, dtype=None):
        return SampledTransform(*(cast(x, device, dtype) for x in (self.G, self.forward, self.backward)))

    def save(self, path):
        write(path, 'sampled', G=self.G, forward=cast(self.forward, dtype='float32'), backward=cast(self.backward, dtype='float32'))


def exponentiate(v):
    """Transformation exp(xi) ∘ exp(v) of a Velocity, integrated once at the vertices of its icosphere, in both directions."""
    X = icosphere(v.order, v.v).V
    return SampledTransform(expm(v.xi[:3], v.xi[3:]), v._flow(X, 1.0), v._flow(X, -1.0))


def load_transform(path, engine=None):
    """Read a Transform, a SampledTransform or a Velocity, whichever the file holds, for the given engine (see engines.get)."""
    d = read(path)
    if d['type'] == 'transform':
        return Transform._read(d, engine)
    put = engines.get(engine).array if engine or engines.available() else np.asarray
    if d['type'] == 'velocity':
        return Velocity(put(d['xi']), put(d['v']), int(d['steps']))
    return SampledTransform(*(put(d[k]) for k in ('G', 'forward', 'backward')))


def combine(velocities, weights=None, mean=False):
    """Weighted sum of velocities (an iterable, read one at a time) or, with mean=True, their weighted mean: the log-Euclidean mean of the
    transformations. They must share their reference sphere."""
    weights = None if weights is None else list(weights)
    out, total, n = None, 0.0, 0
    for n, v in enumerate(velocities, 1):
        if weights is not None and n > len(weights):
            raise ValueError(f'more velocities than weights ({len(weights)})')
        w = 1.0 if weights is None else float(weights[n - 1])
        steps = v.steps
        v = Velocity(w * v.xi, w * v.v, steps)
        out, total = v if out is None else out + v, total + w
    if out is None or (weights is not None and n != len(weights)):
        raise ValueError(f'{n} velocities for {0 if weights is None else len(weights)} weights')
    if not mean:
        return Velocity(out.xi, out.v, max(out.steps, math.ceil(out.steps * (sum(map(abs, weights)) if weights else n))))
    if abs(total) < 1e-12:
        raise ValueError('the weights of a mean cannot sum to zero')
    return Velocity(out.xi / total, out.v / total, out.steps)
