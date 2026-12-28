"""The heavy steps of the registration with PyTorch, on a CPU or a GPU. jax_engine.py has the same functions."""
import sys

import torch
from torch.func import jvp, vmap

from . import engines, metrics
from .arrays import cast, solve
from .fusion import _pos, neighbourhoods
from .mesh import adjacency, count, rings, spacing
from .mobius import apply, expm, frames, inverse, rodrigues, skew, theta_to_generator
from .sampling import Locator, interp
from .sampling import sample as _sample
from .search import AMAX, BOX_FACTOR, DOF, LM_ITERS, Match, candidates, contrast
from .transform import PolyField as Field  # noqa: F401


def array(x, device=None, dtype='float64'):
    """x as a tensor of the engine; device: 'cpu' or 'gpu'."""
    device = device and engines.device(sys.modules[__name__], str(device))
    return cast(x.detach() if torch.is_tensor(x) else torch.as_tensor(x), device or (x.device if torch.is_tensor(x) else 'cpu'), dtype)


def threads(n=None):
    """Number of CPU threads, set first if n is given."""
    if n:
        torch.set_num_threads(n)
    return torch.get_num_threads()


def gpu():
    """The kind of GPU that PyTorch can use: 'cuda' (NVIDIA, AMD), 'mps' (Apple) or None."""
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None


def precisions(device='cpu'):
    return ('float32',) if device != 'cpu' and gpu() == 'mps' else ('float64', 'float32')


def sample(V, F, D, y):
    """The maps D of the mesh (V, F) at the points y."""
    return _sample(Locator(V, F), D, y)


def _linsolve(H, g):
    return solve(H, g) if H.device.type == 'mps' else torch.linalg.solve(H, g)   # very slow on Apple GPUs


# rotation search

def similarity(a, b, w, metric='cc', on=None):
    """Similarity of whole maps, to maximise: correlation, squared correlation or minus the mean squared difference; on: where they are compared."""
    if on is not None:
        m = on[..., None].to(a.dtype)
        q = m.sum(-2, keepdim=True).clamp(min=1)
        if metric != 'mse':
            a, b = a - (m * a).sum(-2, keepdim=True) / q, b - (m * b).sum(-2, keepdim=True) / q
        a, b = a * m, b * m   # their means are zero
        if metric == 'mse':
            return -(((a - b) ** 2).sum(-2) / q[..., 0, :] * w).sum(-1) / w.sum()
    if metric == 'mse':
        return -(((a - b) ** 2).mean(-2) * w).sum(-1) / w.sum()
    a, b = a - a.mean(-2, keepdim=True), b - b.mean(-2, keepdim=True)
    c = (a * b).sum(-2) / (a.norm(dim=-2) * b.norm(dim=-2)).clamp(min=1e-30)
    return ((c ** 2 if metric == 'cc2' else c) * w).sum(-1) / w.sum()


def search_rotations(W, Rw, Mw, cand, w, symmetric=False, metric='cc', masked=False, budget=1 << 22):
    """Similarity of the maps Rw and Mw of the icosphere W for each rotation vector of cand; masked: their last column is a mask."""
    least = 0.5 * min((x[:, -1] >= 0.5).sum() for x in (Rw, Mw)) if masked else 0
    def score(a, b):
        if not masked:
            return similarity(a, b, w, metric)
        on = (a[..., -1] >= 0.5) & (b[..., -1] >= 0.5)
        return torch.where(on.sum(-1) >= least, similarity(a[..., :-1], b[..., :-1], w, metric, on), -torch.inf)
    loc, sc, rotation = Locator(W.V, W.F), [], lambda c: expm(c, torch.zeros_like(c))
    for c in cand.split(max(1, budget // W.V.shape[0])):
        if symmetric:
            H = rotation(c / 2)
            sc.append(score(_sample(loc, Rw, apply(inverse(H), W.V)), _sample(loc, Mw, apply(H, W.V))))
        else:
            sc.append(score(Rw.expand(len(c), *Rw.shape), _sample(loc, Mw, apply(rotation(c), W.V))))
    return torch.cat(sc)


# blocks

class Blocks:
    """The blocks of a level: the q-rings of their centres, the first count(k) vertices of the working mesh W."""

    def __init__(self, W, k, q=3, metric='cc'):
        V = W.V / W.V.norm(dim=1, keepdim=True)
        self.V, self.F, self.k, self.q, self.dof, self.h = V, W.F, k, q, DOF, spacing(k)
        c = torch.arange(count(k), device=W.F.device)
        idx, self.mask = rings(adjacency(W.F, V.shape[0]), c, q)
        self.idx, self.full, self.used = torch.where(self.mask, idx, c[:, None]), self.mask, None
        self.centres, self.P, self.frames = V[c], V[self.idx], frames(V[c])
        self.locator = Locator(V, W.F, tiled=True)
        self.hints, self._zero, self._cand, self.metric = {}, None, None, metrics.METRICS[metric] if isinstance(metric, str) else metric

    def restrict(self, valid):
        """Leave out the vertices that are not valid, and the blocks centred there or with less than half of their vertices."""
        self.mask = self.full & valid[self.idx]
        self.inside = valid[:self.n]
        self.used = self.inside & (2 * self.mask.sum(1) >= self.full.sum(1))

    @property
    def n(self):
        return self.idx.shape[0]

    def score(self, a, D, weights=None):
        """Similarity of the blocks where they are."""
        return self.residual(a, D, a.new_zeros(self.n, self.dof), weights=weights)[1]

    def _b(self, x, theta):
        return x.reshape(x.shape[0], *(1,) * (theta.ndim - 2), *x.shape[1:])

    def omega_beta(self, theta, sl=slice(None)):
        theta = torch.cat([theta, theta.new_zeros(*theta.shape[:-1], 1)], -1)
        return theta_to_generator(theta, self._b(self.frames[sl], theta))

    def generators(self, theta):
        return torch.cat(self.omega_beta(theta), -1)

    def points(self, theta, sl=slice(None)):
        w, _ = self.omega_beta(theta, sl)
        return apply(rodrigues(w), self._b(self.P[sl], theta))

    def values(self, Mw, y, f=None, hint=None):
        Mw = Mw if Mw.ndim == 2 else Mw[:, None]
        f = self.locator.faces(y, hint=hint) if f is None else f
        return interp(Mw, self.F, f, self.locator.bary(f, y))

    def sample(self, values, y, key):
        f = self.hints[key] = self.locator.faces(y, hint=self.hints.get(key))
        return interp(values, self.F, f, self.locator.bary(f, y))

    def faces(self, theta, y, sl=slice(None), hint=None):
        if hint is None and sl == slice(None) and theta.shape == (self.n, self.dof) and not theta.any():
            self._zero = self.locator.faces(y) if self._zero is None else self._zero
            return self._zero
        return self.locator.faces(y, hint=hint)

    def reference(self, Rw):
        Rw = Rw if Rw.ndim == 2 else Rw[:, None]
        return Rw[self.idx]

    def residual(self, a, Mw, theta, f=None, sl=slice(None), weights=None, hint=None, y=None):
        y = self.points(theta, sl) if y is None else y
        b = self.values(Mw, y, self.faces(theta, y, sl, hint) if f is None else f)
        return self.metric(self._b(a[sl], theta), b, self._b(self.mask[sl], theta), weights)

    @torch.no_grad()
    def discrete(self, a, Mw, cand, weights=None, budget=1 << 20):
        step = max(1, budget // (cand.shape[0] * self.idx.shape[1]))
        hit = self._cand is not None and self._cand[0].shape == cand.shape and torch.equal(self._cand[0], cand)
        best, fb, fs = [], [], self._cand[1] if hit else []
        for i, s in enumerate(range(0, self.n, step)):
            sl = slice(s, s + step)
            th = cand.expand(min(step, self.n - s), *cand.shape)
            y = self.points(th, sl)
            if not hit:
                fs.append(self.locator.faces(y))
            k = (self.residual(a, Mw, th, fs[i], sl, weights, y=y)[0] ** 2).sum(-1).argmin(1)
            best.append(cand[k])
            fb.append(fs[i][torch.arange(len(k), device=k.device), k])
        self._cand = (cand.clone(), fs)
        return torch.cat(best), torch.cat(fb)

    def bounds(self, r, amax, dtype=torch.float64):
        return torch.tensor([1.5 * r, 1.5 * r, amax], dtype=dtype, device=self.V.device)

    def lm(self, a, Mw, theta, hi, iters=8, mu=1e-3, weights=None, hint=None):
        res = lambda t, f: self.residual(a, Mw, t, f, weights=weights)[0]
        eye = torch.eye(self.dof, dtype=theta.dtype, device=theta.device)
        tang = eye[:, None].expand(self.dof, *theta.shape)
        theta = theta.clamp(-hi, hi)
        f = self.faces(theta, self.points(theta), hint=hint)
        loss = (res(theta, f) ** 2).sum(-1)
        mu = torch.full_like(loss, mu)
        for _ in range(iters):
            r, J = vmap(lambda v: jvp(lambda t: res(t, f), (theta,), (v,)), out_dims=(None, -1))(tang)
            H, g = J.transpose(-1, -2) @ J, (J.transpose(-1, -2) @ r[..., None])[..., 0]
            d = H.diagonal(dim1=-2, dim2=-1)
            d = d.clamp(min=1e-9 * d.amax(-1, keepdim=True).clamp(min=1e-30))
            step = _linsolve(H + (mu[:, None] * d + 1e-12)[..., None] * eye, g)
            new = (theta - step).clamp(-hi, hi)
            fn = self.locator.faces(self.points(new), f)
            ln = (res(new, fn) ** 2).sum(-1)
            ok = ln < loss
            theta, loss, mu = torch.where(ok[:, None], new, theta), torch.where(ok, ln, loss), torch.where(ok, mu / 3, mu * 4)
            f = torch.where(ok[:, None], fn, f)
        return theta.detach(), loss.detach(), f

    def match(self, Rw, Mw, r, spins=(0,), keep=None, iters=LM_ITERS, amax=AMAX, box_factor=BOX_FACTOR, alpha=0.3, discrete=0.5,
              weights=None):
        """Match every block of Rw in Mw within the radius r. The weight of a block is its similarity score, halved if the
        solution reaches the search bounds, and zero for low-contrast blocks."""
        a = self.reference(Rw)
        keep = contrast(a, self.mask, alpha, self.used) if keep is None else keep
        theta, f = a.new_zeros(self.n, self.dof), None
        if r > discrete * self.h:
            theta, f = self.discrete(a, Mw, candidates(r, spins, a), weights)
        hi = self.bounds(r, amax, a.dtype)
        theta, loss, f = self.lm(a, Mw, theta, hi, iters, weights=weights, hint=f)
        with torch.no_grad():
            conf = self.residual(a, Mw, theta, weights=weights, hint=f)[1]
        boxed = (theta.abs() >= hi * (1 - 1e-6)).any(-1)
        w = conf * torch.where(boxed, box_factor, 1.0).to(conf.dtype) * keep
        return Match(theta, conf, boxed, w, loss)


# variant B: 4-dof Möbius regression (rotation + dilation along the direction of the centre) on each neighbourhood

def arc(Y, Q):
    """Tangent-length vector from Q to Y (chord rescaled to the geodesic distance)."""
    d = Y - Q
    n = d.norm(dim=-1, keepdim=True)
    return d * torch.where(n > 1e-12, 2 * torch.asin((n / 2).clamp(max=1)) / n.clamp(min=1e-12), 1.0)


def _omega_beta(p, n):
    return p[..., :3], p[..., 3:4] * n


def _lift(X, Q, n):
    B = -skew(X)
    T = torch.eye(3, dtype=X.dtype, device=X.device) - X[..., :, None] * X[..., None, :]
    B = torch.cat([B, T @ n[:, None, :, None]], -1)
    c = (Q * X).sum(-1, keepdim=True).clamp(-1, 1)
    t = Q - c * X
    return B, t * (torch.acos(c) / _pos(t.norm(dim=-1, keepdim=True)))


def _solve(H, g, ridge):
    I = torch.eye(H.shape[-1], dtype=H.dtype, device=H.device)
    d = H.diagonal(dim1=-2, dim2=-1).mean(-1)
    return _linsolve(H + (ridge * d.clamp(min=1e-30) + 1e-18)[:, None, None] * I, g)


def fit_mobius(X, Q, lam, n, iters=2, ridge=1e-6, err=True, lift=None):
    """Weighted fit of one Möbius transformation per neighbourhood mapping the points X onto Q: linear start in the
    tangent space, then Gauss-Newton on the geodesic residuals."""
    B, u = _lift(X, Q, n) if lift is None else lift
    BtL = B.mT * lam[..., None, None]
    p = _solve((BtL @ B).sum(1), (BtL @ u[..., None])[..., 0].sum(1), ridge)
    res = lambda p: arc(apply(expm(*_omega_beta(p, n)), X), Q)
    tang = torch.eye(4, dtype=X.dtype, device=X.device)[:, None].expand(4, *p.shape)
    for _ in range(iters):
        r, J = vmap(lambda v: jvp(res, (p,), (v,)), out_dims=(None, -1))(tang)
        JtL = J.mT * lam[..., None, None]
        p = p - _solve((JtL @ J).sum(1), (JtL @ r[..., None])[..., 0].sum(1), ridge)
    return p, (res(p) ** 2).sum(-1) if err else None


class Neighbourhoods:
    def __init__(self, centres, iters=2, passes=1, chunk=1024):
        self.S, self.Sm = neighbourhoods(centres)
        self.iters, self.passes, self.chunk = iters, passes, chunk

    def __call__(self, P, m, sigma_o=3.0):
        """Generators and confidences (fraction of the block weight kept by the robust pass) of the neighbourhood fits."""
        Y, lam = P.points(m.theta), m.weight[:, None] * P.mask
        out, conf = [], []
        for s in range(0, P.n, self.chunk):
            S, Sm, n = self.S[s:s + self.chunk], self.Sm[s:s + self.chunk], P.centres[s:s + self.chunk]
            X, Q, valid = P.P[S].flatten(1, 2), Y[S].flatten(1, 2), (P.mask[S] & Sm[..., None]).flatten(1)
            l = lam[S].flatten(1) * valid
            lift = _lift(X, Q, n)
            p, e = fit_mobius(X, Q, l, n, self.iters, err=self.passes > 0, lift=lift)
            for i in range(self.passes):
                eb = (l * e).sum(1, keepdim=True) / _pos(l.sum(1, keepdim=True))
                l = l * torch.exp(-e / _pos(sigma_o * eb))
                p, e = fit_mobius(X, Q, l, n, self.iters, err=i < self.passes - 1, lift=lift)
            out.append(torch.cat(_omega_beta(p, n), -1))
            conf.append(l.sum(1) / valid.sum(1).clamp(min=1))
        return torch.cat(out), torch.cat(conf)
