"""Registration of two spherical surfaces.

The transformation is phi = G ∘ exp(v) (forward) or H ∘ exp(v) ∘ H with H = G^(1/2) (symmetric), where G is a global
Möbius transformation and v = sum_l v_l the sum of the velocity fields of the local levels. G is found first (rotation
search, then the global level); each local level then adds a field, starting from zero, with G and the coarser fields fixed.
Each iteration of a level matches the blocks through the current transformation, fuses their updates into the
generators at the block centres (variant A or B), smooths the accumulated generators and, if needed, halves the update locally so that no
triangle of the meshes flips.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import config as cfgmod, engines
from .arrays import arange, copy, cross, eye, is_torch, library, like, where1, zeros
from .fusion import BlockKernel, _pos, fuse, update_norm, welsch
from .masks import INSIDE, check, fill
from .mesh import edges, icosphere, spacing, vertex_areas
from .mobius import apply, expm, inverse, skew, unit
from .sampling import Locator, Neighbors, gaussian, sample
from .search import contrast as contrast_mask
from .surface import Surface
from .transform import Memo, Transform, flow

FRAME_STEPS, FRAME_ORDER = 4, 2      # flow integration while registering (midpoint, 4 steps)
FINAL_STEPS, FINAL_ORDER = 8, 4      # flow integration of the returned transformation (Runge-Kutta 4, 8 steps)


def rotation_log(G):
    xp, R = library(G), G[:3, :3]
    v = xp.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    a = xp.arccos(((R.diagonal().sum() - 1) / 2).clip(-1, 1))
    return v * (a / (2 * xp.sin(a))) if a > 1e-8 else v / 2


def rotation(w):
    return expm(w, library(w).zeros_like(w))


def half(G, iters=40):
    """Square root of a Möbius transformation (closed form for rotations, Denman-Beavers iteration otherwise)."""
    if abs(G[3, :3]).max() < 1e-14:
        return rotation(rotation_log(G) / 2)
    Y, Z, inv = G, eye(4, G), library(G).linalg.inv
    for _ in range(iters):
        Y, Z = (Y + inv(Z)) / 2, (Z + inv(Y)) / 2
    return Y


class Frame:
    """The transformation being estimated: G and the level fields. In symmetric mode a point x of the halfway space
    corresponds to H ∘ exp(v/2)(x) on the moving sphere and to H^-1 ∘ exp(-v/2)(x) on the reference sphere."""

    def __init__(self, G=None, fields=(), symmetric=False, steps=FRAME_STEPS, order=FRAME_ORDER):
        self.G, self.fields, self.symmetric, self.steps, self.order = G, list(fields), symmetric, steps, order
        self.memo = Memo()

    def _G(self, X):
        return eye(4, X) if self.G is None else self.G

    def points(self, X):
        """Where the points X of the halfway (symmetric) or reference (forward) space fall on the reference and moving spheres."""
        if not self.symmetric:
            return None, Transform(self.G, self.fields, self.steps, self.order)(X)
        H = half(self._G(X))
        return (apply(inverse(H), flow(X, self.fields, -0.5, self.steps, self.order)),
                apply(H, flow(X, self.fields, 0.5, self.steps, self.order)))

    def move(self, omega, beta=None):
        G, E = self._G(omega), rotation(omega) if beta is None else expm(omega, beta)
        if self.symmetric:
            H = half(G)
            self.G = H @ E @ H
        else:
            assert not self.fields, 'the global step must come before any field'
            self.G = G @ E

    def transform(self, steps=FINAL_STEPS, order=FINAL_ORDER):
        if self.symmetric and self.G is not None:
            H = half(self.G)
            return Transform(H, self.fields, steps, order, pre=H, memo=self.memo)
        return Transform(self.G, self.fields, steps, order, memo=self.memo)


# rotation search

def rotation_grid(radius, step, center=None, a=None):
    """Rotation vectors on a grid, within the radius around the center; a: an array of the library to use."""
    a = np.zeros(1) if a is None else a
    xp, n = library(a), int(radius / step + 1e-9)
    g = arange(n + 1, a, -n) * xp.ones_like(a[:1]) * step
    w = xp.stack(xp.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    w = w[xp.linalg.norm(w, axis=1) <= radius + 1e-9]
    return like(w if center is None else center + w, a)


def rotation_search(R, M, Rd, Md, weights=None, symmetric=False, max_angle=180.0, stages=((12.0, 8.0, 3), (3.0, 4.0, 4)), metric='cc', engine=None, masks=(None, None)):
    """Exhaustive search of the rotation maximising the similarity of the smoothed maps: each stage searches a grid of
    rotation vectors (step in degrees) on maps smoothed by the given width (degrees) and resampled on an icosphere,
    around the best rotation of the previous stage (the first stage covers all rotations up to max_angle)."""
    engine = engine or engines.get()
    w = like(weights if weights is not None else [1.0] * Rd.shape[1], R.V)
    best, radius, score, masked = zeros(3, R.V), math.radians(max_angle), None, any(m is not None for m in masks)
    for step, sig, k in stages:
        W = icosphere(k, R.V)
        Rw, Mw = (resample(S, D, W, math.radians(sig), engine, m, masked) for S, D, m in zip((R, M), (Rd, Md), masks))
        cand = rotation_grid(radius, math.radians(step), None if score is None else best, R.V[0])
        sc = engine.search_rotations(W, Rw, Mw, cand, w, symmetric, metric, masked)
        i = int(sc.argmax())
        best, score, radius = cand[i], float(sc[i]), math.radians(step)
        if score == -math.inf:
            raise ValueError('the masks do not overlap enough')
    if metric == 'mse':   # between 0 and 1, like the score of the blocks
        Rw = Rw[Rw[:, -1] >= 0.5][:, :-1] if masked else Rw
        score = math.exp(score / max(float((((Rw - Rw.mean(0)) ** 2).mean(0) * w).sum() / w.sum()), 1e-30))
    return rotation(best), score


def resample(S, D, W, s, engine, mask=None, masked=False):
    """The maps D of the surface S, smoothed by a Gaussian of width s and resampled on the vertices of W. With a mask, they are smoothed over it
    only and extended outside, and the mask is added as a last column (ones if only the other surface has one)."""
    if mask is not None:
        X = resample(S, library(D).concatenate([D * mask[:, None], mask[:, None]], 1), W, s, engine)
        known = X[:, -1] > 0
        X = X[:, :-1] / X[:, -1:].clip(min=float(library(X).finfo(X.dtype).tiny))
        return library(X).concatenate([fill(W.F, known, X), engine.sample(S.V, S.F, mask[:, None], W.V)], 1)
    if masked:
        X = resample(S, D, W, s, engine)
        return library(X).concatenate([X, library(X).ones_like(X[:, :1])], 1)
    E = edges(S.F)
    if library(S.V).linalg.norm(S.V[E[:, 0]] - S.V[E[:, 1]], axis=1).mean() <= s:
        return gaussian(S.V, S.F, D, W.V, s)
    return gaussian(W.V, W.F, engine.sample(S.V, S.F, D, W.V), W.V, s)


# global level

def global_fit(L, centres, lam, sigma_o=3.0, passes=1):
    """Robust least-squares fit of one Möbius generator (rotation ω, dilation β) to the block rotations: ω_i ≈ ω + x_i × β."""
    xp = library(L)
    A = xp.concatenate([xp.broadcast_to(eye(3, L), (len(centres), 3, 3)), skew(centres)], -1)
    y = L[:, :3]
    def solve(lam):
        AtA, Aty = (lam[:, None, None] * A.swapaxes(1, 2) @ A).sum(0), (lam[:, None] * (A.swapaxes(1, 2) @ y[..., None])[..., 0]).sum(0)
        return xp.linalg.solve(AtA + 1e-12 * AtA.diagonal().sum() * eye(6, L), Aty)
    x = solve(lam)
    for _ in range(passes):
        lam = welsch(y, A @ x, lam, sigma_o)
        x = solve(lam)
    return x


# fold guard

def _det(V, F):
    T = V[F]
    return (cross(T[:, 0], T[:, 1]) * T[:, 2]).sum(-1) if is_torch(V) and V.device.type == 'mps' else library(V).linalg.det(T)   # very slow there


def cap_spin(L, centres, limit):
    s = (L[:, :3] * centres).sum(1)
    return library(L).concatenate([L[:, :3] + (s.clip(-limit, limit) - s)[:, None] * centres, L[:, 3:]], 1)


class Guard:
    """Tracks the triangles of the meshes (reference, and moving in symmetric mode) mapped by the current transformation:
    bad() are those whose orientation is lost (determinant below margin times the original) and were not already."""

    def __init__(self, frame, meshes, margin=0.0, steps=None, order=None, base=None):
        self.frame, self.meshes, self.steps, self.order = frame, meshes, steps or frame.steps, order or frame.order
        self.ref = [margin * _det(V, F).clip(min=0) for V, F, _ in meshes]
        self.Y, self.pts = [None] * len(meshes), [None] * len(meshes)
        self.update()
        self.base = self.bad(False) if base is None else base

    def _key(self, V, inv):
        fr = self.frame
        if fr.symmetric and fr.G is not None:
            H = half(fr.G)
            pre, post = (inverse(H), inverse(H)) if inv else (H, H)
        else:
            pre, post = (inverse(fr.G), None) if inv and fr.G is not None else (None, None if inv else fr.G)
        return V, pre, post, fr.fields, -1.0 if inv else 1.0, self.steps, self.order

    def _map(self, V, inv):
        _, pre, post, fields, t, steps, order = self._key(V, inv)
        rec = []
        X = V if pre is None else apply(pre, V)
        X = flow(X, fields, t, steps, order, rec)
        return (X if post is None else apply(post, X)), (library(X).stack(rec) if rec else X[None])

    def save(self):
        for i, (V, F, inv) in enumerate(self.meshes):
            self.frame.memo.put((copy(self.Y[i]), copy(self.pts[i])), *self._key(V, inv))

    def update(self, centres=None, support=None):
        """Remap the meshes: all vertices, or only those whose flow passes near the given centres."""
        for i, (V, F, inv) in enumerate(self.meshes):
            if centres is None or self.Y[i] is None:
                hit = self.frame.memo.get(*self._key(V, inv))
                if hit is None:
                    self.Y[i], self.pts[i] = self._map(V, inv)
                    self.frame.memo.put((copy(self.Y[i]), copy(self.pts[i])), *self._key(V, inv))
                else:
                    self.Y[i], self.pts[i] = copy(hit[0]), copy(hit[1])
                continue
            if not len(centres):
                continue
            nb, X = Neighbors(centres, support), self.pts[i].reshape(-1, 3)
            c, xp = where1(nb.near(X)), library(X)
            idx = xp.unique(xp.concatenate([u[nb.pairs(X[u])[0]] % V.shape[0] for u in (c[j:j + (1 << 18)] for j in range(0, max(1, len(c)), 1 << 18))]))
            if len(idx):
                self.Y[i][idx], self.pts[i][:, idx] = self._map(V[idx], inv)

    def bad(self, new=True):
        out = [_det(Y, F) <= r for Y, (V, F, _), r in zip(self.Y, self.meshes, self.ref)]
        return [b & ~c for b, c in zip(out, self.base)] if new else out

    def centroids(self, bad):
        return library(self.Y[0]).concatenate([unit(m[0][m[1][b]].mean(1)) for m, b in zip(self.meshes, bad)])


def unfolded(meshes):
    return [_det(V, F) <= 0 for V, F, _ in meshes]


def damp(gd, centres, fld, old, new, radius, halvings=2, scale=None, fresh=False):
    """Set fld.L = old + scale (new - old), halving the scale of the centres near new flips (up to `halvings` times, then
    zero) until no new flip remains."""
    n, xp = 0, library(new)
    if scale is None:
        scale, fld.L = xp.ones_like(new[:, 0]), new
    else:
        scale = copy(scale)
        fld.L = old + scale[:, None] * (new - old)
    if not fresh:
        gd.update()
    bad = gd.bad()
    while any(x.any() for x in bad):
        n += 1
        hit = zeros(len(scale), scale, bool)
        hit[Neighbors(centres, radius).pairs(gd.centroids(bad))[1]] = True
        if not scale[hit].any():
            if radius > math.pi:
                scale, fld.L = 0 * scale, old
                gd.update()
                break
            radius *= 2
        before = copy(scale)
        scale[hit] = xp.where(scale[hit] > 0.5 ** halvings, scale[hit] / 2, 0.0)
        fld.L = old + scale[:, None] * (new - old)
        gd.update(centres[scale != before], fld.support)
        bad = gd.bad()
    if n:
        gd.save()
    return scale, n


# one level

def _images(P, Rw, Mw, frame):
    ref, mov = frame.points(P.V)
    return Rw if ref is None else P.sample(Rw, ref, 'ref'), P.sample(Mw, mov, 'mov')


def _cc(P, a, b, keep, weights):
    return float(P.score(a, b, weights)[keep].mean())


def run(engine, P, Rw, Mw, frame, fld=None, variant='B', iterations=10, spins=(0,), spin_max=None, sigma_fusion=0.6, sigma_elastic=0.6,
        sigma_outlier=3.0, fade=0.22, contrast=0.3, radius_start=1.0, radius_decay=0.7, radius_min=0.25, radius_discrete=0.5,
        stop_update=0.05, stop_quantile=0.95, stop_cc=1e-3, weights=None, guard=(), guard_halvings=2, guard_margin=0.05,
        final_steps=(FINAL_STEPS, FINAL_ORDER), progress=None, masked=False):
    """Iterations of one level: the global level (fld is None) updates G, a local level updates the generators of fld."""
    h = P.h
    if fld is not None:
        blend, elastic = BlockKernel(P.centres, sigma_fusion * h), BlockKernel(P.centres, sigma_elastic * h)
    r, prev, hist, done = radius_start * h, None, [], False
    gd = Guard(frame, guard, guard_margin) if fld is not None and guard else None
    L0, prior = None if fld is None else copy(fld.L), None
    nbh = engine.Neighbourhoods(P.centres) if fld is not None and variant == 'B' else None
    if gd is not None:
        reach = 3 * fld.sigma
        start = [a | b for a, b in zip(unfolded(guard), Guard(frame, guard, 0.0, *final_steps).base)]
    for it in range(iterations + 1):
        if progress:
            progress(it, iterations)
        Rt, Mt = _images(P, Rw, Mw, frame)
        if masked:   # where both masks are now
            P.restrict((Rt[:, -1] >= 0.5) & (Mt[:, -1] >= 0.5))
            Rt, Mt = Rt[:, :-1], Mt[:, :-1]
            if not P.used.any():
                raise ValueError('the masks leave too little to compare')
        pairs = [(Rt, Mt), (Mt, Rt)] if frame.symmetric else [(Rt, Mt)]
        refs = [P.reference(a) for a, _ in pairs]
        keeps = [contrast_mask(a, P.mask, contrast, P.used) for a in refs]
        cc = sum(_cc(P, a, b, k, weights) for a, (_, b), k in zip(refs, pairs, keeps)) / len(pairs)
        if done or it == iterations or (prev is not None and cc - prev < stop_cc):
            hist.append(dict(iteration=it, cc=cc))
            break
        ms = [P.match(a, b, r, spins, keep=k, discrete=radius_discrete, weights=weights) for (a, b), k in zip(pairs, keeps)]
        Ls = [P.generators(m.theta) for m in ms]
        if fld is None:
            xs = [global_fit(L, P.centres, m.weight, sigma_outlier) for L, m in zip(Ls, ms)]
            x = xs[0] if len(xs) == 1 else (xs[0] - xs[1]) / 2
            frame.move(x[:3], x[3:])
            upd = float(library(x).linalg.norm(x)) / h
        else:
            fits = [nbh(P, m, sigma_outlier) if nbh else (L, m.weight) for L, m in zip(Ls, ms)]
            if masked:
                fits = [(L, w * P.inside) for L, w in fits]
            dLs = [fuse(blend, L, w, fade, sigma_outlier)[0] for L, w in fits]
            dL = dLs[0] if len(dLs) == 1 else (dLs[0] - dLs[1]) / 2
            if masked:   # outside the masks, the generators are interpolated from those inside
                dL = fill(icosphere(P.k, P.centres).F, P.inside, dL)
            old = fld.L
            new = elastic(old + dL)
            if spin_max is not None:
                new = cap_spin(new, P.centres, math.radians(spin_max))
            if gd is None:
                fld.L, scale, halved = new, library(dL).ones_like(dL[:, 0]), 0
            else:
                scale, halved = damp(gd, P.centres, fld, old, new, reach, guard_halvings, prior)
                prior = (2 * scale).clip(0.5 ** guard_halvings, 1)
            dL = scale[:, None] * dL
            size = update_norm(P.centres, dL)
            upd = float(library(dL).quantile(size[P.inside] if masked else size, stop_quantile)) / h
        hist.append(dict(iteration=it, radius=r / h, cc=cc, update=upd, kept=int(keeps[0].sum()), boxed=int(ms[0].boxed.sum()),
                         **({'halved': halved, 'damped': int((scale < 1).sum())} if gd is not None else {})))
        r, prev, done = max(radius_decay * r, radius_min * h), cc, upd < stop_update
    if gd is not None:   # final check with the integration of the returned transformation
        t = time.time()
        fin = Guard(frame, guard, guard_margin, *final_steps, base=start)
        s2, halved = damp(fin, P.centres, fld, L0, fld.L, reach, guard_halvings, fresh=True)
        hist[-1].update(final_halved=halved, repair_seconds=time.time() - t, repair_damped=int((s2 < 1).sum()))
    return hist


# registration

@dataclass
class Result:
    transform: Transform     # maps points of the reference sphere to the moving sphere; .inverse() the other way
    levels: list             # per level: settings, time and the history of its iterations
    seconds: float
    init: dict = field(default_factory=dict)
    variant: str = 'B'
    symmetric: bool = True
    metric: str = 'cc'
    cc: dict = field(default_factory=dict)   # per feature: correlation of the maps on the reference vertices, before and after
    mobius: Transform = None    # the global Möbius transformation alone (H ∘ H in symmetric mode)
    rotation: Transform = None  # the rotation found by the search alone (None without search)
    engine: str = 'jax'
    device: str = 'cpu'
    dtype: str = 'float64'


def similarity(R, M, Rd, Md, T=None, masks=(None, None)):
    """Correlation of each feature map of R with that of M resampled at T(vertices of R) (identity if T is None), weighted
    by the vertex areas of the unit sphere R: one value per column of Rd and Md."""
    X = unit(R.V)
    Y = X if T is None else T(X)
    m = sample(Locator(unit(M.V), M.F), Md, Y)
    w = vertex_areas(X, R.F)[:, None]
    if masks[0] is not None:
        w = w * masks[0][:, None]
    if masks[1] is not None:
        w = w * (sample(Locator(unit(M.V), M.F), masks[1], Y) >= INSIDE)[:, None]
    w = w / w.sum()
    a, b = Rd - (w * Rd).sum(0), m - (w * m).sum(0)
    return ((w * a * b).sum(0) / _pos(library(w).sqrt((w * a * a).sum(0) * (w * b * b).sum(0)))).tolist()


def dtype_name(x):
    """'float64' or 'float32' from a string or a type of NumPy or PyTorch."""
    s = 'float64' if x is None else x if isinstance(x, str) else str(x).split('.')[1] if str(x).startswith('torch.') else np.dtype(x).name
    if s not in ('float64', 'float32'):
        raise ValueError(f'unknown precision {s!r}: expected float64 or float32')
    return s


def _stack(S, names):
    missing = [n for n in names if n not in S.data]
    if missing:
        raise KeyError(f'feature map(s) {missing} missing (available: {sorted(S.data)})')
    return library(S.V).stack([S.data[n] for n in names], 1)


def register(reference, moving, variant=None, symmetric=None, config=None, features=None, weights=None, init=None, levels=None,
             dtype=None, device=None, log=None, callback=None, progress=None, metric=None, engine=None, masks=None):
    """Register the sphere `moving` to the sphere `reference` (Surface objects carrying the feature maps in .data).

    variant: 'A' or 'B' (default from the configuration, 'B'); symmetric: True or False (default from the configuration, True).
    metric: similarity of the maps, for the rotation search and the blocks: 'cc' (correlation), 'cc2' (squared correlation, for maps whose contrast may be inverted) or
    'mse' (squared differences, for maps in the same units); default from the configuration, 'cc'. A function metric(a, b, mask, weights)
    -> residuals, score can be given instead, written for the arrays of the engine (see metrics.py; the rotation search then uses the correlation).
    engine: 'jax' (default if JAX is installed) or 'torch'. device: 'cpu' (default) or 'gpu'; dtype: 'float64' (default, except on Apple GPUs, which do not
    have it) or 'float32'.
    masks: a pair, for the reference and the moving sphere, of values per vertex that are 0 where the maps must not be used (or None): the maps are
    compared only inside both masks, and what is outside follows their border smoothly.
    config: path or dict (default: the packaged default.toml). features, weights: names of the maps to match and their
    weights (default from the configuration). init: a 4x4 Möbius matrix replacing the rotation search. levels: run only the
    first levels. log(str), callback(stage, transform, info) and progress(level, iterations done, most iterations, transform) report
    progress; their transforms are the current ones, only valid during the call.
    Returns a Result whose .transform φ maps points of the reference sphere to their corresponding points on the moving
    sphere (the moving maps resampled on the reference are M ∘ φ); φ.inverse maps moving points to the reference sphere."""
    cfg = config if isinstance(config, dict) else cfgmod.load(config)
    variant, metric = cfgmod.variant(cfg, variant), cfgmod.metric(cfg, metric)
    label = metric if isinstance(metric, str) else getattr(metric, '__name__', 'custom')
    name = 'cc' if metric == 'cc' else f'similarity ({label})'
    engine = engines.get(engine)
    device = engines.device(engine, str(device or 'cpu'))
    known = engine.precisions(device)
    dtype = known[0] if dtype is None else dtype_name(dtype)
    if dtype not in known:
        raise ValueError(f'{dtype} is not available on this GPU')
    put = lambda x: engine.array(x, device, dtype)
    sym = cfg.get('symmetric', True) if symmetric is None else bool(symmetric)
    fn, fw = cfgmod.features(cfg)
    names = list(features or fn)
    weights = list(weights or (fw if features is None else [1.0] * len(names)))
    if len(weights) != len(names):
        raise ValueError(f'{len(names)} features but {len(weights)} weights')
    R, M = (Surface(put(S.V), put(S.F), {n: put(v) for n, v in S.data.items() if n in names}).unit() for S in (reference, moving))
    Rd, Md = _stack(R, names), _stack(M, names)
    masks = [check(m, S.n, f'the mask of the {n} sphere') for m, S, n in zip(masks or (None, None), (R, M), ('reference', 'moving'))]
    masks = [None if m is None else put(m.astype(float)) for m in masks]
    masked = any(m is not None for m in masks)
    lvls = cfgmod.levels(cfg, variant)
    lvls = lvls[:levels] if isinstance(levels, int) else lvls
    frame, out, t0, ini, rot = Frame(symmetric=sym), [], time.time(), {}, None
    icfg = cfg.get('init', {})
    if init is not None:
        frame.G = put(init)
    elif icfg.get('search', True):
        frame.G, score = rotation_search(R, M, Rd, Md, weights, sym, icfg.get('max_angle', 180.0),
                                         [tuple(st) for st in icfg.get('stages', ((12.0, 8.0, 3), (3.0, 4.0, 4)))],
                                         metric=metric if isinstance(metric, str) else 'cc', engine=engine, masks=masks)
        rot = Transform(frame.G)
        ini = dict(angle=math.degrees(float(library(frame.G).linalg.norm(rotation_log(frame.G)))), cc=score, seconds=time.time() - t0)
        if log:
            log(f"init: rotation {ini['angle']:.1f} deg ({name} of the smoothed maps {score:.3f}), {ini['seconds']:.1f} s")
        if callback:
            callback('init', frame.transform(), ini)
    for i, lv in enumerate(lvls):
        k, h = lv['centres'], spacing(lv['centres'])
        W = icosphere(lv['work'], R.V)
        s = lv.get('smooth', 0.35) * h
        Rw, Mw = (resample(S, D, W, s, engine, m, masked) for S, D, m in zip((R, M), (Rd, Md), masks))
        if not all(library(x).isfinite(x).all() for x in (Rw, Mw)):
            raise ValueError(f'level {i}: resampled features are not finite')
        P = engine.Blocks(W, k, lv.get('ring', 3), metric)
        kw = {a: b for a, b in lv.items() if a not in cfgmod.LEVEL_KEYS}
        kw['spins'] = tuple(kw.get('spins', (0,)))
        fld = None
        if not lv.get('global', False):
            fld = engine.Field(P.centres, lv.get('sigma', 0.6) * h)
            frame.fields.append(fld)
        t = time.time()
        guard = ([(R.V, R.F, False)] + ([(M.V, M.F, True)] if sym else [])) if lv.get('fold_guard', True) else []
        hist = run(engine, P, Rw, Mw, frame, fld, variant=variant, weights=weights, guard=guard, masked=masked,
                   progress=progress and (lambda it, n, i=i: progress(i, it, n, frame.transform(frame.steps, frame.order))), **kw)
        out.append(dict(level=i, centres=k, work=lv['work'], glob=fld is None, seconds=time.time() - t, history=hist))
        if log:
            log(f"level {i} ({'global, ' if fld is None else ''}ico{k} blocks, ico{lv['work']} mesh): local {name} {hist[0]['cc']:.3f} -> "
                f"{hist[-1]['cc']:.3f}, {len(hist) - 1} it, {time.time() - t:.1f} s")
        if callback:
            callback(f'level {i}', frame.transform(), out[-1])
    T = frame.transform()
    cc = {n: dict(before=b, after=a) for n, b, a in zip(names, similarity(R, M, Rd, Md, None, masks), similarity(R, M, Rd, Md, T, masks))}
    if log:
        log('cc of the maps on the reference vertices, before -> after: '
            + ', '.join(f"{n} {c['before']:.3f} -> {c['after']:.3f}" for n, c in cc.items()))
    return Result(T, out, time.time() - t0, ini, variant, sym, label, cc, Transform(frame.G), rot, engines.name(engine), device, dtype)
