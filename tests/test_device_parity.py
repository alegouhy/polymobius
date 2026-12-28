import numpy as np
import pytest

torch = pytest.importorskip('torch')
from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm, unit
from polymobius.sampling import Locator, sample
from polymobius.transform import PolyField, Transform

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
ONE = torch.ones(1, dtype=torch.float64)


def test_mobius_and_flow_parity():
    w, c, n = 0.5 * torch.randn(3, dtype=torch.float64), 0.5 * torch.randn(3, dtype=torch.float64), icosphere(3, ONE).V
    f = PolyField(n, 0.35, L=0.3 * torch.randn(n.shape[0], 6, dtype=torch.float64))
    T, X = Transform(expm(w, c), [f]), icosphere(5, ONE).V
    ref = T(X)
    g = Transform(expm(w, c).float().cuda(), [PolyField(n.float().cuda(), 0.35, L=f.L.float().cuda())])
    assert (g(X.float().cuda()).double().cpu() - ref).norm(dim=1).max() < 1e-4
    assert (apply(expm(w, c).float().cuda(), X.float().cuda()).double().cpu() - apply(expm(w, c), X)).norm(dim=1).max() < 1e-5


def test_sampling_parity():
    s, vals = icosphere(5, ONE), torch.randn(10242, dtype=torch.float64)
    y = torch.nn.functional.normalize(torch.randn(5000, 3, dtype=torch.float64), dim=1)
    ref = sample(Locator(s.V, s.F), vals, y)
    out = sample(Locator(s.V.float().cuda(), s.F.cuda()), vals.float().cuda(), y.float().cuda())
    assert (out.double().cpu() - ref).abs().max() < 1e-4


def test_search_parity():
    from polymobius.mobius import inverse
    from polymobius.torch_engine import Blocks
    W, w = icosphere(4, ONE), 0.15 * torch.tensor([0.3, -0.8, 0.5], dtype=torch.float64)
    f = lambda X: torch.sin(9 * X[:, 0]) * torch.cos(7 * X[:, 1]) + torch.sin(11 * X[:, 2] + 3 * X[:, 0])
    Rw, Mw = f(W.V), f(apply(inverse(expm(w, torch.zeros(3, dtype=torch.float64))), W.V))
    P, G = Blocks(W, 2), Blocks(icosphere(4, ONE.float().cuda()), 2)
    m, g = P.match(Rw, Mw, P.h, spins=(0, -20, 20)), G.match(Rw.float().cuda(), Mw.float().cuda(), G.h, spins=(0, -20, 20))
    assert (G.points(g.theta).double().cpu() - P.points(m.theta)).norm(dim=-1).median() < 0.01 * P.h


def test_register_float32_cuda():
    from test_register import small_cfg, synthetic_pair, warp
    from polymobius.mesh import spacing
    from polymobius.register import register
    G = expm(np.radians(10) * unit(np.array([0.3, -0.7, 0.5])), np.zeros(3))
    A, B = synthetic_pair(G, warp(0, spacing(2), 0.6, 10, 5))
    ref = register(A, B, config=small_cfg(True), engine='torch')
    out = register(A, B, config=small_cfg(True), engine='torch', dtype='float32', device='cuda')
    X = icosphere(4).V
    assert out.levels[-1]['history'][-1]['cc'] > 0.99
    assert np.linalg.norm(out.transform.to('cpu', 'float64')(X) - ref.transform(X), axis=1).max() < 0.05 * spacing(2)
