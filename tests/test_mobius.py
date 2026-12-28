import math

import numpy as np

from conftest import randn

from polymobius.mesh import icosphere
from polymobius.mobius import ETA, apply, expm, frames, inverse, theta_to_generator, unit, xi

D = float


def rand_unit(*shape):
    return unit(randn(*shape, 3))


def rodrigues(w):
    t = np.linalg.norm(w)
    k = w / t
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=D)
    return np.eye(3, dtype=D) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def test_rotation_matches_rodrigues():
    w, X = np.array([0.4, -0.9, 0.3], dtype=D), rand_unit(100)
    assert np.allclose(apply(expm(w, np.zeros(3, dtype=D)), X), X @ rodrigues(w).T, atol=1e-12)


def test_lorentz_and_inverse():
    w, c, X = randn(5, 3), randn(5, 3), rand_unit(5, 50)
    E = expm(w, c)
    eta = np.diag(np.array(ETA, dtype=D))
    assert np.allclose(E.swapaxes(-1, -2) @ eta @ E, eta, atol=1e-10)
    assert np.allclose(inverse(E), expm(-w, -c), atol=1e-10)
    assert np.allclose(apply(inverse(E), apply(E, X)), X, atol=1e-12)


def test_batched_shapes():
    E, X = expm(randn(7, 11, 3), randn(7, 11, 3)), rand_unit(7, 11, 13)
    Y = apply(E, X)
    assert E.shape == (7, 11, 4, 4) and Y.shape == X.shape
    assert np.allclose(np.linalg.norm(Y, axis=-1), np.ones((7, 11, 13), dtype=D))


def test_xi_is_derivative():
    w, c, X, e = randn(3), randn(3), rand_unit(200), 1e-6
    fd = (apply(expm(e * w, e * c), X) - apply(expm(-e * w, -e * c), X)) / (2 * e)
    v = xi(w, c, X)
    assert np.allclose(fd, v, atol=1e-8)
    assert (abs((v * X).sum(-1)) < 1e-12).all()


def test_conformal():
    w, c, x, e = randn(3), 0.7 * randn(3), rand_unit(1)[0], 1e-6
    E = expm(w, c)
    fr = frames(x)
    J = np.stack([(apply(E, unit(x + e * fr[i])[None])[0] - apply(E, unit(x - e * fr[i])[None])[0]) / (2 * e) for i in (0, 1)])
    G = J @ J.T
    assert np.isclose(G[0, 0], G[1, 1], rtol=1e-6) and abs(G[0, 1]) < 1e-6 * G[0, 0]


def test_frames():
    n = icosphere(3).V
    fr = frames(n)
    assert np.allclose(fr @ fr.swapaxes(-1, -2), np.eye(3, dtype=D), atol=1e-12)
    assert np.allclose(np.linalg.det(fr), np.ones(n.shape[0], dtype=D))


def test_theta_meaning():
    n = rand_unit(30)
    fr = frames(n)
    th = 0.3 * randn(30, 4)
    w, c = theta_to_generator(th, fr)
    t = th[:, :1] * fr[:, 0] + th[:, 1:2] * fr[:, 1]
    assert np.allclose(xi(w, c, n), t, atol=1e-12)
    assert np.allclose((w * n).sum(1), th[:, 2], atol=1e-12) and np.allclose(c, th[:, 3:] * n)
