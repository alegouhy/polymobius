import os
from pathlib import Path

import numpy as np
import pytest

from polymobius import engines

rng = np.random.default_rng(0)


def randn(*shape):
    return rng.standard_normal(shape)


def rand(*shape):
    return rng.random(shape)


@pytest.fixture(autouse=True)
def seed():
    global rng
    rng = np.random.default_rng(0)


@pytest.fixture(scope='module', params=engines.available())
def engine(request):
    return engines.get(request.param)


@pytest.fixture
def fsaverage5():
    p = Path(os.environ.get('FREESURFER_HOME', '/nonexistent')) / 'subjects' / 'fsaverage5' / 'surf'
    if not (p / 'lh.sphere').exists():
        pytest.skip('fsaverage5 not available')
    return p


def jittered(k, amount=0.15):
    from polymobius.mesh import icosphere
    s = icosphere(k)
    h = 1.1 / 2 ** k
    V = s.V + amount * h * randn(*s.V.shape)
    return V / np.linalg.norm(V, axis=1, keepdims=True), s.F


SD = Path(os.environ.get('SD_EXAMPLES', 'example_surfaces')).expanduser()


def load_sd(name):
    from polymobius import io
    p = SD / name / 'surf'
    if not (p / 'lh.sphere').exists():
        pytest.skip('Spherical Demons example subjects not available')
    return io.load(p / 'lh.sphere', data={'sulc': p / 'lh.sulc'}).unit()


@pytest.fixture(scope='session')
def sd_sulc():
    return load_sd('OAS1_0001_MR1')


@pytest.fixture(scope='session')
def sd_pair(sd_sulc):
    return sd_sulc, load_sd('OAS1_0003_MR1')
