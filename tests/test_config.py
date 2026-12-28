import os
import subprocess
import sys

import pytest

from polymobius import config, io
from polymobius.mesh import icosphere


def test_default_levels():
    c = config.load()
    assert config.variant(c) == 'B' and c['symmetric'] is True and config.features(c) == (['sulc'], [1.0])
    for s, sf in (('A', 1.5), ('B', 0.6)):
        lv = config.levels(c, s)
        assert len(lv) == 4 and lv[0]['global'] and not any(l.get('global') for l in lv[1:])
        assert [l['sigma_fusion'] for l in lv] == [sf] * 4
        assert [l['sigma_elastic'] for l in lv] == [0.6, 0.85, 2.1, 2.1] and all(l['fade'] == 0.22 for l in lv)
        assert [(l['centres'], l['work']) for l in lv] == [(2, 4), (3, 5), (4, 6), (5, 7)]


def test_user_file_overrides(tmp_path):
    (tmp_path / 'x.toml').write_text('variant = "A"\n[defaults]\nsigma_elastic = 0.3\n[features]\nnames = ["sulc", "curv"]\nweights = [0.7, 0.3]\n')
    x = config.load(tmp_path / 'x.toml')
    lv = config.levels(x)
    assert config.variant(x) == 'A' and lv[0]['sigma_elastic'] == 0.3 and lv[1]['sigma_elastic'] == 0.85 and lv[1]['sigma_fusion'] == 1.5
    assert config.features(x) == (['sulc', 'curv'], [0.7, 0.3]) and len(lv) == 4
    assert config.variant(x, 'B') == 'B'
    with pytest.raises(ValueError):
        config.variant(x, 'C')


def test_read_after_vtk(tmp_path):   # reading a .vtk file changes the locale, hence the default encoding
    io.save(tmp_path / 'a.vtk', icosphere(1))
    code = f"from polymobius import config, io; io.load({str(tmp_path / 'a.vtk')!r}); assert config.load()['variant'] == 'B'"
    p = subprocess.run([sys.executable, '-X', 'utf8=0', '-c', code], capture_output=True, text=True, env={**os.environ, 'LC_ALL': 'en_US.UTF-8'})
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize('text, new', [('scheme = "A"', 'variant'), ('[schemes.A]\nsigma_fusion = 1', 'variants'), ('[[levels]]\nnodes = 2', 'centres')])
def test_former_names(tmp_path, text, new):
    (tmp_path / 'x.toml').write_text(text)
    with pytest.raises(ValueError, match=f"is now called '{new}'"):
        config.load(tmp_path / 'x.toml')
