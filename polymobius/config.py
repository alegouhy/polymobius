"""Configuration: TOML files, optionally inheriting from another file with `base = "other.toml"`."""
import copy
try:
    import tomllib
except ModuleNotFoundError:   # Python 3.10
    import tomli as tomllib
from pathlib import Path

from .metrics import METRICS

DEFAULT = Path(__file__).resolve().parent / 'configs' / 'default.toml'
VARIANTS = ('A', 'B')
RENAMED = dict(scheme='variant', schemes='variants', nodes='centres')
LEVEL_KEYS = ('centres', 'work', 'global', 'smooth', 'ring', 'sigma', 'fold_guard')   # read by register(), not passed to the level loop


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load(path=None):
    """The configuration of a file; a file with `base = ...` is merged over the file it names (relative paths are
    relative to the file). Keys missing from a user file are taken from the default configuration."""
    path = Path(path or DEFAULT)
    d = tomllib.loads(path.read_text(encoding='utf-8'))
    for x in (d, *d.get('levels', [])):
        for old, new in RENAMED.items():
            if old in x:
                raise ValueError(f'{path}: {old!r} is now called {new!r}')
    base = d.pop('base', None)
    if base:
        return merge(load(path.parent / base), d)
    return d if path.resolve() == DEFAULT else merge(load(DEFAULT), d)


def variant(cfg, override=None):
    s = override or cfg.get('variant', 'B')
    if s not in VARIANTS:
        raise ValueError(f'unknown variant {s!r}: expected one of {VARIANTS}')
    return s


def metric(cfg, override=None):
    m = override or cfg.get('metric', 'cc')
    if callable(m):
        return m
    if m not in METRICS:
        raise ValueError(f'unknown metric {m!r}: expected one of {tuple(METRICS)}')
    return m


def levels(cfg, variant_name=None):
    """One dict of settings per level: [defaults], then [variants.<A|B>], then the level's own keys."""
    base = {**cfg.get('defaults', {}), **cfg.get('variants', {}).get(variant(cfg, variant_name), {})}
    return [{**base, **lv} for lv in cfg['levels']]


def features(cfg):
    f = cfg.get('features', {'names': ['sulc'], 'weights': [1.0]})
    return list(f['names']), list(f.get('weights', [1.0] * len(f['names'])))
