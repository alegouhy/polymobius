"""The two engines of the registration, JAX and PyTorch: either is enough."""
from importlib import import_module
from importlib.util import find_spec

NAMES = ('jax', 'torch')


LABELS = dict(jax='JAX', torch='PyTorch')


def available():
    return [n for n in NAMES if find_spec(n)]


def get(name=None):
    """The engine of the given name, by default JAX if it is installed, PyTorch otherwise."""
    there = available()
    if name is None and not there:
        raise ImportError('this needs JAX or PyTorch: pip install jax, or pip install torch')
    name = name or there[0]
    if name not in NAMES:
        raise ValueError(f'unknown engine {name!r}: expected one of {NAMES}')
    if name not in there:
        raise ImportError(f'the {name} engine needs {LABELS[name]}: pip install {name}')
    return import_module(f'.{name}_engine', __package__)


def name(engine):
    return engine.__name__.rsplit('.', 1)[1].removesuffix('_engine')


def device(engine, kind):
    """The device that `kind` stands for with this engine; 'gpu' is any GPU it can use."""
    there = engine.gpu()
    if kind in ('cpu', there):
        return kind
    if kind == 'gpu' and there:
        return there
    if kind not in ('gpu', 'cuda', 'rocm', 'mps'):
        raise ValueError(f'unknown device {kind!r}: expected cpu or gpu')
    raise ValueError(f'{LABELS[name(engine)]} finds no usable GPU' + (f' of the kind {kind}' if there else ''))
