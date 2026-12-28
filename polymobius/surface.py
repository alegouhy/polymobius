from dataclasses import dataclass, field

import numpy as np

from .arrays import cast, library, to_numpy


@dataclass
class Surface:
    V: np.ndarray
    F: np.ndarray
    data: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.V.shape[0]

    def to(self, device=None, dtype=None):
        return Surface(cast(self.V, device, dtype), cast(self.F, device), {k: cast(v, device, dtype) for k, v in self.data.items()})

    def unit(self):
        return Surface(self.V / library(self.V).linalg.norm(self.V, axis=1, keepdims=True), self.F, dict(self.data))


def array(a, dtype='float64'):
    """A NumPy array in the byte order of the machine, of the given precision, or of 64-bit integers."""
    a = np.asarray(to_numpy(a))
    return np.ascontiguousarray(a, dtype=dtype if a.dtype.kind == 'f' else np.int64)


def from_numpy(V, F, data=None, dtype='float64'):
    return Surface(array(V, dtype), array(F).astype(np.int64), {k: array(v, dtype) for k, v in (data or {}).items()})
