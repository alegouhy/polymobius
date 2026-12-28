"""Files of version 1.0 and of the website (.pt), read without PyTorch."""
import pickle
import zipfile

import numpy as np

TYPES = dict(FloatStorage='<f4', DoubleStorage='<f8', LongStorage='<i8')


def _tensor(storage, offset, shape, stride, *_):
    a = np.lib.stride_tricks.as_strided(storage[offset:], shape, [s * storage.itemsize for s in stride]) if np.prod(shape) else storage[:0]
    return np.array(a).reshape(shape)   # writable


def load(path):
    with zipfile.ZipFile(path) as z:
        root = next((n[:-len('data.pkl')] for n in z.namelist() if n.endswith('/data.pkl')), None)
        if root is None:
            raise ValueError(f'{path}: this is not a transformation of polymobius')

        class Reader(pickle.Unpickler):   # only tensors and the containers of Python
            def find_class(self, module, name):
                if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
                    return _tensor
                if module == 'torch' and name in TYPES:
                    return TYPES[name]
                if (module, name) == ('collections', 'OrderedDict'):
                    return dict
                raise pickle.UnpicklingError(f'{path}: unexpected content ({module}.{name})')

            def persistent_load(self, k):
                return np.frombuffer(z.read(f'{root}data/{k[2]}'), k[1])

        with z.open(root + 'data.pkl') as f:
            return Reader(f).load()
