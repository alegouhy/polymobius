import errno
import os

import nibabel as nib
import nibabel.freesurfer as fs
import numpy as np
import vtk
from nibabel.gifti import GiftiDataArray, GiftiImage
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from .arrays import to_numpy
from .surface import array, from_numpy


class ReadError(ValueError):
    """A file that cannot be read; the message starts with its path."""


def _read(f, path, *a):
    if not os.path.isfile(path):
        raise FileNotFoundError(errno.ENOENT, 'no such file', path)
    try:
        return f(path, *a)
    except Exception as e:
        raise ReadError(str(e) if str(e).startswith(path) else f'{path}: this file cannot be read: {e or type(e).__name__}') from e


def _read_fs(path, dtype):
    V, F = fs.read_geometry(path)
    return from_numpy(V, F, dtype=dtype)


def _write_fs(path, surf):
    fs.write_geometry(path, to_numpy(surf.V).astype(np.float64), to_numpy(surf.F).astype(np.int32))


def _read_gifti(path, dtype):
    g = nib.load(path)
    return from_numpy(g.agg_data('NIFTI_INTENT_POINTSET'), g.agg_data('NIFTI_INTENT_TRIANGLE'), dtype=dtype)


def _array(v, intent, dtype='float32'):
    a = GiftiDataArray(np.ascontiguousarray(v, dtype), intent=f'NIFTI_INTENT_{intent}', datatype=f'NIFTI_TYPE_{dtype.upper()}')
    if intent != 'POINTSET':
        a.coordsys = None   # for the points only, otherwise MSM warns
    return a


def _write_gifti(path, surf):
    nib.save(GiftiImage(darrays=[
        _array(to_numpy(surf.V), 'POINTSET'), _array(to_numpy(surf.F), 'TRIANGLE', 'int32')]), path)


def _read_vtk(path, dtype):
    if path.endswith('.vtp'):
        r = vtk.vtkXMLPolyDataReader()
    elif path.endswith('.ply'):
        r = vtk.vtkPLYReader()
    else:
        r = vtk.vtkPolyDataReader()
        r.ReadAllScalarsOn(); r.ReadAllVectorsOn(); r.ReadAllFieldsOn()
    r.SetFileName(path); r.Update()
    pd = r.GetOutput()
    polys = pd.GetPolys()
    if pd.GetPoints() is None or not polys.GetNumberOfCells():
        raise ValueError(f'{path}: no triangles could be read from this file')
    if not np.all(np.diff(vtk_to_numpy(polys.GetOffsetsArray())) == 3):
        raise ValueError(f'{path}: only triangle meshes are supported')
    pts = pd.GetPointData()
    data = {pts.GetArrayName(i): vtk_to_numpy(pts.GetArray(i)) for i in range(pts.GetNumberOfArrays())}
    return from_numpy(vtk_to_numpy(pd.GetPoints().GetData()), vtk_to_numpy(polys.GetConnectivityArray()).reshape(-1, 3), data, dtype)


def _write_vtk(path, surf):
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints(); pts.SetData(numpy_to_vtk(np.ascontiguousarray(to_numpy(surf.V), np.float64), deep=True)); pd.SetPoints(pts)
    cells = vtk.vtkCellArray(); cells.SetData(3, numpy_to_vtkIdTypeArray(np.ascontiguousarray(to_numpy(surf.F).ravel(), np.int64), deep=True)); pd.SetPolys(cells)
    for k, v in surf.data.items():
        a = numpy_to_vtk(np.ascontiguousarray(to_numpy(v)), deep=True); a.SetName(k); pd.GetPointData().AddArray(a)
    w = vtk.vtkXMLPolyDataWriter() if path.endswith('.vtp') else vtk.vtkPLYWriter() if path.endswith('.ply') else vtk.vtkPolyDataWriter()   # PLY: single precision, no maps
    if not path.endswith('.vtp'):
        w.SetFileTypeToBinary()
    w.SetFileName(path); w.SetInputData(pd); w.Write()


def _read_obj(path, dtype):
    V, F = [], []
    with open(path) as f:
        for line in f:
            t = line.split()
            if t and t[0] == 'v':
                V.append([float(x) for x in t[1:7]])
            elif t and t[0] == 'f':
                F.append([int(x.split('/')[0]) - 1 for x in t[1:4]])
    if not V or not F:
        raise ValueError(f'{path}: no triangles could be read from this file')
    V = np.asarray(V)
    data = {'color': V[:, 3:6].mean(1)} if V.shape[1] >= 6 else {}
    return from_numpy(V[:, :3], np.asarray(F), data, dtype)


def _write_obj(path, surf):
    V, c = to_numpy(surf.V), surf.data.get('color')
    with open(path, 'w') as f:
        if c is None:
            f.writelines(f'v {x:.6f} {y:.6f} {z:.6f}\n' for x, y, z in V.tolist())
        else:
            f.writelines(f'v {x:.6f} {y:.6f} {z:.6f} {g:.6f} {g:.6f} {g:.6f}\n' for (x, y, z), g in zip(V.tolist(), to_numpy(c).tolist()))
        f.writelines(f'f {a + 1} {b + 1} {d + 1}\n' for a, b, d in to_numpy(surf.F).tolist())


def _kind(path):
    return 'vtk' if path.endswith(('.vtk', '.vtp', '.ply')) else 'obj' if path.endswith('.obj') else 'gifti' if path.endswith('.gii') else 'text' if path.endswith(('.txt', '.txt.gz', '.csv')) else 'fs'


def load(path, data=None, dtype='float64'):
    p = str(path)
    s = _read({'vtk': _read_vtk, 'gifti': _read_gifti, 'obj': _read_obj}.get(_kind(p), _read_fs), p, dtype)
    for k, f in (data or {}).items():
        s.data[k] = load_data(f, dtype)
    return s


def save(path, surf):
    p = str(path)
    {'vtk': _write_vtk, 'gifti': _write_gifti, 'obj': _write_obj}.get(_kind(p), _write_fs)(p, surf)


def load_data(path, dtype='float64'):
    return _read(_load_data, str(path), dtype)


def _load_data(p, dtype):
    k = _kind(p)
    if k == 'gifti':
        d = nib.load(p).agg_data()
        return array(np.stack(d, 1) if isinstance(d, tuple) else d, dtype)
    if k == 'text':
        delim = ',' if p.endswith('.csv') else None
        try:
            a = np.loadtxt(p, delimiter=delim)
        except ValueError:
            a = np.loadtxt(p, delimiter=delim, skiprows=1)
        return array(a, dtype)
    return array(fs.read_morph_data(p).astype(np.float64), dtype)


def save_data(path, values):
    p, k, v = str(path), _kind(str(path)), to_numpy(values)
    if k == 'gifti':
        cols = [v] if v.ndim == 1 else list(v.T)
        nib.save(GiftiImage(darrays=[_array(c, 'SHAPE') for c in cols]), p)
    elif k == 'text':
        np.savetxt(p, v, fmt='%d' if v.dtype.kind in 'iu' else '%.18e')
    else:
        fs.write_morph_data(p, v.astype(np.float32))


def is_mask(path):
    return str(path).endswith('.label')


def load_mask(path, n):
    """The vertices kept, among n: those of a FreeSurfer label (such as cortex.label), or those where a map is not 0."""
    if not is_mask(path):
        return load_data(path) != 0
    i = np.atleast_1d(_read(fs.read_label, str(path)))
    if len(i) and not 0 <= i.min() <= i.max() < n:
        raise ValueError(f'{path}: this label has a vertex {i.max() if i.max() >= n else i.min()}, but the surface has {n} vertices')
    m = np.zeros(n, bool)
    m[i] = True
    return m


def read_annot(path):
    labels, ctab, names = fs.read_annot(str(path))
    return labels.astype(np.int64), ctab, [n.decode() if isinstance(n, bytes) else n for n in names]


def is_labels(path):
    return str(path).endswith(('.annot', '.label.gii'))


def load_labels(path):
    """Integer labels, one per vertex, and their names and colours (None for a format without them) for save_labels."""
    return _read(_load_labels, str(path))


def _load_labels(p):
    if p.endswith('.annot'):
        labels, ctab, names = read_annot(p)
        return labels, ('.annot', ctab, names)
    if p.endswith('.label.gii'):
        g = nib.load(p)
        return np.asarray(g.darrays[0].data).astype(np.int64), ('.label.gii', g.labeltable)
    return _load_data(p, 'float64').round().astype(np.int64), None


def save_labels(path, labels, table=None):
    p, v = str(path), to_numpy(labels)
    if is_labels(p) and (table is None or not p.endswith(table[0])):
        raise ValueError(f'{p}: the names and colours of the labels can only be written in the format they were read from')
    if p.endswith('.annot'):
        fs.write_annot(p, v.astype(np.int32), np.asarray(table[1])[:, :4], table[2], fill_ctab=True)
    elif p.endswith('.label.gii'):
        nib.save(GiftiImage(labeltable=table[1], darrays=[_array(v, 'LABEL', 'int32')]), p)
    else:
        save_data(p, labels)
