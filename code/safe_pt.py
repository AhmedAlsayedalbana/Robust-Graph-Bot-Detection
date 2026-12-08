"""Safe loader for PyTorch .pt tensor files without executing pickle code.

Only tensor-rebuild and numpy-array globals are allowed; storages are read as
raw bytes from the zip archive and converted with numpy.
"""
import io
import pickle
import zipfile

import numpy as np

_DTYPES = {
    'LongStorage': np.int64,
    'IntStorage': np.int32,
    'ShortStorage': np.int16,
    'CharStorage': np.int8,
    'ByteStorage': np.uint8,
    'FloatStorage': np.float32,
    'DoubleStorage': np.float64,
    'HalfStorage': np.float16,
    'BoolStorage': np.bool_,
}


class _StorageRef:
    def __init__(self, dtype, data):
        self.dtype = dtype
        self.data = data


def _rebuild_tensor(storage, storage_offset, size, stride=None, *args, **kwargs):
    arr = np.frombuffer(storage.data, dtype=storage.dtype)
    if stride is None or len(size) == 0:
        out = arr[storage_offset: storage_offset + int(np.prod(size)) if size else storage_offset + 1]
        return out.reshape(size).copy()
    itemsize = np.dtype(storage.dtype).itemsize
    strides = tuple(s * itemsize for s in stride)
    view = np.lib.stride_tricks.as_strided(
        arr[storage_offset:], shape=tuple(size), strides=strides)
    return np.array(view)


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, file, storages):
        super().__init__(file)
        self._storages = storages

    def persistent_load(self, pid):
        # pid: ('storage', storage_type, key, location, numel)
        if isinstance(pid, tuple) and len(pid) >= 3 and pid[0] == 'storage':
            type_name = pid[1].__name__ if hasattr(pid[1], '__name__') else str(pid[1])
            dtype = _DTYPES.get(type_name)
            if dtype is None:
                raise ValueError(f'unsupported storage type {type_name}')
            return _StorageRef(dtype, self._storages[str(pid[2])])
        raise ValueError(f'unsupported persistent id {pid!r}')

    def find_class(self, module, name):
        allowed = {
            ('torch._utils', '_rebuild_tensor_v2'): _rebuild_tensor,
            ('torch._utils', '_rebuild_tensor'): _rebuild_tensor,
            ('torch._utils', '_rebuild_parameter'): lambda data, *a, **k: data,
            ('collections', 'OrderedDict'): __import__('collections').OrderedDict,
            ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
            ('numpy._core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
            ('numpy', 'ndarray'): np.ndarray,
            ('numpy', 'dtype'): np.dtype,
            ('numpy.core.multiarray', 'scalar'): np.core.multiarray.scalar,
            ('numpy._core.multiarray', 'scalar'): np.core.multiarray.scalar,
            ('builtins', 'list'): list,
            ('builtins', 'dict'): dict,
            ('builtins', 'tuple'): tuple,
            ('builtins', 'set'): set,
        }
        key = (module, name)
        if key in allowed:
            return allowed[key]
        # storage classes appear as persistent-id type objects; return a marker
        if name in _DTYPES:
            return type(name, (), {})
        if module.startswith('numpy.dtypes') or name.endswith('DType'):
            return getattr(np.dtypes, name) if hasattr(np, 'dtypes') and hasattr(np.dtypes, name) else np.dtype
        raise pickle.UnpicklingError(f'global {module}.{name} is not allowed')


def load_pt_tensors(path):
    """Load a torch.save zip file and return the unpickled object (tensors as numpy arrays)."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        storages = {}
        pkl_name = None
        for n in names:
            if n.endswith('data.pkl'):
                pkl_name = n
            elif '/data/' in n:
                storages[n.rsplit('/', 1)[-1]] = z.read(n)
        raw = z.read(pkl_name)
    return _RestrictedUnpickler(io.BytesIO(raw), storages).load()


if __name__ == '__main__':
    base = '/home/hatch/workspace/snc-final-project/data_raw/MGTAB'
    for f in ['edge_index.pt', 'edge_type.pt', 'edge_weight.pt', 'features.pt', 'labels_bot.pt', 'labels_stance.pt']:
        obj = load_pt_tensors(f'{base}/{f}')
        arr = np.asarray(obj)
        print(f, type(obj), arr.shape, arr.dtype)
        if arr.dtype.kind in 'iu':
            vals, counts = np.unique(arr, return_counts=True)
            print('  values:', dict(zip(vals.tolist()[:15], counts.tolist()[:15])))
        else:
            print('  min/max/mean:', float(np.nanmin(arr)), float(np.nanmax(arr)), float(np.nanmean(arr)), 'nan:', int(np.isnan(arr).sum()))
