"""Read a PyTorch .pth checkpoint into numpy arrays without installing PyTorch."""
import pickle
import zipfile

import numpy as np

_DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
}


class _StorageType:
    def __init__(self, name):
        self.dtype = _DTYPES[name]


def _rebuild_tensor_v2(storage, offset, size, stride, *_args):
    arr = storage
    if not size:
        return arr[offset].copy()
    itemsize = arr.dtype.itemsize
    view = np.lib.stride_tricks.as_strided(
        arr[offset:], shape=tuple(size), strides=tuple(s * itemsize for s in stride)
    )
    return np.ascontiguousarray(view)


def load_pth(path):
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        root = names[0].split("/")[0]
        storages = {}

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in _DTYPES:
                    return _StorageType(name)
                if module == "collections" and name == "OrderedDict":
                    import collections
                    return collections.OrderedDict
                raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

            def persistent_load(self, pid):
                _, stype, key, _location, _numel = pid
                if key not in storages:
                    raw = zf.read(f"{root}/data/{key}")
                    storages[key] = np.frombuffer(raw, dtype=stype.dtype)
                return storages[key]

        with zf.open(f"{root}/data.pkl") as f:
            return Unpickler(f).load()


class _Obj:
    """Stand-in for a TorchScript module object: keeps its attributes."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_state"] = state


def load_torchscript_weights(path):
    """Read the weights of a TorchScript (.pt) archive as {name: numpy array}, without PyTorch."""
    with zipfile.ZipFile(path) as zf:
        root = zf.namelist()[0].split("/")[0]
        storages = {}

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in _DTYPES:
                    return _StorageType(name)
                if module == "collections" and name == "OrderedDict":
                    import collections
                    return collections.OrderedDict
                if module.startswith("__torch__"):
                    return type(name, (_Obj,), {})
                if module == "torch.jit._pickle" and name.startswith("build_"):
                    return lambda x: x
                raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

            def persistent_load(self, pid):
                _, stype, key, _location, _numel = pid
                if key not in storages:
                    storages[key] = np.frombuffer(zf.read(f"{root}/data/{key}"), dtype=stype.dtype)
                return storages[key]

        with zf.open(f"{root}/data.pkl") as f:
            top = Unpickler(f).load()

    weights = {}

    def walk(obj, prefix):
        for k, v in obj.__dict__.items():
            if k.startswith("_") or k == "training":
                continue
            if isinstance(v, (np.ndarray, np.generic)):  # np.generic: single-number tensors
                weights[prefix + k] = np.asarray(v)
            elif isinstance(v, _Obj):
                walk(v, prefix + k + ".")

    walk(top, "")
    return weights
