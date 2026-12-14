"""Read an SB3 model zip without executing anything from it.
- policy weights: the torch zip inside (policy.pth) is parsed with a restricted unpickler whose only resolvable names are
  OrderedDict and stand-ins written here for torch's tensor rebuild functions; tensor bytes are read as raw little-endian arrays.
- numpy arrays stored in 'data' (base64 pickles) are decoded with a restricted unpickler that only knows numpy's array rebuild helpers.
No module from the archive is imported; torch / stable-baselines3 are not needed.
"""
import base64, collections, io, json, pickle, zipfile
import numpy as np

_DTYPES = {'FloatStorage': '<f4', 'DoubleStorage': '<f8', 'LongStorage': '<i8', 'IntStorage': '<i4', 'HalfStorage': '<f2',
           'BoolStorage': '?', 'ByteStorage': 'u1', 'ShortStorage': '<i2', 'CharStorage': 'i1'}

class _Storage:
    def __init__(self, kind): self.kind = kind

class _TorchUnpickler(pickle.Unpickler):
    def __init__(self, f, reader):
        super().__init__(f); self._reader = reader
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'): return collections.OrderedDict
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'): return self._rebuild
        if (module, name) == ('torch._utils', '_rebuild_parameter'): return lambda data, requires_grad, hooks: data
        if module == 'torch' and name in _DTYPES: return _Storage(name)
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')
    def persistent_load(self, pid):
        tag, storage, key, location, numel = pid[:5]
        if tag != 'storage' or not isinstance(storage, _Storage): raise pickle.UnpicklingError('unexpected persistent id')
        return (storage.kind, str(key), int(numel))
    def _rebuild(self, storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
        kind, key, numel = storage
        arr = np.frombuffer(self._reader(key), dtype=_DTYPES[kind])
        if arr.size != numel: raise pickle.UnpicklingError('storage size mismatch')
        size = tuple(int(s) for s in size); n = int(np.prod(size)) if size else 1
        expect = tuple(int(np.prod(size[i + 1:])) for i in range(len(size)))
        if tuple(int(s) for s in stride) != expect: raise pickle.UnpicklingError('non-contiguous tensor')
        return arr[int(offset):int(offset) + n].reshape(size).copy()

def load_state_dict(model_zip, member='policy.pth'):
    with zipfile.ZipFile(model_zip) as z: raw = z.read(member)
    inner = zipfile.ZipFile(io.BytesIO(raw))
    names = inner.namelist()
    pkl = [n for n in names if n.endswith('/data.pkl')]
    if len(pkl) != 1: raise ValueError('unexpected torch archive layout: ' + str(names[:5]))
    prefix = pkl[0][:-len('data.pkl')]
    reader = lambda key: inner.read(prefix + 'data/' + key)
    obj = _TorchUnpickler(io.BytesIO(inner.read(pkl[0])), reader).load()
    if not isinstance(obj, dict): raise ValueError('state dict expected')
    return obj

def _frombuffer(buf, dtype, shape, order):
    return np.frombuffer(buf, dtype=dtype).reshape(shape, order=order).copy()

class _NumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('numpy._core.numeric', 'numpy.core.numeric') and name == '_frombuffer': return _frombuffer
        if (module, name) == ('numpy', 'dtype'): return np.dtype
        if module in ('numpy._core.multiarray', 'numpy.core.multiarray') and name == '_reconstruct': return np.ndarray.__new__ if False else _reconstruct
        if (module, name) == ('numpy', 'ndarray'): return np.ndarray
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')

def _reconstruct(subtype, shape, dtype):
    if subtype is not np.ndarray: raise pickle.UnpicklingError('unexpected array subtype')
    return np.ndarray.__new__(np.ndarray, shape, dtype)

def read_data(model_zip):
    with zipfile.ZipFile(model_zip) as z: return json.loads(z.read('data').decode('utf-8'))

def decode_array(entry):
    arr = _NumpyUnpickler(io.BytesIO(base64.b64decode(entry[':serialized:']))).load()
    if not isinstance(arr, np.ndarray) or arr.dtype == object: raise ValueError('plain numeric array expected')
    return arr

# ---------------------------------------------------------------- forward pass of MaskableActorCriticCnnPolicy with MyNatureCNN
def _conv(x, w, b, stride):
    # x: (C, H, W), w: (O, C, k, k); valid convolution (cross-correlation, as torch.nn.Conv2d)
    k = w.shape[2]
    win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]   # (C, H', W', k, k)
    return np.einsum('chwij,ocij->ohw', win, w, optimize=True) + b[:, None, None]

class Policy:
    def __init__(self, sd, dtype=np.float64):
        g = lambda k: np.asarray(sd[k], dtype=dtype)
        p = 'features_extractor.'
        self.c = [(g(p + f'cnn.{i}.weight'), g(p + f'cnn.{i}.bias'), s) for i, s in ((0, 4), (2, 2), (4, 1))]
        self.lin = (g(p + 'linear.0.weight'), g(p + 'linear.0.bias'))
        self.pi = [(g(f'mlp_extractor.policy_net.{i}.weight'), g(f'mlp_extractor.policy_net.{i}.bias')) for i in (0, 2)]
        self.vf = [(g(f'mlp_extractor.value_net.{i}.weight'), g(f'mlp_extractor.value_net.{i}.bias')) for i in (0, 2)]
        self.act = (g('action_net.weight'), g('action_net.bias')); self.val = (g('value_net.weight'), g('value_net.bias'))
        self.dtype = dtype
    def features(self, obs):
        x = np.asarray(obs, dtype=self.dtype)
        for w, b, s in self.c: x = np.maximum(_conv(x, w, b, s), 0)
        x = x.reshape(-1)                                   # torch Flatten: (C, H, W) in C order
        return np.maximum(self.lin[0] @ x + self.lin[1], 0)
    def logits_value(self, obs):
        f = self.features(obs)
        h = f
        for w, b in self.pi: h = np.tanh(w @ h + b)
        logits = self.act[0] @ h + self.act[1]
        v = f
        for w, b in self.vf: v = np.tanh(w @ v + b)
        value = float((self.val[0] @ v + self.val[1])[0])
        return logits, value
    def act_masked(self, obs, mask):
        logits, _ = self.logits_value(obs)
        m = np.where(mask, logits, -1e8)
        a = int(np.argmax(m))
        valid = np.sort(logits[np.asarray(mask, bool)])
        gap = float(valid[-1] - valid[-2]) if valid.size > 1 else float('inf')
        return a, gap
