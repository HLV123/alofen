"""
Alofen - AI Framework with Virtual Accelerator
Python Frontend (binds to C backend via ctypes)

Usage:
    import alofen
    
    # Create device (virtual chip emulator)
    device = alofen.Device("VietChip-1", cores=4)
    
    # Create tensors
    x = alofen.tensor([[1, 2], [3, 4]])
    w = alofen.randn(2, 3)
    
    # Operations
    y = x @ w
    y = alofen.relu(y)
"""

import ctypes
import ctypes.util
import os
import sys
import numpy as np
from pathlib import Path

# ============================================================
#  Load shared library
# ============================================================

def _find_lib():
    """Tim thu vien libalofen.so (Linux/Mac) hoac alofen.dll (Windows)"""
    
    # Detect OS: .dll tren Windows, .so tren Linux/Mac
    if sys.platform == "win32":
        lib_names = ["alofen.dll", "libalofen.dll"]
    else:
        lib_names = ["libalofen.so"]
    
    search_dirs = [
        Path(__file__).parent,                    # python/alofen/
        Path(__file__).parent.parent / "build",   # build/
        Path(__file__).parent.parent,             # project root
        Path.cwd(),                               # current dir
        Path.cwd() / "build",                     # current/build
    ]
    
    for d in search_dirs:
        for name in lib_names:
            p = d / name
            if p.exists():
                return str(p)
    
    # Try system path
    found = ctypes.util.find_library("alofen")
    if found:
        return found
    
    if sys.platform == "win32":
        raise ImportError(
            "Cannot find alofen.dll. Build it first:\n"
            "  .\\build.ps1\n"
        )
    else:
        raise ImportError(
            "Cannot find libalofen.so. Build it first:\n"
            "  cd alofen && make\n"
        )

_lib = ctypes.CDLL(_find_lib())

# ============================================================
#  C struct mirrors
# ============================================================

class _CAloTensor(ctypes.Structure):
    pass  # opaque pointer, we use void*

class _CAloDevice(ctypes.Structure):
    pass

class _CAloSGD(ctypes.Structure):
    pass

# Pointer types
_TensorPtr = ctypes.c_void_p
_DevicePtr = ctypes.c_void_p
_SGDPtr = ctypes.c_void_p

# ============================================================
#  Bind C functions
# ============================================================

def _setup_bindings():
    """Khai bao function signatures cho ctypes"""
    
    # --- Device ---
    _lib.alo_device_create.restype = _DevicePtr
    _lib.alo_device_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    
    _lib.alo_device_destroy.restype = None
    _lib.alo_device_destroy.argtypes = [_DevicePtr]
    
    _lib.alo_device_print_info.restype = None
    _lib.alo_device_print_info.argtypes = [_DevicePtr]
    
    _lib.alo_print_profile.restype = None
    _lib.alo_print_profile.argtypes = [_DevicePtr]
    
    # --- Tensor creation ---
    _lib.alo_tensor_zeros.restype = _TensorPtr
    _lib.alo_tensor_zeros.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    
    _lib.alo_tensor_ones.restype = _TensorPtr
    _lib.alo_tensor_ones.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    
    _lib.alo_tensor_rand.restype = _TensorPtr
    _lib.alo_tensor_rand.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    
    _lib.alo_tensor_from_data.restype = _TensorPtr
    _lib.alo_tensor_from_data.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int
    ]
    
    _lib.alo_tensor_free.restype = None
    _lib.alo_tensor_free.argtypes = [_TensorPtr]
    
    _lib.alo_tensor_clone.restype = _TensorPtr
    _lib.alo_tensor_clone.argtypes = [_TensorPtr]
    
    _lib.alo_tensor_print.restype = None
    _lib.alo_tensor_print.argtypes = [_TensorPtr, ctypes.c_char_p]
    
    # --- Ops ---
    for fn_name in ['alo_add', 'alo_sub', 'alo_mul', 'alo_div_tensor', 'alo_matmul']:
        fn = getattr(_lib, fn_name)
        fn.restype = _TensorPtr
        fn.argtypes = [_TensorPtr, _TensorPtr]
    
    _lib.alo_scalar_mul.restype = _TensorPtr
    _lib.alo_scalar_mul.argtypes = [_TensorPtr, ctypes.c_float]
    
    _lib.alo_transpose.restype = _TensorPtr
    _lib.alo_transpose.argtypes = [_TensorPtr]
    
    # --- Activations ---
    for fn_name in ['alo_relu', 'alo_sigmoid', 'alo_tanh_act']:
        fn = getattr(_lib, fn_name)
        fn.restype = _TensorPtr
        fn.argtypes = [_TensorPtr]
    
    _lib.alo_softmax.restype = _TensorPtr
    _lib.alo_softmax.argtypes = [_TensorPtr, ctypes.c_int]
    
    # --- Reductions ---
    for fn_name in ['alo_sum', 'alo_mean', 'alo_max_val']:
        fn = getattr(_lib, fn_name)
        fn.restype = ctypes.c_float
        fn.argtypes = [_TensorPtr]
    
    # --- Loss ---
    _lib.alo_mse_loss.restype = _TensorPtr
    _lib.alo_mse_loss.argtypes = [_TensorPtr, _TensorPtr]
    
    _lib.alo_cross_entropy_loss.restype = _TensorPtr
    _lib.alo_cross_entropy_loss.argtypes = [_TensorPtr, _TensorPtr]
    
    # --- Linear ---
    _lib.alo_linear.restype = _TensorPtr
    _lib.alo_linear.argtypes = [_TensorPtr, _TensorPtr, _TensorPtr]
    
    # --- Autograd ---
    _lib.alo_backward.restype = None
    _lib.alo_backward.argtypes = [_TensorPtr]
    
    _lib.alo_zero_grad.restype = None
    _lib.alo_zero_grad.argtypes = [_TensorPtr]
    
    # --- SGD ---
    _lib.alo_sgd_create.restype = _SGDPtr
    _lib.alo_sgd_create.argtypes = [
        ctypes.POINTER(_TensorPtr), ctypes.c_int,
        ctypes.c_float, ctypes.c_float
    ]
    _lib.alo_sgd_step.restype = None
    _lib.alo_sgd_step.argtypes = [_SGDPtr]
    
    _lib.alo_sgd_free.restype = None
    _lib.alo_sgd_free.argtypes = [_SGDPtr]

_setup_bindings()


# ============================================================
#  Helper: shape to C array
# ============================================================

def _shape_to_c(shape):
    arr = (ctypes.c_int * len(shape))(*shape)
    return arr, len(shape)


# ============================================================
#  Tensor class (Python wrapper)
# ============================================================

class Tensor:
    """
    alofen.Tensor - wrapper quanh C tensor.
    
    Supports:
        +, -, *, /, @  (element-wise and matmul)
        .relu(), .sigmoid(), .tanh(), .softmax()
        .sum(), .mean(), .max()
        .backward()    (autograd)
        .numpy()       (convert to numpy)
    """
    
    def __init__(self, _ptr, shape, requires_grad=False):
        self._ptr = _ptr
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.requires_grad = requires_grad
        
        if requires_grad:
            # Set requires_grad flag in C struct
            # Access the struct field directly via offset
            # AloTensor: data(8) + grad(8) + shape(32) + strides(32) + ndim(4) + size(8) + dtype(4) + backend(4) + requires_grad(4)
            offset = 8 + 8 + 32 + 32 + 4 + 8 + 4 + 4  # = 100
            ctypes.c_int.from_address(_ptr + offset).value = 1
    
    @property
    def size(self):
        s = 1
        for d in self.shape:
            s *= d
        return s
    
    @property
    def data(self):
        """Access raw float data as numpy array"""
        # data pointer is first field in struct
        data_ptr = ctypes.c_void_p.from_address(self._ptr).value
        arr = (ctypes.c_float * self.size).from_address(data_ptr)
        return np.ctypeslib.as_array(arr).reshape(self.shape).copy()
    
    @property 
    def grad(self):
        """Access gradient as numpy array"""
        # grad pointer is second field (offset 8)
        grad_ptr_val = ctypes.c_void_p.from_address(self._ptr + 8).value
        if not grad_ptr_val:
            return None
        arr = (ctypes.c_float * self.size).from_address(grad_ptr_val)
        return np.ctypeslib.as_array(arr).reshape(self.shape).copy()
    
    def numpy(self):
        """Convert to numpy array"""
        return self.data
    
    def __repr__(self):
        data = self.data
        return f"alofen.Tensor(shape={self.shape}, data=\n{data})"
    
    def __str__(self):
        return self.__repr__()
    
    # --- Arithmetic operators ---
    
    def __add__(self, other):
        if isinstance(other, (int, float)):
            other = full_like(self, other)
        result_ptr = _lib.alo_add(self._ptr, other._ptr)
        return Tensor(result_ptr, self.shape)
    
    def __sub__(self, other):
        if isinstance(other, (int, float)):
            other = full_like(self, other)
        result_ptr = _lib.alo_sub(self._ptr, other._ptr)
        return Tensor(result_ptr, self.shape)
    
    def __mul__(self, other):
        if isinstance(other, (int, float)):
            result_ptr = _lib.alo_scalar_mul(self._ptr, ctypes.c_float(other))
            return Tensor(result_ptr, self.shape)
        result_ptr = _lib.alo_mul(self._ptr, other._ptr)
        return Tensor(result_ptr, self.shape)
    
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            other = full_like(self, other)
        result_ptr = _lib.alo_div_tensor(self._ptr, other._ptr)
        return Tensor(result_ptr, self.shape)
    
    def __matmul__(self, other):
        """Matrix multiplication: a @ b"""
        out_shape = (self.shape[0], other.shape[1])
        result_ptr = _lib.alo_matmul(self._ptr, other._ptr)
        return Tensor(result_ptr, out_shape)
    
    def __neg__(self):
        return self * (-1.0)
    
    # --- Activation methods ---
    
    def relu(self):
        return Tensor(_lib.alo_relu(self._ptr), self.shape)
    
    def sigmoid(self):
        return Tensor(_lib.alo_sigmoid(self._ptr), self.shape)
    
    def tanh(self):
        return Tensor(_lib.alo_tanh_act(self._ptr), self.shape)
    
    def softmax(self, axis=-1):
        return Tensor(_lib.alo_softmax(self._ptr, axis), self.shape)
    
    # --- Reductions ---
    
    def sum(self):
        return float(_lib.alo_sum(self._ptr))
    
    def mean(self):
        return float(_lib.alo_mean(self._ptr))
    
    def max(self):
        return float(_lib.alo_max_val(self._ptr))
    
    # --- Matrix ops ---
    
    def T(self):
        """Transpose (2D only)"""
        result_ptr = _lib.alo_transpose(self._ptr)
        return Tensor(result_ptr, (self.shape[1], self.shape[0]))
    
    # --- Autograd ---
    
    def backward(self):
        _lib.alo_backward(self._ptr)
    
    def zero_grad(self):
        _lib.alo_zero_grad(self._ptr)
    
    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            try:
                _lib.alo_tensor_free(self._ptr)
            except:
                pass


# ============================================================
#  Module-level tensor constructors (like torch.zeros, etc.)
# ============================================================

def tensor(data, requires_grad=False):
    """
    Create tensor from Python list or numpy array.
    
    Example:
        x = alofen.tensor([[1, 2, 3], [4, 5, 6]])
        x = alofen.tensor([1.0, 2.0, 3.0], requires_grad=True)
    """
    arr = np.array(data, dtype=np.float32)
    shape = list(arr.shape)
    flat = arr.flatten()
    
    c_data = (ctypes.c_float * len(flat))(*flat)
    c_shape, ndim = _shape_to_c(shape)
    
    ptr = _lib.alo_tensor_from_data(c_data, c_shape, ndim)
    return Tensor(ptr, shape, requires_grad=requires_grad)

def zeros(*shape):
    """alofen.zeros(3, 4) -> zero tensor of shape (3, 4)"""
    if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        shape = tuple(shape[0])
    c_shape, ndim = _shape_to_c(shape)
    ptr = _lib.alo_tensor_zeros(c_shape, ndim)
    return Tensor(ptr, shape)

def ones(*shape):
    if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        shape = tuple(shape[0])
    c_shape, ndim = _shape_to_c(shape)
    ptr = _lib.alo_tensor_ones(c_shape, ndim)
    return Tensor(ptr, shape)

def rand(*shape):
    if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        shape = tuple(shape[0])
    c_shape, ndim = _shape_to_c(shape)
    ptr = _lib.alo_tensor_rand(c_shape, ndim)
    return Tensor(ptr, shape)

def randn(*shape):
    """Random normal (Box-Muller, done in Python)"""
    arr = np.random.randn(*shape).astype(np.float32)
    return tensor(arr)

def full_like(t, value):
    arr = np.full(t.shape, value, dtype=np.float32)
    return tensor(arr)

# ============================================================
#  Functional API (like torch.nn.functional)
# ============================================================

def relu(x):
    return x.relu()

def sigmoid(x):
    return x.sigmoid()

def tanh(x):
    return x.tanh()

def softmax(x, axis=-1):
    return x.softmax(axis)

def mse_loss(pred, target):
    ptr = _lib.alo_mse_loss(pred._ptr, target._ptr)
    return Tensor(ptr, (1,))

def cross_entropy(pred, target):
    ptr = _lib.alo_cross_entropy_loss(pred._ptr, target._ptr)
    return Tensor(ptr, (1,))

def linear(x, weight, bias=None):
    bias_ptr = bias._ptr if bias else None
    out_shape = (x.shape[0], weight.shape[0])
    ptr = _lib.alo_linear(x._ptr, weight._ptr, bias_ptr)
    return Tensor(ptr, out_shape)


# ============================================================
#  Device class
# ============================================================

class Device:
    """
    Virtual Alofen accelerator.
    
    Example:
        dev = alofen.Device("VietChip-1", cores=4)
        dev.info()
        dev.profile()
    """
    
    def __init__(self, name="AloChip-v1", cores=4):
        self._ptr = _lib.alo_device_create(
            name.encode('utf-8'), cores
        )
        self.name = name
        self.cores = cores
    
    def info(self):
        _lib.alo_device_print_info(self._ptr)
    
    def profile(self):
        _lib.alo_print_profile(self._ptr)
    
    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            try:
                _lib.alo_device_destroy(self._ptr)
            except:
                pass
    
    def __repr__(self):
        return f"alofen.Device('{self.name}', cores={self.cores})"


# ============================================================
#  nn module (like torch.nn)
# ============================================================

class nn:
    """Neural network building blocks"""
    
    class Linear:
        """Fully connected layer: y = x @ W^T + b"""
        
        def __init__(self, in_features, out_features, bias=True):
            self.in_features = in_features
            self.out_features = out_features
            
            # Xavier initialization
            scale = np.sqrt(2.0 / (in_features + out_features))
            self.weight = tensor(
                np.random.randn(out_features, in_features).astype(np.float32) * scale,
                requires_grad=True
            )
            self.bias = None
            if bias:
                self.bias = tensor(
                    np.zeros(out_features, dtype=np.float32),
                    requires_grad=True
                )
        
        def __call__(self, x):
            return linear(x, self.weight, self.bias)
        
        def parameters(self):
            params = [self.weight]
            if self.bias:
                params.append(self.bias)
            return params
        
        def __repr__(self):
            return f"alofen.nn.Linear({self.in_features}, {self.out_features})"
    
    class ReLU:
        def __call__(self, x):
            return relu(x)
        def __repr__(self):
            return "alofen.nn.ReLU()"
    
    class Sigmoid:
        def __call__(self, x):
            return sigmoid(x)
        def __repr__(self):
            return "alofen.nn.Sigmoid()"
    
    class Sequential:
        """Stack layers sequentially"""
        
        def __init__(self, *layers):
            self.layers = list(layers)
        
        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x
        
        def parameters(self):
            params = []
            for layer in self.layers:
                if hasattr(layer, 'parameters'):
                    params.extend(layer.parameters())
            return params
        
        def __repr__(self):
            lines = [f"  ({i}): {layer}" for i, layer in enumerate(self.layers)]
            return "alofen.nn.Sequential(\n" + "\n".join(lines) + "\n)"


# ============================================================
#  Optimizer module
# ============================================================

class optim:
    """Optimizers"""
    
    class SGD:
        def __init__(self, params, lr=0.01, momentum=0.0):
            self.params = list(params)
            self.lr = lr
            self.momentum = momentum
            self.velocities = [np.zeros(p.shape) for p in self.params]
        
        def step(self):
            for i, p in enumerate(self.params):
                if p.grad is not None:
                    g = p.grad
                    if self.momentum > 0:
                        self.velocities[i] = self.momentum * self.velocities[i] + g
                        g = self.velocities[i]
                    
                    # Update data in-place via C pointer
                    data_ptr = ctypes.c_void_p.from_address(p._ptr).value
                    arr = (ctypes.c_float * p.size).from_address(data_ptr)
                    flat_g = g.flatten()
                    for j in range(p.size):
                        arr[j] -= self.lr * flat_g[j]
        
        def zero_grad(self):
            for p in self.params:
                p.zero_grad()


# ============================================================
#  Version info
# ============================================================

__version__ = "0.1.0"
__author__ = "Alofen Project"

def about():
    print(f"""
    ╔═══════════════════════════════════════════╗
    ║            A L O F E N  v{__version__}           ║
    ║  AI Framework with Virtual Accelerator    ║
    ║                                           ║
    ║  Backend : C ({os.name})                     ║
    ║  Python  : {sys.version.split()[0]}                       ║
    ║  NumPy   : {np.__version__}                       ║
    ╚═══════════════════════════════════════════╝
    """)
