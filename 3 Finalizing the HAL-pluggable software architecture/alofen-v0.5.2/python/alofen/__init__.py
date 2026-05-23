"""
Alofen - AI Framework with Virtual Accelerator
Python Frontend (binds to C backend via ctypes)

v0.2.0 - INT8 Quantization + Real-Time Scheduler

Usage:
    import alofen

    device = alofen.Device("AloChip-v1", cores=4)
    x = alofen.tensor([[1, 2], [3, 4]])
    y = x @ alofen.randn(2, 3)

    # Quantize for fast inference
    xq = alofen.quantize(x)
    print(xq.dtype)  # 'int8'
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
    """Find libalofen.so (Linux/Mac) or alofen.dll (Windows)"""

    if sys.platform == "win32":
        lib_names = ["alofen.dll", "libalofen.dll"]
    else:
        lib_names = ["libalofen.so"]

    search_dirs = [
        Path(__file__).parent,
        Path(__file__).parent.parent / "build",
        Path(__file__).parent.parent,
        Path.cwd(),
        Path.cwd() / "build",
    ]

    for d in search_dirs:
        for name in lib_names:
            p = d / name
            if p.exists():
                return str(p)

    found = ctypes.util.find_library("alofen")
    if found:
        return found

    if sys.platform == "win32":
        raise ImportError(
            "Cannot find alofen.dll. Build first:\n"
            "  .\\build.bat\n"
        )
    else:
        raise ImportError(
            "Cannot find libalofen.so. Build first:\n"
            "  make\n"
        )

_lib = ctypes.CDLL(_find_lib())

# Initialize SIMD detection (v0.5)
try:
    _lib.alo_simd_init.restype = None
    _lib.alo_simd_init.argtypes = []
    _lib.alo_simd_init()
except AttributeError:
    pass  # older DLL without SIMD

# ============================================================
#  Pointer types
# ============================================================

_TensorPtr = ctypes.c_void_p
_DevicePtr = ctypes.c_void_p
_SGDPtr = ctypes.c_void_p

# ============================================================
#  Bind C functions
# ============================================================

def _setup_bindings():
    """Declare function signatures for ctypes"""

    # --- Device ---
    _lib.alo_device_create.restype = _DevicePtr
    _lib.alo_device_create.argtypes = [ctypes.c_char_p, ctypes.c_int]

    _lib.alo_device_destroy.restype = None
    _lib.alo_device_destroy.argtypes = [_DevicePtr]

    _lib.alo_device_print_info.restype = None
    _lib.alo_device_print_info.argtypes = [_DevicePtr]

    _lib.alo_print_profile.restype = None
    _lib.alo_print_profile.argtypes = [_DevicePtr]

    # --- Scheduler ---
    _lib.alo_sched_init.restype = None
    _lib.alo_sched_init.argtypes = [_DevicePtr, ctypes.c_int]

    _lib.alo_sched_run.restype = ctypes.c_int
    _lib.alo_sched_run.argtypes = [_DevicePtr]

    _lib.alo_sched_print_report.restype = None
    _lib.alo_sched_print_report.argtypes = [_DevicePtr]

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

    # --- INT8 Quantization ---
    _lib.alo_quantize.restype = _TensorPtr
    _lib.alo_quantize.argtypes = [_TensorPtr, ctypes.c_void_p]

    _lib.alo_dequantize.restype = _TensorPtr
    _lib.alo_dequantize.argtypes = [_TensorPtr]

    _lib.alo_matmul_int8.restype = _TensorPtr
    _lib.alo_matmul_int8.argtypes = [_TensorPtr, _TensorPtr]

    _lib.alo_relu_int8.restype = _TensorPtr
    _lib.alo_relu_int8.argtypes = [_TensorPtr]

    _lib.alo_linear_int8.restype = _TensorPtr
    _lib.alo_linear_int8.argtypes = [_TensorPtr, _TensorPtr, _TensorPtr]

    _lib.alo_quantize_error.restype = ctypes.c_float
    _lib.alo_quantize_error.argtypes = [_TensorPtr, _TensorPtr]

    # --- v0.3: Conv2D ---
    _lib.alo_conv2d.restype = _TensorPtr
    _lib.alo_conv2d.argtypes = [
        _TensorPtr, _TensorPtr, _TensorPtr,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]

    # --- v0.3: Pooling ---
    _lib.alo_maxpool2d.restype = _TensorPtr
    _lib.alo_maxpool2d.argtypes = [
        _TensorPtr, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]

    _lib.alo_avgpool2d.restype = _TensorPtr
    _lib.alo_avgpool2d.argtypes = [
        _TensorPtr, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]

    _lib.alo_global_avgpool.restype = _TensorPtr
    _lib.alo_global_avgpool.argtypes = [_TensorPtr]

    # --- v0.3: BatchNorm ---
    _lib.alo_batchnorm.restype = _TensorPtr
    _lib.alo_batchnorm.argtypes = [
        _TensorPtr, _TensorPtr, _TensorPtr,
        _TensorPtr, _TensorPtr, ctypes.c_float
    ]

    # --- v0.3: Reshape / Flatten / Concat / Clip ---
    _lib.alo_reshape.restype = _TensorPtr
    _lib.alo_reshape.argtypes = [_TensorPtr, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

    _lib.alo_flatten.restype = _TensorPtr
    _lib.alo_flatten.argtypes = [_TensorPtr, ctypes.c_int]

    _lib.alo_concat.restype = _TensorPtr
    _lib.alo_concat.argtypes = [ctypes.POINTER(_TensorPtr), ctypes.c_int, ctypes.c_int]

    _lib.alo_clip.restype = _TensorPtr
    _lib.alo_clip.argtypes = [_TensorPtr, ctypes.c_float, ctypes.c_float]

    # --- v0.3: ONNX ---
    _lib.alo_load_onnx.restype = ctypes.c_void_p
    _lib.alo_load_onnx.argtypes = [ctypes.c_char_p]

    _lib.alo_graph_run.restype = _TensorPtr
    _lib.alo_graph_run.argtypes = [ctypes.c_void_p, _TensorPtr]

    _lib.alo_graph_print.restype = None
    _lib.alo_graph_print.argtypes = [ctypes.c_void_p]

    _lib.alo_graph_destroy.restype = None
    _lib.alo_graph_destroy.argtypes = [ctypes.c_void_p]

    # --- v0.3.1: Graph Optimizer ---
    _lib.alo_graph_optimize.restype = ctypes.c_int
    _lib.alo_graph_optimize.argtypes = [ctypes.c_void_p]

    _lib.alo_conv2d_fused.restype = _TensorPtr
    _lib.alo_conv2d_fused.argtypes = [
        _TensorPtr, _TensorPtr, _TensorPtr,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float
    ]

    # Crypto bindings
    _lib.alo_save_encrypted.restype = ctypes.c_int
    _lib.alo_save_encrypted.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8)
    ]
    _lib.alo_load_encrypted.restype = ctypes.c_int
    _lib.alo_load_encrypted.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint8)
    ]

    # --- v0.5: Profiler ---
    _lib.alo_profiler_enable.restype = None
    _lib.alo_profiler_enable.argtypes = []
    _lib.alo_profiler_disable.restype = None
    _lib.alo_profiler_disable.argtypes = []
    _lib.alo_profiler_reset.restype = None
    _lib.alo_profiler_reset.argtypes = []
    _lib.alo_profiler_report.restype = None
    _lib.alo_profiler_report.argtypes = []

_setup_bindings()


def profiler_enable():
    """Enable per-layer profiling for next graph.run()"""
    _lib.alo_profiler_reset()
    _lib.alo_profiler_enable()

def profiler_disable():
    _lib.alo_profiler_disable()

def profiler_reset():
    _lib.alo_profiler_reset()

def profiler_report():
    """Print per-layer profiling report"""
    _lib.alo_profiler_report()


# ============================================================
#  Helper
# ============================================================

def _shape_to_c(shape):
    arr = (ctypes.c_int * len(shape))(*shape)
    return arr, len(shape)


# ============================================================
#  Tensor class
# ============================================================

class Tensor:
    """
    alofen.Tensor - wraps C tensor pointer.

    Supports:
        +, -, *, /, @  (element-wise and matmul)
        .relu(), .sigmoid(), .tanh(), .softmax()
        .sum(), .mean(), .max()
        .backward()    (autograd)
        .numpy()       (convert to numpy)
        .quantize()    (convert to INT8)
    """

    def __init__(self, _ptr, shape, dtype='float32', requires_grad=False):
        self._ptr = _ptr
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.dtype = dtype
        self.requires_grad = requires_grad

        if requires_grad and dtype == 'float32':
            # AloTensor struct offset for requires_grad field:
            # data(8) + data_int8(8) + grad(8) + shape(32) + strides(32)
            # + ndim(4) + padding(4) + size(8) + dtype(4) + backend(4) = 112
            offset = 112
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
        if self.dtype == 'int8':
            # data_int8 is the 2nd pointer field (offset 8)
            ptr_val = ctypes.c_void_p.from_address(self._ptr + 8).value
            if not ptr_val:
                return None
            arr = (ctypes.c_int8 * self.size).from_address(ptr_val)
            return np.ctypeslib.as_array(arr).reshape(self.shape).copy()
        # float32: data is first field
        data_ptr = ctypes.c_void_p.from_address(self._ptr).value
        arr = (ctypes.c_float * self.size).from_address(data_ptr)
        return np.ctypeslib.as_array(arr).reshape(self.shape).copy()

    @property
    def grad(self):
        """Access gradient as numpy array"""
        # grad pointer is 3rd field (offset 16: data + data_int8)
        grad_ptr_val = ctypes.c_void_p.from_address(self._ptr + 16).value
        if not grad_ptr_val:
            return None
        arr = (ctypes.c_float * self.size).from_address(grad_ptr_val)
        return np.ctypeslib.as_array(arr).reshape(self.shape).copy()

    def numpy(self):
        """Convert to numpy array (dequantizes if INT8)"""
        if self.dtype == 'int8':
            deq_ptr = _lib.alo_dequantize(self._ptr)
            if not deq_ptr:
                return self.data.astype(np.float32)
            t = Tensor(deq_ptr, self.shape, dtype='float32')
            return t.data
        return self.data

    def quantize(self):
        """Quantize this tensor to INT8"""
        q_ptr = _lib.alo_quantize(self._ptr, None)
        return Tensor(q_ptr, self.shape, dtype='int8')

    def dequantize(self):
        """Dequantize INT8 tensor back to float32"""
        d_ptr = _lib.alo_dequantize(self._ptr)
        return Tensor(d_ptr, self.shape, dtype='float32')

    def __repr__(self):
        data = self.data
        return f"alofen.Tensor(shape={self.shape}, dtype={self.dtype}, data=\n{data})"

    def __str__(self):
        return self.__repr__()

    # --- Arithmetic ---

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
        if self.dtype == 'int8' and other.dtype == 'int8':
            out_shape = (self.shape[0], other.shape[1])
            result_ptr = _lib.alo_matmul_int8(self._ptr, other._ptr)
            return Tensor(result_ptr, out_shape, dtype='float32')
        out_shape = (self.shape[0], other.shape[1])
        result_ptr = _lib.alo_matmul(self._ptr, other._ptr)
        return Tensor(result_ptr, out_shape)

    def __neg__(self):
        return self * (-1.0)

    # --- Activations ---

    def relu(self):
        if self.dtype == 'int8':
            return Tensor(_lib.alo_relu_int8(self._ptr), self.shape, dtype='int8')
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
#  Tensor constructors
# ============================================================

def tensor(data, requires_grad=False):
    """Create tensor from Python list or numpy array."""
    arr = np.array(data, dtype=np.float32)
    shape = list(arr.shape)
    flat = arr.flatten()

    c_data = (ctypes.c_float * len(flat))(*flat)
    c_shape, ndim = _shape_to_c(shape)

    ptr = _lib.alo_tensor_from_data(c_data, c_shape, ndim)
    return Tensor(ptr, shape, requires_grad=requires_grad)

def zeros(*shape):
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
    """Random normal distribution"""
    arr = np.random.randn(*shape).astype(np.float32)
    return tensor(arr)

def full_like(t, value):
    arr = np.full(t.shape, value, dtype=np.float32)
    return tensor(arr)


# ============================================================
#  Quantization API
# ============================================================

def quantize(t):
    """Quantize a float32 tensor to INT8."""
    return t.quantize()

def dequantize(t):
    """Dequantize an INT8 tensor back to float32."""
    return t.dequantize()

def quantize_error(original, quantized):
    """Compute RMSE between original float and quantized tensor."""
    return float(_lib.alo_quantize_error(original._ptr, quantized._ptr))


# ============================================================
#  Functional API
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

def linear_int8(x, weight, bias=None):
    """INT8 quantized linear layer"""
    bias_ptr = bias._ptr if bias else None
    out_shape = (x.shape[0], weight.shape[0])
    ptr = _lib.alo_linear_int8(x._ptr, weight._ptr, bias_ptr)
    return Tensor(ptr, out_shape, dtype='float32')

def matmul_int8(a, b):
    """INT8 matrix multiply"""
    out_shape = (a.shape[0], b.shape[1])
    ptr = _lib.alo_matmul_int8(a._ptr, b._ptr)
    return Tensor(ptr, out_shape, dtype='float32')


# v0.3 functional API

def conv2d(x, weight, bias=None, stride=1, padding=0, groups=1):
    """Conv2D: x=[N,C,H,W], weight=[OC,IC/g,KH,KW]"""
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    bias_ptr = bias._ptr if bias else None
    ptr = _lib.alo_conv2d(x._ptr, weight._ptr, bias_ptr, sh, sw, ph, pw, groups)
    if not ptr:
        raise RuntimeError("conv2d failed")
    N = x.shape[0]
    OC = weight.shape[0]
    KH, KW = weight.shape[2], weight.shape[3]
    OH = (x.shape[2] + 2 * ph - KH) // sh + 1
    OW = (x.shape[3] + 2 * pw - KW) // sw + 1
    return Tensor(ptr, (N, OC, OH, OW))

def maxpool2d(x, kernel_size=2, stride=2, padding=0):
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    ptr = _lib.alo_maxpool2d(x._ptr, kh, kw, sh, sw, ph, pw)
    N, C = x.shape[0], x.shape[1]
    OH = (x.shape[2] + 2 * ph - kh) // sh + 1
    OW = (x.shape[3] + 2 * pw - kw) // sw + 1
    return Tensor(ptr, (N, C, OH, OW))

def avgpool2d(x, kernel_size=2, stride=2, padding=0):
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    ptr = _lib.alo_avgpool2d(x._ptr, kh, kw, sh, sw, ph, pw)
    N, C = x.shape[0], x.shape[1]
    OH = (x.shape[2] + 2 * ph - kh) // sh + 1
    OW = (x.shape[3] + 2 * pw - kw) // sw + 1
    return Tensor(ptr, (N, C, OH, OW))

def global_avgpool(x):
    ptr = _lib.alo_global_avgpool(x._ptr)
    return Tensor(ptr, (x.shape[0], x.shape[1], 1, 1))

def batchnorm(x, gamma, beta, running_mean, running_var, eps=1e-5):
    ptr = _lib.alo_batchnorm(x._ptr, gamma._ptr, beta._ptr,
                              running_mean._ptr, running_var._ptr,
                              ctypes.c_float(eps))
    return Tensor(ptr, x.shape)

def flatten(x, start_dim=1):
    ptr = _lib.alo_flatten(x._ptr, start_dim)
    flat_size = 1
    for i in range(start_dim, x.ndim):
        flat_size *= x.shape[i]
    new_shape = list(x.shape[:start_dim]) + [flat_size]
    return Tensor(ptr, tuple(new_shape))

def reshape(x, new_shape):
    c_shape, ndim = _shape_to_c(new_shape)
    ptr = _lib.alo_reshape(x._ptr, c_shape, ndim)
    # Resolve -1
    total = x.size
    known = 1
    neg = -1
    out = list(new_shape)
    for i, s in enumerate(out):
        if s == -1: neg = i
        else: known *= s
    if neg >= 0: out[neg] = total // known
    return Tensor(ptr, tuple(out))

def concat(tensors, axis=0):
    ptrs = (_TensorPtr * len(tensors))(*[t._ptr for t in tensors])
    ptr = _lib.alo_concat(ptrs, len(tensors), axis)
    out_shape = list(tensors[0].shape)
    out_shape[axis] = sum(t.shape[axis] for t in tensors)
    return Tensor(ptr, tuple(out_shape))

def clip(x, min_val, max_val):
    ptr = _lib.alo_clip(x._ptr, ctypes.c_float(min_val), ctypes.c_float(max_val))
    return Tensor(ptr, x.shape)


# ============================================================
#  ONNX Model Loader
# ============================================================

class OnnxModel:
    """
    Load and run ONNX models through the C backend.

    Usage:
        model = alofen.OnnxModel("model.onnx")
        model.print_graph()
        output = model(input_tensor)
    """

    def __init__(self, filepath, optimize=True):
        self._ptr = _lib.alo_load_onnx(filepath.encode('utf-8'))
        if not self._ptr:
            raise RuntimeError(f"Failed to load ONNX: {filepath}")
        self.filepath = filepath
        if optimize:
            self.optimize()

    def optimize(self):
        """Run graph optimization passes (Conv+BN fusion, activation fusion, etc.)"""
        return _lib.alo_graph_optimize(self._ptr)
        self.filepath = filepath

    def __call__(self, x):
        out_ptr = _lib.alo_graph_run(self._ptr, x._ptr)
        if not out_ptr:
            raise RuntimeError("ONNX graph run failed")
        # Read output shape from C tensor
        ndim_val = ctypes.c_int.from_address(out_ptr + 88).value
        shape = []
        for i in range(ndim_val):
            shape.append(ctypes.c_int.from_address(out_ptr + 24 + i * 4).value)
        return Tensor(out_ptr, tuple(shape))

    def print_graph(self):
        _lib.alo_graph_print(self._ptr)

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            try:
                _lib.alo_graph_destroy(self._ptr)
            except:
                pass

    def __repr__(self):
        return f"alofen.OnnxModel('{self.filepath}')"

    def encrypt_save(self, filepath, key, iv=None):
        """
        Encrypt and save model weights to .alofen file.

        Args:
            filepath: Output file path
            key: 16-byte AES-128 key (bytes or hex string)
            iv:  16-byte IV (auto-generated if None)
        """
        if isinstance(key, str):
            key = bytes.fromhex(key)
        assert len(key) == 16, "Key must be 16 bytes (AES-128)"
        if iv is None:
            import os
            iv = os.urandom(16)
        elif isinstance(iv, str):
            iv = bytes.fromhex(iv)
        assert len(iv) == 16, "IV must be 16 bytes"

        key_arr = (ctypes.c_uint8 * 16)(*key)
        iv_arr = (ctypes.c_uint8 * 16)(*iv)
        ret = _lib.alo_save_encrypted(self._ptr, filepath.encode('utf-8'),
                                       key_arr, iv_arr)
        if ret != 0:
            raise RuntimeError(f"Failed to encrypt model: {filepath}")

    def decrypt_load(self, filepath, key):
        """
        Load encrypted weights from .alofen file into this model's graph.

        Args:
            filepath: Encrypted .alofen file path
            key: 16-byte AES-128 key (bytes or hex string)
        """
        if isinstance(key, str):
            key = bytes.fromhex(key)
        assert len(key) == 16, "Key must be 16 bytes (AES-128)"
        key_arr = (ctypes.c_uint8 * 16)(*key)
        ret = _lib.alo_load_encrypted(self._ptr, filepath.encode('utf-8'), key_arr)
        if ret < 0:
            raise RuntimeError(f"Failed to decrypt model: {filepath}")
        return ret


# ============================================================
#  Device class
# ============================================================

# Scheduler policy constants
SCHED_FIFO = 0
SCHED_EDF = 1
SCHED_FIXED_PRIORITY = 2

class Device:
    """
    Virtual Alofen accelerator.

    Example:
        dev = alofen.Device("AloChip-v1", cores=4)
        dev.set_scheduler(alofen.SCHED_EDF)
        dev.info()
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

    def set_scheduler(self, policy=SCHED_FIFO):
        """Set scheduling policy: SCHED_FIFO, SCHED_EDF, SCHED_FIXED_PRIORITY"""
        _lib.alo_sched_init(self._ptr, policy)

    def run_scheduler(self):
        """Execute all submitted tasks according to scheduling policy"""
        return _lib.alo_sched_run(self._ptr)

    def scheduler_report(self):
        """Print real-time scheduler report with deadline compliance"""
        _lib.alo_sched_print_report(self._ptr)

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            try:
                _lib.alo_device_destroy(self._ptr)
            except:
                pass

    def __repr__(self):
        return f"alofen.Device('{self.name}', cores={self.cores})"


# ============================================================
#  nn module
# ============================================================

class nn:
    """Neural network building blocks with Python-side autograd"""

    class Linear:
        """Fully connected layer: y = x @ W^T + b"""

        def __init__(self, in_features, out_features, bias=True):
            self.in_features = in_features
            self.out_features = out_features

            scale = np.sqrt(2.0 / (in_features + out_features))
            w_data = np.random.randn(out_features, in_features).astype(np.float32) * scale
            b_data = np.zeros(out_features, dtype=np.float32)

            self.weight = tensor(w_data, requires_grad=True)
            self.bias = tensor(b_data, requires_grad=True) if bias else None

            # Numpy mirrors for gradient computation
            self._w = w_data.copy()
            self._b = b_data.copy() if bias else None
            self._grad_w = np.zeros_like(self._w)
            self._grad_b = np.zeros_like(self._b) if bias else None
            self._last_input = None

            # INT8 quantized mode
            self._weight_q = None
            self._use_int8 = False

        def __call__(self, x):
            if self._use_int8 and x.dtype == 'int8':
                return linear_int8(x, self._weight_q, self.bias)
            # Save input for backward
            self._last_input = x.data if isinstance(x, Tensor) else x
            # Compute: out = input @ W^T + b
            out_np = self._last_input @ self._w.T
            if self._b is not None:
                out_np = out_np + self._b
            return tensor(out_np)

        def backward(self, grad_output):
            """Compute gradients and return grad w.r.t. input"""
            # grad_output: [batch, out_features]
            # dW = grad_output^T @ input  -> [out, in]
            # db = sum(grad_output, axis=0)
            # d_input = grad_output @ W  -> [batch, in]
            self._grad_w += grad_output.T @ self._last_input
            if self._b is not None:
                self._grad_b += grad_output.sum(axis=0)
            return grad_output @ self._w

        def sync_weights(self):
            """Copy numpy weights back to C tensors"""
            data_ptr = ctypes.c_void_p.from_address(self.weight._ptr).value
            arr = (ctypes.c_float * self.weight.size).from_address(data_ptr)
            flat = self._w.flatten()
            for j in range(len(flat)):
                arr[j] = flat[j]
            if self.bias and self._b is not None:
                data_ptr = ctypes.c_void_p.from_address(self.bias._ptr).value
                arr = (ctypes.c_float * self.bias.size).from_address(data_ptr)
                for j in range(len(self._b)):
                    arr[j] = self._b[j]

        def parameters(self):
            params = [self.weight]
            if self.bias:
                params.append(self.bias)
            return params

        def quantize_weights(self):
            """Quantize weights to INT8 for fast inference"""
            self.sync_weights()
            self._weight_q = self.weight.quantize()
            self._use_int8 = True

        def __repr__(self):
            q = " [INT8]" if self._use_int8 else ""
            return f"alofen.nn.Linear({self.in_features}, {self.out_features}){q}"

    class ReLU:
        def __call__(self, x):
            if isinstance(x, Tensor):
                self._mask = (x.data > 0).astype(np.float32)
                return tensor(x.data * self._mask)
            self._mask = (x > 0).astype(np.float32)
            return x * self._mask

        def backward(self, grad_output):
            return grad_output * self._mask

        def __repr__(self):
            return "alofen.nn.ReLU()"

    class Sigmoid:
        def __call__(self, x):
            d = x.data if isinstance(x, Tensor) else x
            self._out = 1.0 / (1.0 + np.exp(-d.astype(np.float64)))
            self._out = self._out.astype(np.float32)
            return tensor(self._out)

        def backward(self, grad_output):
            return grad_output * self._out * (1.0 - self._out)

        def __repr__(self):
            return "alofen.nn.Sigmoid()"

    # --- v0.3 layers ---

    class Conv2d:
        """Conv2D layer: weight [OC, IC/groups, KH, KW]"""

        def __init__(self, in_channels, out_channels, kernel_size,
                     stride=1, padding=0, groups=1, bias=True):
            self.in_channels = in_channels
            self.out_channels = out_channels
            kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
            self.kernel_size = (kh, kw)
            self.stride = stride if isinstance(stride, tuple) else (stride, stride)
            self.padding = padding if isinstance(padding, tuple) else (padding, padding)
            self.groups = groups

            ic_per_g = in_channels // groups
            scale = np.sqrt(2.0 / (ic_per_g * kh * kw))
            w_data = np.random.randn(out_channels, ic_per_g, kh, kw).astype(np.float32) * scale
            self.weight = tensor(w_data)
            self.bias_t = tensor(np.zeros(out_channels, dtype=np.float32)) if bias else None

        def __call__(self, x):
            return conv2d(x, self.weight, self.bias_t,
                          stride=self.stride, padding=self.padding, groups=self.groups)

        def parameters(self):
            p = [self.weight]
            if self.bias_t: p.append(self.bias_t)
            return p

        def __repr__(self):
            return (f"alofen.nn.Conv2d({self.in_channels}, {self.out_channels}, "
                    f"kernel_size={self.kernel_size}, stride={self.stride}, "
                    f"padding={self.padding}, groups={self.groups})")

    class MaxPool2d:
        def __init__(self, kernel_size=2, stride=2, padding=0):
            self.kernel_size = kernel_size
            self.stride = stride
            self.padding = padding

        def __call__(self, x):
            return maxpool2d(x, self.kernel_size, self.stride, self.padding)

        def __repr__(self):
            return f"alofen.nn.MaxPool2d(kernel_size={self.kernel_size}, stride={self.stride})"

    class BatchNorm2d:
        """BatchNorm (inference mode): fused scale+shift per channel"""

        def __init__(self, num_features, eps=1e-5):
            self.num_features = num_features
            self.eps = eps
            self.gamma = tensor(np.ones(num_features, dtype=np.float32))
            self.beta = tensor(np.zeros(num_features, dtype=np.float32))
            self.running_mean = tensor(np.zeros(num_features, dtype=np.float32))
            self.running_var = tensor(np.ones(num_features, dtype=np.float32))

        def __call__(self, x):
            return batchnorm(x, self.gamma, self.beta,
                             self.running_mean, self.running_var, self.eps)

        def parameters(self):
            return [self.gamma, self.beta]

        def __repr__(self):
            return f"alofen.nn.BatchNorm2d({self.num_features})"

    class Flatten:
        def __init__(self, start_dim=1):
            self.start_dim = start_dim

        def __call__(self, x):
            return flatten(x, self.start_dim)

        def backward(self, grad_output):
            return grad_output  # shape change only

        def __repr__(self):
            return f"alofen.nn.Flatten(start_dim={self.start_dim})"

    class GlobalAvgPool:
        def __call__(self, x):
            return global_avgpool(x)

        def __repr__(self):
            return "alofen.nn.GlobalAvgPool()"

    class Sequential:
        """Stack layers sequentially with Python-side backprop"""

        def __init__(self, *layers):
            self.layers = list(layers)

        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

        def backward(self, grad_output):
            """Backpropagate through all layers in reverse"""
            g = grad_output
            for layer in reversed(self.layers):
                if hasattr(layer, 'backward'):
                    g = layer.backward(g)
            return g

        def parameters(self):
            params = []
            for layer in self.layers:
                if hasattr(layer, 'parameters'):
                    params.extend(layer.parameters())
            return params

        def quantize(self):
            """Quantize all Linear layers to INT8"""
            for layer in self.layers:
                if isinstance(layer, nn.Linear):
                    layer.quantize_weights()

        def __repr__(self):
            lines = [f"  ({i}): {layer}" for i, layer in enumerate(self.layers)]
            return "alofen.nn.Sequential(\n" + "\n".join(lines) + "\n)"


# ============================================================
#  Optimizer module
# ============================================================

class optim:
    """Optimizers (works with Python-side autograd)"""

    class SGD:
        def __init__(self, params=None, lr=0.01, momentum=0.0):
            self.lr = lr
            self.momentum = momentum
            self._layers = []
            self._vel_w = []
            self._vel_b = []

        def bind(self, model):
            """Bind optimizer to a Sequential model for gradient access"""
            self._layers = [l for l in model.layers if isinstance(l, nn.Linear)]
            self._vel_w = [np.zeros_like(l._w) for l in self._layers]
            self._vel_b = [np.zeros_like(l._b) if l._b is not None else None
                          for l in self._layers]
            return self

        def step(self):
            for i, layer in enumerate(self._layers):
                gw = layer._grad_w
                if self.momentum > 0:
                    self._vel_w[i] = self.momentum * self._vel_w[i] + gw
                    gw = self._vel_w[i]
                layer._w -= self.lr * gw

                if layer._b is not None and layer._grad_b is not None:
                    gb = layer._grad_b
                    if self.momentum > 0:
                        self._vel_b[i] = self.momentum * self._vel_b[i] + gb
                        gb = self._vel_b[i]
                    layer._b -= self.lr * gb

        def zero_grad(self):
            for layer in self._layers:
                layer._grad_w.fill(0)
                if layer._grad_b is not None:
                    layer._grad_b.fill(0)


# ============================================================
#  Version info
# ============================================================

__version__ = "0.5.0"
__author__ = "Alofen Project"

def about():
    print(f"  ALOFEN v{__version__}")
    print(f"  AI Framework with Virtual Accelerator")
    print(f"  Backend : C ({os.name})")
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  NumPy   : {np.__version__}")
    print(f"  Features: Conv2D (im2col), Pool, BatchNorm, ONNX loader,")
    print(f"            Graph Optimizer (Conv+BN/ReLU fusion),")
    print(f"            INT8 Quantization, Real-Time Scheduler,")
    print(f"            Memory Pool, Computation Graph,")
    print(f"            MISRA-C 2012 Safety Layer, AES-128 Encryption")
    print()
