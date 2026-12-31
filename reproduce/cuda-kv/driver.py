"""Small CUDA Driver API binding. One primary context and stream per ordinal."""
from array import array
from contextlib import ExitStack, contextmanager
import ctypes as C
import sys

from audit import KERNELS, require

Ptr, Size, Address = C.c_void_p, C.c_size_t, C.c_uint64
Int, UInt, ref = C.c_int, C.c_uint32, C.POINTER


class Driver:
    def __init__(self):
        require(C.sizeof(Ptr) == 8 and array("i").itemsize == 4 and sys.byteorder == "little",
                "requires 64-bit little-endian host and 32-bit int")
        if sys.platform == "win32":
            lib = C.WinDLL("nvcuda.dll")
        elif sys.platform == "linux":
            lib = C.CDLL("libcuda.so.1")
        else:
            raise OSError("requires an NVIDIA CUDA driver on Linux or Windows")
        self.lib = lib
        signature = {
            "cuInit": [UInt], "cuDriverGetVersion": [ref(Int)],
            "cuDeviceGet": [ref(Int), Int], "cuDeviceGetName": [Ptr, Int, Int],
            "cuDeviceGetAttribute": [ref(Int), Int, Int],
            "cuDevicePrimaryCtxRetain": [ref(Ptr), Int], "cuDevicePrimaryCtxRelease_v2": [Int],
            "cuCtxSetCurrent": [Ptr], "cuStreamCreate": [ref(Ptr), UInt],
            "cuStreamDestroy_v2": [Ptr], "cuStreamSynchronize": [Ptr],
            "cuModuleLoadData": [ref(Ptr), Ptr], "cuModuleUnload": [Ptr],
            "cuModuleGetFunction": [ref(Ptr), Ptr, C.c_char_p],
            "cuMemAlloc_v2": [ref(Address), Size], "cuMemFree_v2": [Address],
            "cuMemcpyHtoD_v2": [Address, Ptr, Size], "cuMemcpyDtoH_v2": [Ptr, Address, Size],
            "cuLaunchKernel": [Ptr, UInt, UInt, UInt, UInt, UInt, UInt, UInt, Ptr, Ptr, Ptr],
        }
        lib.cuGetErrorString.argtypes = [Int, ref(C.c_char_p)]
        for name, args in signature.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = Int
            fn.errcheck = self.check
            setattr(self, name, fn)
        self.cuInit(0)
        version = Int()
        self.cuDriverGetVersion(C.byref(version))
        self.version = version.value

    def check(self, status, fn, args):
        if status:
            message = C.c_char_p()
            self.lib.cuGetErrorString(status, C.byref(message))
            raise RuntimeError(f"{fn.__name__} returned {status}: {message.value!r}")
        return status


class Buffer:
    def __init__(self, gpu, words, initial):
        self.gpu, self.words, self.ptr = gpu, words, Address()
        require(0 < words <= 16 * 1152 * 4096, "buffer out of bounds")
        gpu.api.cuMemAlloc_v2(C.byref(self.ptr), words * 4)
        gpu.pool.callback(gpu.api.cuMemFree_v2, self.ptr)
        if initial is not None:
            self.write(initial)

    def write(self, data):
        require(data.typecode == "i" and len(data) == self.words, "invalid input size")
        self.gpu.api.cuMemcpyHtoD_v2(self.ptr, data.buffer_info()[0], len(data)*4)

    def read(self, words=None):
        words = self.words if words is None else words
        require(0 < words <= self.words, "invalid read size")
        data = array("i", [0]) * words
        self.gpu.api.cuMemcpyDtoH_v2(data.buffer_info()[0], self.ptr, words*4)
        return data


class Device:
    def __init__(self, api, ordinal, image, lifetime):
        self.api, self.ordinal = api, ordinal
        self.ctx, self.stream, module = Ptr(), Ptr(), Ptr()
        dev, major, minor = Int(), Int(), Int()
        api.cuDeviceGet(C.byref(dev), ordinal)
        api.cuDeviceGetAttribute(C.byref(major), 75, dev)
        api.cuDeviceGetAttribute(C.byref(minor), 76, dev)
        require((major.value, minor.value) == (12, 0), f"device {ordinal} is not sm_120")
        name = C.create_string_buffer(256)
        api.cuDeviceGetName(name, len(name), dev)
        self.name = name.value.decode()
        api.cuDevicePrimaryCtxRetain(C.byref(self.ctx), dev)
        lifetime.callback(api.cuDevicePrimaryCtxRelease_v2, dev)
        self.select()
        api.cuStreamCreate(C.byref(self.stream), 0)
        lifetime.callback(self.release, api.cuStreamDestroy_v2, self.stream)
        api.cuModuleLoadData(C.byref(module), C.create_string_buffer(image))
        lifetime.callback(self.release, api.cuModuleUnload, module)
        self.functions = {}
        for name in sorted(KERNELS):
            fn = Ptr()
            api.cuModuleGetFunction(C.byref(fn), module, name.encode())
            self.functions[name] = fn

    def select(self):
        self.api.cuCtxSetCurrent(self.ctx)

    def release(self, fn, handle):
        self.select()
        fn(handle)

    @contextmanager
    def buffers(self):
        self.select()
        with ExitStack() as pool:
            self.pool = pool
            try:
                yield self
            finally:
                self.select()
                self.api.cuStreamSynchronize(self.stream)
                self.pool = None

    def alloc(self, words, data=None):
        return Buffer(self, words, data)

    def launch(self, name, grid, threads, *args):
        fields = [a.ptr if isinstance(a, Buffer) else UInt(a) for a in args]
        params = (Ptr * len(fields))(*(C.addressof(a) for a in fields))
        self.api.cuLaunchKernel(self.functions[name], *grid, threads, 1, 1, 0,
                                self.stream, params, None)

    def sync(self):
        self.select()
        self.api.cuStreamSynchronize(self.stream)
