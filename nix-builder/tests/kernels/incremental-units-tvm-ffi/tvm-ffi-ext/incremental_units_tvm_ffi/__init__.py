import tvm_ffi

from ._ops import ops


def _call(name, x, out):
    x_t = tvm_ffi.from_dlpack(x)
    out_t = tvm_ffi.from_dlpack(out)

    device_type = x_t.device.type
    # tvm-ffi calls XPU devices `oneapi`.
    if device_type == "oneapi":
        device_type = "xpu"
    if device_type not in ("cpu", "cuda", "rocm", "xpu"):
        raise NotImplementedError(f"Unsupported device type: {device_type}")
    getattr(ops, f"{name}_{device_type}")(out_t, x_t)
    return out


def scale(x, out):
    return _call("scale", x, out)


def shift(x, out):
    return _call("shift", x, out)


__all__ = ["scale", "shift"]
