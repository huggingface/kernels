#pragma once

// Shared by the compilation units of the kernel. The tvm-ffi hipify only
// converts the sources, not the headers that they include. So this header has
// to build for both CUDA and ROCm.

#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/tvm_ffi.h>

#include <algorithm>

#ifdef USE_ROCM
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
using GpuStream = hipStream_t;
#else
#include <cuda_fp16.h>
using GpuStream = cudaStream_t;
#endif

#ifdef USE_ROCM
// tvm-ffi does not provide a device guard for ROCm.
class DeviceGuard {
public:
  explicit DeviceGuard(int device_id) {
    TVM_FFI_CHECK(hipGetDevice(&prev_device_id_) == hipSuccess, RuntimeError)
        << "Cannot get current device";
    if (prev_device_id_ != device_id) {
      TVM_FFI_CHECK(hipSetDevice(device_id) == hipSuccess, RuntimeError)
          << "Cannot set device";
    }
  }
  ~DeviceGuard() { (void)hipSetDevice(prev_device_id_); }

private:
  int prev_device_id_;
};
#else
#include <tvm/ffi/extra/cuda/device_guard.h>
using DeviceGuard = tvm::ffi::CUDADeviceGuard;
#endif

constexpr DLDataType kFloat32 = DLDataType{kDLFloat, 32, 1};

inline void check_tensors(tvm::ffi::TensorView out,
                          tvm::ffi::TensorView const input) {
#ifdef USE_ROCM
  const DLDeviceType device_type = kDLROCM;
#else
  const DLDeviceType device_type = kDLCUDA;
#endif
  TVM_FFI_CHECK(input.device().device_type == device_type, ValueError)
      << "input must be a GPU tensor";
  TVM_FFI_CHECK(input.device().device_type == out.device().device_type &&
                    input.device().device_id == out.device().device_id,
                ValueError)
      << "Tensors must be on the same device";
  TVM_FFI_CHECK(input.IsContiguous(), ValueError) << "input must be contiguous";
  TVM_FFI_CHECK(input.dtype() == kFloat32, TypeError)
      << "only float32 is supported";
  TVM_FFI_CHECK(out.dtype() == kFloat32, TypeError)
      << "only float32 is supported";
  TVM_FFI_CHECK(input.numel() == out.numel(), ValueError)
      << "input/output size mismatch";
}

// Round to half precision and back, this uses the half precision header.
__device__ __forceinline__ float round_to_half(float x) {
  return __half2float(__float2half(x));
}

template <typename Op>
__global__ void elementwise_kernel(float *__restrict__ out,
                                   float const *__restrict__ input,
                                   int64_t n) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = Op::apply(input[i]);
  }
}

template <typename Op>
void launch_elementwise(tvm::ffi::TensorView out,
                        tvm::ffi::TensorView const input) {
  check_tensors(out, input);
  if (input.numel() == 0) {
    return;
  }

  DeviceGuard guard(input.device().device_id);
  GpuStream stream = static_cast<GpuStream>(
      TVMFFIEnvGetStream(input.device().device_type, input.device().device_id));

  const int64_t n = input.numel();
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<int64_t>((n + block - 1) / block, 65535));
  elementwise_kernel<Op><<<grid, block, 0, stream>>>(
      static_cast<float *>(out.data_ptr()),
      static_cast<const float *>(input.data_ptr()), n);
}
