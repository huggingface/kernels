#pragma once

// Shared by the compilation units of the kernel.

#include <sycl/sycl.hpp>
#include <tvm/ffi/tvm_ffi.h>

constexpr DLDataType kFloat32 = DLDataType{kDLFloat, 32, 1};

inline void check_tensors(tvm::ffi::TensorView out,
                          tvm::ffi::TensorView const input) {
  TVM_FFI_CHECK(input.device().device_type == kDLOneAPI, ValueError)
      << "input must be an XPU tensor";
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

template <typename Op>
void launch_elementwise(tvm::ffi::TensorView out,
                        tvm::ffi::TensorView const input) {
  check_tensors(out, input);
  if (input.numel() == 0) {
    return;
  }

  sycl::queue queue;
  const float *in = static_cast<const float *>(input.data_ptr());
  float *dst = static_cast<float *>(out.data_ptr());
  queue
      .parallel_for(sycl::range<1>(input.numel()),
                    [=](sycl::id<1> idx) { dst[idx[0]] = Op::apply(in[idx[0]]); })
      .wait();
}
