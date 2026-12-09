#include <tvm/ffi/tvm_ffi.h>

namespace {
constexpr DLDataType kFloat32 = DLDataType{kDLFloat, 32, 1};

void check_tensors(tvm::ffi::TensorView out, tvm::ffi::TensorView const input) {
  TVM_FFI_CHECK(input.IsContiguous(), ValueError) << "input must be contiguous";
  TVM_FFI_CHECK(input.dtype() == kFloat32, TypeError) << "only float32 is supported";
  TVM_FFI_CHECK(out.dtype() == kFloat32, TypeError) << "only float32 is supported";
  TVM_FFI_CHECK(input.numel() == out.numel(), ValueError)
      << "input/output size mismatch";
}
}  // namespace

void scale_cpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input) {
  check_tensors(out, input);
  const float *in = static_cast<const float *>(input.data_ptr());
  float *dst = static_cast<float *>(out.data_ptr());
  for (int64_t i = 0; i < input.numel(); ++i) {
    dst[i] = 2.0f * in[i];
  }
}

void shift_cpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input) {
  check_tensors(out, input);
  const float *in = static_cast<const float *>(input.data_ptr());
  float *dst = static_cast<float *>(out.data_ptr());
  for (int64_t i = 0; i < input.numel(); ++i) {
    dst[i] = in[i] + 1.0f;
  }
}
