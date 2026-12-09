#include <tvm/ffi/tvm_ffi.h>

#ifdef CPU_KERNEL
void scale_cpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
void shift_cpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scale_cpu, scale_cpu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shift_cpu, shift_cpu);
#endif

#ifdef CUDA_KERNEL
void scale_cuda(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
void shift_cuda(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scale_cuda, scale_cuda);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shift_cuda, shift_cuda);
#endif

#ifdef ROCM_KERNEL
// The ROCm kernels are the hipified CUDA kernels.
void scale_cuda(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
void shift_cuda(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scale_rocm, scale_cuda);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shift_rocm, shift_cuda);
#endif

#ifdef XPU_KERNEL
void scale_xpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
void shift_xpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scale_xpu, scale_xpu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shift_xpu, shift_xpu);
#endif
