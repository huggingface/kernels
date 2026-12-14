#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("scale(Tensor! out, Tensor input) -> ()");
  ops.def("shift(Tensor! out, Tensor input) -> ()");
#if defined(CPU_KERNEL)
  ops.impl("scale", torch::kCPU, &scale);
  ops.impl("shift", torch::kCPU, &shift);
#elif defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
  ops.impl("scale", torch::kCUDA, &scale);
  ops.impl("shift", torch::kCUDA, &shift);
#elif defined(XPU_KERNEL)
  ops.impl("scale", torch::kXPU, &scale);
  ops.impl("shift", torch::kXPU, &shift);
#elif defined(METAL_KERNEL)
  ops.impl("scale", torch::kMPS, &scale);
  ops.impl("shift", torch::kMPS, &shift);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
