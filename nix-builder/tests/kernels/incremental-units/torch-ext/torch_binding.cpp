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
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
