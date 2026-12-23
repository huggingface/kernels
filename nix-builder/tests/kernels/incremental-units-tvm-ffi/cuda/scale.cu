#include "../common.h"

struct Scale {
  static __device__ __forceinline__ float apply(float x) {
    return round_to_half(2.0f) * x;
  }
};

void scale_cuda(tvm::ffi::TensorView out, tvm::ffi::TensorView const input) {
  launch_elementwise<Scale>(out, input);
}
