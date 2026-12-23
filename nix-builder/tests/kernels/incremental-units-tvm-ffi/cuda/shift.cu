#include "../common.h"

struct Shift {
  static __device__ __forceinline__ float apply(float x) {
    return x + round_to_half(1.0f);
  }
};

void shift_cuda(tvm::ffi::TensorView out, tvm::ffi::TensorView const input) {
  launch_elementwise<Shift>(out, input);
}
