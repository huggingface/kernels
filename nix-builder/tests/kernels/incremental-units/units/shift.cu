#include "common.h"

struct Shift {
  static __device__ __forceinline__ float apply(float x) {
    return x + round_to_half(1.0f);
  }
};

void shift(torch::Tensor &out, torch::Tensor const &input) {
  launch_elementwise<Shift>(out, input);
}
