#include "common.h"

struct Shift {
  static float apply(float x) { return x + 1.0f; }
};

kernel void shift_kernel(device const float *in [[buffer(0)]],
                         device float *out [[buffer(1)]],
                         uint index [[thread_position_in_grid]]) {
  apply_elementwise<Shift>(in, out, index);
}
