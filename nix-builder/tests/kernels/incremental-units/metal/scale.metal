#include "common.h"

struct Scale {
  static float apply(float x) { return 2.0f * x; }
};

kernel void scale_kernel(device const float *in [[buffer(0)]],
                         device float *out [[buffer(1)]],
                         uint index [[thread_position_in_grid]]) {
  apply_elementwise<Scale>(in, out, index);
}
