#include "common.h"

struct Scale {
  static float apply(float x) { return 2.0f * x; }
};

void scale_xpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input) {
  launch_elementwise<Scale>(out, input);
}
