#include "common.h"

struct Shift {
  static float apply(float x) { return x + 1.0f; }
};

void shift_xpu(tvm::ffi::TensorView out, tvm::ffi::TensorView const input) {
  launch_elementwise<Shift>(out, input);
}
