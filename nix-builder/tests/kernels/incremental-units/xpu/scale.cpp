#include "common.h"

struct Scale {
  static float apply(float x) { return 2.0f * x; }
};

void scale(torch::Tensor &out, torch::Tensor const &input) {
  launch_elementwise<Scale>(out, input);
}
