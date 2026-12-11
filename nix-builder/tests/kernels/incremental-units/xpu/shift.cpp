#include "common.h"

struct Shift {
  static float apply(float x) { return x + 1.0f; }
};

void shift(torch::Tensor &out, torch::Tensor const &input) {
  launch_elementwise<Shift>(out, input);
}
