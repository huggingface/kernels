#include <torch/all.h>

namespace {
void check_tensors(torch::Tensor const &out, torch::Tensor const &input) {
  TORCH_CHECK(out.dtype() == torch::kFloat32, "Output tensor must be of dtype float");
  TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be of dtype float");
  TORCH_CHECK(out.numel() == input.numel(),
              "Input and output tensors must have the same number of elements");
}
}  // namespace

void scale(torch::Tensor &out, torch::Tensor const &input) {
  check_tensors(out, input);
  const float *in = input.data_ptr<float>();
  float *dst = out.data_ptr<float>();
  for (int64_t i = 0; i < input.numel(); ++i) {
    dst[i] = 2.0f * in[i];
  }
}

void shift(torch::Tensor &out, torch::Tensor const &input) {
  check_tensors(out, input);
  const float *in = input.data_ptr<float>();
  float *dst = out.data_ptr<float>();
  for (int64_t i = 0; i < input.numel(); ++i) {
    dst[i] = in[i] + 1.0f;
  }
}
