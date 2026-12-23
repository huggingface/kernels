#pragma once

// Shared by the compilation units of the kernel.

#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/all.h>

inline void check_tensors(torch::Tensor const &out,
                          torch::Tensor const &input) {
  TORCH_CHECK(input.device().is_xpu(), "input must be an XPU tensor");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Float,
              "only float32 is supported");
  TORCH_CHECK(input.sizes() == out.sizes(),
              "Tensors must have the same shape. Got input shape: ",
              input.sizes(), " and output shape: ", out.sizes());
  TORCH_CHECK(input.scalar_type() == out.scalar_type(),
              "Tensors must have the same data type");
  TORCH_CHECK(input.device() == out.device(),
              "Tensors must be on the same device");
}

template <typename Op>
void launch_elementwise(torch::Tensor &out, torch::Tensor const &input) {
  check_tensors(out, input);
  if (input.numel() == 0) {
    return;
  }

  auto &queue = c10::xpu::getCurrentXPUStream(input.get_device()).queue();
  const float *in = input.data_ptr<float>();
  float *dst = out.data_ptr<float>();
  queue
      .parallel_for(sycl::range<1>(input.numel()),
                    [=](sycl::id<1> idx) { dst[idx[0]] = Op::apply(in[idx[0]]); })
      .wait();
}
