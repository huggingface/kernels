#pragma once

// Shared by the compilation units of the kernel. This header intentionally
// uses CUDA-specific constructs, so that it has to be converted by hipify on
// ROCm.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include <algorithm>

inline void check_tensors(torch::Tensor const &out,
                          torch::Tensor const &input) {
  TORCH_CHECK(input.device().is_cuda(), "input must be a CUDA tensor");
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

// Round to half precision and back, this uses cuda_fp16.h.
__device__ __forceinline__ float round_to_half(float x) {
  return __half2float(__float2half(x));
}

template <typename Op>
__global__ void elementwise_kernel(float *__restrict__ out,
                                   float const *__restrict__ input,
                                   int64_t n) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = Op::apply(input[i]);
  }
}

template <typename Op>
void launch_elementwise(torch::Tensor &out, torch::Tensor const &input) {
  check_tensors(out, input);
  if (input.numel() == 0) {
    return;
  }

  const int64_t n = input.numel();
  const int block = 256;
  const int grid = static_cast<int>(std::min<int64_t>((n + block - 1) / block, 65535));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  elementwise_kernel<Op><<<grid, block, 0, stream>>>(
      out.data_ptr<float>(), input.data_ptr<float>(), n);
}
