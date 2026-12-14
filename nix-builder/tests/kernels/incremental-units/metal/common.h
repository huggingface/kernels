#pragma once

// Shared by the Metal shaders of the kernel.

#include <metal_stdlib>
using namespace metal;

template <typename Op>
inline void apply_elementwise(device const float *in, device float *out,
                              uint index) {
  out[index] = Op::apply(in[index]);
}
