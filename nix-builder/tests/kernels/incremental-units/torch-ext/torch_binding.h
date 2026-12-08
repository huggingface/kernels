#pragma once

#include <torch/torch.h>

void scale(torch::Tensor &out, torch::Tensor const &input);
void shift(torch::Tensor &out, torch::Tensor const &input);
