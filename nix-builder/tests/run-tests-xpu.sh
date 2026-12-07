#!/bin/bash
set -euo pipefail

python - <<'PY'
import torch

if not torch.xpu.is_available():
    raise SystemExit("XPU kernel tests require an Intel GPU")
print(f"Testing on {torch.xpu.get_device_name(0)} with PyTorch {torch.__version__}")
PY

# Run each suite separately because several contain a test_relu module.
for kernel in cutlass-gemm relu relu-triton relu-tvm-ffi; do
  LOCAL_KERNELS="kernels-test/$kernel=$kernel-kernel" \
    python -m pytest -v -m kernels_ci "examples/kernels/$kernel/tests"
done
