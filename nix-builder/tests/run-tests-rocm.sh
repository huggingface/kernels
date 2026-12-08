#!/bin/bash
set -euo pipefail

python - <<'PY'
import torch

if torch.version.hip is None or not torch.cuda.is_available():
    raise SystemExit("ROCm kernel tests require an AMD GPU and a ROCm build of PyTorch")
print(f"Testing on {torch.cuda.get_device_name(0)} with PyTorch {torch.__version__}")
PY

# Run each suite separately because several contain a test_relu module.
for kernel in relu relu-torch-stable-abi relu-triton relu-tvm-ffi; do
  path="$kernel-kernel"
  # Stable ABI variants target the minimum torch version, so point at the variant directly.
  [ "$kernel" = relu-torch-stable-abi ] && path=$(echo "$path"/torch*)
  LOCAL_KERNELS="kernels-test/$kernel=$path" \
    python -m pytest -v -m kernels_ci "examples/kernels/$kernel/tests"
done
