#!/bin/sh

echo "Sourcing hash-kernel-hook.sh"

hashKernelHook() {
  echo "Writing kernel hashes to metadata"
  @kernels_tool@/bin/kernels-tool hash $out/
}

if [ -z "${dontHashKernel-}" ]; then
  appendToVar preDistPhases hashKernelHook
fi
