#!/bin/sh

echo "Sourcing hash-kernel-hook.sh"

hashKernelHook() {
  echo "Writing kernel hashes to metadata"
  @kernel_tool@/bin/kernel-tool hash $out/
}

if [ -z "${dontHashKernel-}" ]; then
  appendToVar preDistPhases hashKernelHook
fi
