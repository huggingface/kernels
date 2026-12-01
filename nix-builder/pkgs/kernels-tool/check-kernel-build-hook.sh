#!/bin/sh

_checkKernelBuildHook() {
  if [ -z "${doKernelBuildCheck:-}" ]; then
    echo "Skipping kernel build check"
  else
    echo "Checking kernel build"
    kernels-tool check-builds "$out/"
  fi
}

postInstallCheckHooks+=(_checkKernelBuildHook)
