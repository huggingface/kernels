#!/bin/sh

_setNvccThreadsHook() {
  # nix-ninja builds compute the number of threads when each compiler
  # invocation runs. We must not pass the number of threads to CMake,
  # or it will become part of every compile task and cached outputs
  # could not be used between machines that use a different number of
  # build cores.
  if [ -n "${NIX_NINJA_THREADS_MAX-}" ]; then
    return
  fi

  if [ -z "${nvccThreads}" ] || [ "${nvccThreads}" -ne "${nvccThreads}" ] 2>/dev/null; then
    >&2  echo "Number of nvcc threads is not (correctly) set, setting to 4"
    nvccThreads=4
  fi

  # Ensure that we do not use more threads than build cores.
  nvccThreads=$((NIX_BUILD_CORES < nvccThreads ? NIX_BUILD_CORES : nvccThreads ))

  # Change the number of build cores so that build cores * threads is
  # within bounds.
  export NIX_BUILD_CORES=$(($NIX_BUILD_CORES / nvccThreads))

  appendToVar cmakeFlags -DNVCC_THREADS="${nvccThreads}"
}

preConfigureHooks+=(_setNvccThreadsHook)
