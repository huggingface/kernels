#!/bin/sh

_configureCudaCompilerCache() {
  appendToVar cmakeFlags -DCMAKE_CUDA_COMPILER:STRING=@cuda_compiler@/bin/nvcc
  appendToVar cmakeFlags -DCMAKE_CUDA_COMPILER_LAUNCHER:STRING=@cuda_launcher@
}

_startCudaCompilerCache() {
  export SCCACHE_SERVER_UDS="$TMPDIR/sccache.sock"
  export SCCACHE_DIRECT=false
  export SCCACHE_C_CUSTOM_CACHE_BUSTER="$cudaCompilerCacheSalt"
  export SCCACHE_DIR="$compilerCache"
  mkdir -p "$SCCACHE_DIR"
  if [ -n "${cudaCompilerCacheSeed:-}" ]; then
    cp -r --reflink=auto --no-preserve=mode "$cudaCompilerCacheSeed/." "$SCCACHE_DIR/"
    chmod -R u+w "$SCCACHE_DIR"
  fi
  if @sccache@/bin/sccache --start-server; then
    export KERNEL_CUDA_CACHE_READY=1
  fi
}

_stopCudaCompilerCache() {
  if [ "${KERNEL_CUDA_CACHE_READY:-}" = 1 ]; then
    @sccache@/bin/sccache --stop-server || true
    unset KERNEL_CUDA_CACHE_READY
  fi
}

preConfigureHooks+=(_configureCudaCompilerCache)
preBuildHooks+=(_startCudaCompilerCache)
postBuildHooks+=(_stopCudaCompilerCache)
