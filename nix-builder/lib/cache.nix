{
  # Dependencies that should be cached, the structure of the output
  # path is: <build variant>/<dependency>-<output>
  mkForCache =
    pkgs: buildSets:
    let
      inherit (pkgs) lib;
      filterDist = lib.filter (output: output != "dist");
      # Get all outputs except for `dist` (which is the built wheel for Torch).
      allOutputs =
        drv:
        map (output: {
          name = "${drv.pname or drv.name}-${output}";
          path = drv.${output};
        }) (filterDist drv.outputs or [ "out" ]);
      buildSetOutputs =
        buildSet:
        with buildSet.pkgs;
        let
          inherit (buildSet) overrideTorch;
          isLinux = stdenv.hostPlatform.isLinux;
          cudaSupport = config.cudaSupport;
          # Rust CUDA kernels are only built for CUDA 13.0 and later.
          rustCudaSupport = cudaSupport && lib.versionAtLeast buildSet.buildConfig.cudaVersion "13.0";
          xpuSupport = config.xpuSupport or false;
        in
        (
          allOutputs buildSet.torch
          ++ lib.concatMap allOutputs buildSet.extension.extraBuildDeps
          ++ allOutputs kernel-builder
          ++ allOutputs kernels-tool
          ++ allOutputs kernel-port
          ++ allOutputs (overrideTorch python3.pkgs.einops)
          ++ allOutputs buildSet.python3.pkgs.jax
          ++ allOutputs buildSet.python3.pkgs.jax-tvm-ffi
          ++ allOutputs (overrideTorch python3.pkgs.kernels)
          ++ allOutputs python3.pkgs.tvm-ffi
          ++ allOutputs ruff
          ++ lib.optionals (isLinux && cudaSupport) (allOutputs manylinux_2_28.cudaBackendStdenv)
          ++ lib.optionals (isLinux && rustCudaSupport) (allOutputs cuda-oxide.toolchain)
          ++ lib.optionals (isLinux && rustCudaSupport) (allOutputs cuda-oxide.backend)
          ++ lib.optionals (isLinux && !config.cudaSupport) (allOutputs manylinux_2_28.stdenv)
          # Only works on recent CUDAs.
          ++ lib.optionals (!python3.pkgs.nvidia-cutlass-dsl.meta.broken) (
            allOutputs python3.pkgs.nvidia-cutlass-dsl
          )
          ++ lib.optionals xpuSupport (
            allOutputs (buildSet.torch.xpuPackages.sycl-tla.override { inherit (manylinux_2_28) stdenv; })
          )
        );
      buildSetLinkFarm = buildSet: pkgs.linkFarm buildSet.variants.torch.arch (buildSetOutputs buildSet);
    in
    pkgs.linkFarm "packages-for-cache" (
      map (buildSet: {
        name = buildSet.variants.torch.arch;
        path = buildSetLinkFarm buildSet;
      }) buildSets
    );

}
