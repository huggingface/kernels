{
  description = "Flake for ReLU kernel";

  inputs = {
    kernel-builder.url = "path:../../..";
    compiler-cache-seed = {
      follows = "";
      flake = false;
    };
  };

  outputs =
    {
      self,
      kernel-builder,
      compiler-cache-seed,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
      # The default follows the root flake; CI overrides it with a cache directory.
      cudaCompilerCache."torch213-cu132-x86_64-linux" =
        if compiler-cache-seed ? outputs then null else compiler-cache-seed.outPath;
    };
}
