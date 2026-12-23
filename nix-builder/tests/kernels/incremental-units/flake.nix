{
  description = "Flake for a kernel with several compilation units that share a header";

  inputs = {
    kernel-builder.url = "path:../../../..";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
