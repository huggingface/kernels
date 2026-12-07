{
  description = "Flake for ReLU kernel";

  inputs = {
    kernel-builder.url = "path:../../..";
    use-nix-ninja.url = "path:../../../nix-builder/flags/off";
  };

  outputs =
    {
      self,
      kernel-builder,
      use-nix-ninja,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
      useNixNinja = use-nix-ninja.enable;
    };
}
