{
  lib,
  buildConfig,
}:

rec {
  mlx = import ./mlx.nix { inherit lib buildConfig; };
  torch = import ./torch.nix { inherit lib buildConfig; };
  tvm-ffi = import ./tvm-ffi.nix { inherit lib buildConfig; };
  kernel = import ./kernel.nix {
    inherit
      lib
      mlx
      torch
      tvm-ffi
      ;
  };

  kernelVariant = kernel.variant;
  kernelArchVariant = kernel.archVariant;
}
