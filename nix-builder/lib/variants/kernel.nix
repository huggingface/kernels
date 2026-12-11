{
  lib,
  mlx,
  torch,
  tvm-ffi,
}:

let
  names = import ./names.nix { inherit lib; };
in
rec {
  variant =
    kernelConfig:
    if kernelConfig.isMlxNoarch then
      mlx.kernelVariant kernelConfig
    else if kernelConfig.isTvmFfi then
      tvm-ffi.kernelVariant kernelConfig
    else
      torch.kernelVariant kernelConfig;

  archVariant =
    kernelConfig:
    if kernelConfig.isMlxNoarch then
      mlx.arch kernelConfig
    else if kernelConfig.isTvmFfi then
      tvm-ffi.arch
    else
      torch.arch;

  # Variant and flake attribute names for a kernel.
  variantNamesOf = kernelConfig: names.mkNames (variant kernelConfig) (archVariant kernelConfig);
}
