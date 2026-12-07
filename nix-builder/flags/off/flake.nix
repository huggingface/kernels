{
  description = "Switch for nix-ninja builds (disabled)";

  # The disabled counterpart of `../on`. The switch input of a kernel flake
  # points at this flake to build without nix-ninja, see
  # `examples/kernels/relu/flake.nix`.
  outputs = _: {
    enable = false;
  };
}
