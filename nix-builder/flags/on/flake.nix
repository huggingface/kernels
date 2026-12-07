{
  description = "Switch for nix-ninja builds (enabled)";

  # Point the switch input of a kernel flake at this flake to build the kernel
  # incrementally with nix-ninja, see `examples/kernels/relu/flake.nix`. This
  # requires Nix 2.36 or later with the `ca-derivations`,
  # `dynamic-derivations`, and `recursive-nix` experimental features enabled.
  outputs = _: {
    enable = true;
  };
}
