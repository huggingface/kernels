{
  description = "Switch for nix-ninja builds (disabled)";

  # This flake is the default value of the `nix-ninja-switch` input of the
  # kernels flake. Override the input with `../on` to build with nix-ninja, see
  # the comment there.
  outputs = _: {
    enable = false;
  };
}
