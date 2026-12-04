{
  description = "Switch for nix-ninja builds (enabled)";

  # Override the `nix-ninja-switch` input of the kernels flake with this flake
  # to build kernels incrementally with nix-ninja. This requires Nix 2.36 or
  # later with the `ca-derivations`, `dynamic-derivations`, and `recursive-nix`
  # experimental features enabled.
  #
  #     nix flake lock --override-input kernel-builder/nix-ninja-switch \
  #       github:huggingface/kernels?dir=nix-builder/flags/on
  outputs = _: {
    enable = true;
  };
}
