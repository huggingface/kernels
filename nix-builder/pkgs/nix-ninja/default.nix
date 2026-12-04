{
  lib,
  fetchFromGitHub,
  pkg-config,
  rustPlatform,
}:

# nix-ninja turns the compile steps of a Ninja build into one Nix derivation per
# translation unit, so that an edit to a source file only rebuilds its object
# file. This is experimental. Builds that use it need a Nix with the
# `ca-derivations`, `dynamic-derivations` and `recursive-nix` experimental
# features, and the daemon must support `builder-rpc-v0` (Nix 2.36 or later).
#
# The package provides both `nix-ninja` and `nix-ninja-task`.
#
# When updating `rev`, update `hash` and `cargoHash` as well.
rustPlatform.buildRustPackage {
  pname = "nix-ninja";
  version = "0.3.105";

  src = fetchFromGitHub {
    owner = "danieldk";
    repo = "nix-ninja";
    rev = "b26eb3abe32462d3896942b13d0a286142a8d26f";
    hash = "sha256-jsf+kuNbzEgcN9oiC9D3/+Ji9tcb/ciQUQ+Qzg/8kMc=";
  };

  cargoHash = "sha256-ovk1CdxpIFC11fgiJ/Pr2xD71EX8D7LM+gdpYCFroK4=";

  cargoBuildFlags = [
    "-p"
    "nix-ninja"
    "-p"
    "nix-ninja-task"
  ];

  nativeBuildInputs = [ pkg-config ];

  # The tests need a Nix store.
  doCheck = false;

  meta = {
    description = "Ninja-compatible build tool that creates a Nix derivation per translation unit";
    homepage = "https://github.com/jdmanring/nix-ninja";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
