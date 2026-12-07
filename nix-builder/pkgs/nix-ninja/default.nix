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
  version = "0.1.0";

  src = fetchFromGitHub {
    owner = "danieldk";
    repo = "nix-ninja";
    rev = "c5957ce9fb15f40cb0daa0c52a2a69b80649ad9c";
    hash = "sha256-6KemMhFjbbKdG/e3tRQddPdyt7flmxM9sPnXzDSfI1E=";
  };

  cargoHash = "sha256-L2yWUy07hoyjmQcD9IyXkA1CJ3j4QFNAeWHr97yLC9U=";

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
    homepage = "https://github.com/pdtpartners/nix-ninja";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
