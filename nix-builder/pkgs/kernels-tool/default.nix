{
  lib,
  rustPlatform,
  pkg-config,
  aws-lc,
  openssl,
  kernelsCargoDeps,
  mkKernelsRustSrc,
}:

let
  version = (builtins.fromTOML (builtins.readFile ../../../kernels-tool/Cargo.toml)).package.version;
  cargoFlags = [
    "-p"
    "kernels-tool"
  ];
in
rustPlatform.buildRustPackage {
  inherit version;
  pname = "kernels-tool";

  src = mkKernelsRustSrc {
    crates = [ "kernels-tool" ];
  };

  cargoDeps = kernelsCargoDeps;

  cargoBuildFlags = cargoFlags;

  # Only run the unit tests in `src/` (`--bins`).
  cargoTestFlags = cargoFlags ++ [ "--bins" ];

  nativeBuildInputs = [ pkg-config ];

  buildInputs = [
    aws-lc
    openssl.dev
  ];

  setupHooks = [
    ./add-provenance-hook.sh
    ./check-kernel-abi-hook.sh
    ./check-kernel-build-hook.sh
  ];

  meta = {
    description = "Tools to process and validate built kernels";
  };
}
